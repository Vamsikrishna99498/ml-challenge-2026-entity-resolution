"""Stage 'block': candidate generation by weighted token blocking.

Every record emits hashed blocking keys. Blocking runs one country label at a time,
so records are only compared within a country (any label works, including ones
unseen in training):
    n  name token                 "raj", "investments"
    k  consonant skeleton token   "phud" -> "fd", "projekts" -> "prgkts"  (typos / transliteration)
    b  name token bigram          "guru industries"  (common words gain specificity in pairs)
    z  whole name without spaces  "maurewilliamscolombier"  (also the domain stem)
    a  address word (len >= 3)    "fremont", "peoria"
    m  number x address word      "3315|fremont"  (house number + street/city)

Keys shared by more than MAX_DF target (S2/S3) records are ignored. Each S1-target
pair is scored by the summed IDF of shared keys, split into a name score and an
address score. Per S1 we keep the union of the top K_TOTAL by name+address score,
the top K_NAME by name score and the top K_ADDR by address score.
"""

import math
import time

import numpy as np
import polars as pl

MAX_DF = 400
K_TOTAL = 50
K_NAME = 20
K_ADDR = 20
S1_CHUNK = 50_000

KEY_CHUNK = 500_000

# key type -> code; codes < 3 are name keys. The code doubles as the hash seed so
# the same string under two key types gives two different keys.
TYPES = {"n": 0, "k": 1, "z": 2, "b": 3, "a": 4, "m": 5}
N_NAME_TYPES = 4


def _hash_keys(df, typ):
    code = TYPES[typ]
    return df.select(
        pl.col("rid").cast(pl.UInt32),
        pl.col("t").hash(seed=code + 11).alias("key"),
        pl.lit(code, dtype=pl.UInt8).alias("typ"),
    )


def skeleton(expr):
    """Crude phonetic key: unify common transliteration swaps, drop vowels."""
    return (
        expr.str.replace_all("ph", "f").str.replace_all("[cq]", "k")
        .str.replace_all("j", "g").str.replace_all("z", "s").str.replace_all("w", "v")
        .str.replace_all("[aeiouyh]", "")
    )


def record_keys(df):
    """df: normalized frame with a 'rid' column. Returns (rid, key, typ), unique."""
    return pl.concat([
        _record_keys(df.slice(i, KEY_CHUNK)) for i in range(0, df.height, KEY_CHUNK)
    ])


def _record_keys(df):
    tok = (
        df.select("rid", pl.col("name_core").str.split(" ").alias("t"))
        .explode("t")
        .filter(pl.col("t").str.len_chars() >= 2)
    )
    skel = tok.with_columns(skeleton(pl.col("t"))).filter(pl.col("t").str.len_chars() >= 2)
    bigram = (
        tok.with_columns(pl.col("t").shift(-1).over("rid").alias("t2"))
        .filter(pl.col("t2").is_not_null())
        .select("rid", (pl.col("t") + " " + pl.col("t2")).alias("t"))
    )
    nospace = pl.concat([
        df.select("rid", pl.col("name_nospace").alias("t")),
        df.select("rid", pl.col("domain").alias("t")),
    ]).filter(pl.col("t").str.len_chars() >= 4)

    atok = (
        df.select("rid", pl.col("addr_norm").str.split(" ").alias("t"))
        .explode("t")
        .filter((pl.col("t").str.len_chars() >= 3) & ~pl.col("t").str.contains(r"^\d+$"))
        .unique(["rid", "t"])
    )
    # number x word combos: up to 3 longest numbers x up to 8 address words
    nums = (
        df.select("rid", pl.col("addr_nums").str.split(" ").list.tail(3).alias("num"))
        .explode("num")
        .filter(pl.col("num").str.len_chars() > 0)
    )
    combo = (
        atok.group_by("rid").head(8)
        .join(nums, on="rid")
        .with_columns((pl.col("num") + "|" + pl.col("t")).alias("t"))
    )
    parts = [
        _hash_keys(tok, "n"),
        _hash_keys(skel, "k"),
        _hash_keys(nospace, "z"),
        _hash_keys(bigram, "b"),
        _hash_keys(atok, "a"),
        _hash_keys(combo, "m"),
    ]
    return pl.concat(parts).unique(["rid", "key"])


def generate_candidates(s1, targets, verbose=True):
    """s1, targets: normalized frames. Targets are S2 and S3 records concatenated.

    Returns pairs (s1_id, match_id, name_score, addr_score, n_shared, blk_rank).
    """
    t0 = time.time()
    s1 = s1.with_row_index("rid")
    targets = targets.with_row_index("rid")
    tkeys = record_keys(targets)
    df_all = tkeys.group_by("key").len("df")
    df = df_all.filter(pl.col("df") <= MAX_DF)
    n_t = targets.height
    df = df.with_columns((np.log(n_t) - pl.col("df").log()).cast(pl.Float32).alias("idf"))
    tkeys = tkeys.join(df.select("key"), on="key", how="semi").select(
        pl.col("rid").alias("tid"), "key"
    )
    del df_all
    if verbose:
        print(f"  target keys kept: {tkeys.height:,} ({time.time() - t0:.0f}s)")

    s1keys = record_keys(s1).join(df, on="key", how="inner")
    out = []
    for start in range(0, s1.height, S1_CHUNK):
        chunk = s1keys.filter(pl.col("rid").is_between(start, start + S1_CHUNK - 1))
        pairs = (
            chunk.join(tkeys, on="key")
            .with_columns((pl.col("typ") < N_NAME_TYPES).alias("is_name"))
            .group_by("rid", "tid")
            .agg(
                pl.col("idf").filter(pl.col("is_name")).sum().alias("name_score"),
                pl.col("idf").filter(~pl.col("is_name")).sum().alias("addr_score"),
                pl.len().alias("n_shared"),
            )
            .with_columns((pl.col("name_score") + pl.col("addr_score")).alias("blk_score"))
        )
        top = pl.concat([
            pairs.sort("blk_score", descending=True).group_by("rid").head(K_TOTAL),
            pairs.filter(pl.col("name_score") > 0).sort("name_score", descending=True).group_by("rid").head(K_NAME),
            pairs.filter(pl.col("addr_score") > 0).sort("addr_score", descending=True).group_by("rid").head(K_ADDR),
        ]).unique(["rid", "tid"])
        out.append(top)
        if verbose and start // S1_CHUNK % 5 == 0:
            print(f"  s1 {start:,}/{s1.height:,} ({time.time() - t0:.0f}s)")
    cands = pl.concat(out)
    cands = cands.with_columns(
        pl.col("blk_score").rank("ordinal", descending=True).over("rid").cast(pl.UInt16).alias("blk_rank")
    )
    cands = (
        cands.join(s1.select("rid", pl.col("entity_id").alias("s1_id")), on="rid")
        .join(targets.select(pl.col("rid").alias("tid"), pl.col("entity_id").alias("match_id")), on="tid")
        .select("s1_id", "match_id", "name_score", "addr_score", "blk_score", "n_shared", "blk_rank")
    )
    if verbose:
        print(f"  candidates: {cands.height:,} ({time.time() - t0:.0f}s)")
    return cands


def generate_by_country(s1, targets, **kw):
    """Run blocking one country at a time to bound memory."""
    out = []
    for country in s1["country"].unique().sort().to_list():
        print(f"country {country}")
        out.append(generate_candidates(
            s1.filter(pl.col("country") == country),
            targets.filter(pl.col("country") == country), **kw,
        ))
    return pl.concat(out)
