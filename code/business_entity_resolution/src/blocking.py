"""Stage 'block': candidate generation by weighted token blocking.

Every record emits hashed blocking keys. Blocking runs one country label at a time,
so records are only compared within a country (any label works, including ones
unseen in training):
    n  name token                 "raj", "investments"
    k  consonant skeleton token   "phud" -> "fd", "projekts" -> "prgkts"  (typos / transliteration)
    b  name token bigram          "guru industries"  (common words gain specificity in pairs)
    z  whole name without spaces  "maurewilliamscolombier"  (also the domain stem)
    e  exact core name            "tirupati enterprises"
    p  6-char prefix of the no-space name   "herita"  (heritagefinancial / heritage financial labs)
    a  address word (len >= 3)    "fremont", "peoria"
    m  number x address word      "3315|fremont"  (house number + street/city)
    g  address word bigram        "claxton dr", "peachtree hills"  (house number missing/garbled)
    x  name token x address word  "tirupati|howrah"  (a common name becomes specific in its city)

Keys shared by more than MAX_DF target (S2/S3) records are ignored. Each S1-target
pair is scored by the summed IDF of shared keys, split into a name score and an
address score, plus a combo score from x keys. Per S1 we keep the union of the top
K_TOTAL by total score and the top K_NAME / K_ADDR / K_COMBO by each partial score.

Composite keys (e, p, g, x) exist because most true pairs lost by v2 blocking shared
only *common* words: single-word keys over the MAX_DF cap were dropped. Combining two
common words gives a rare key that survives the cap.
"""

import math
import time

import numpy as np
import polars as pl

MAX_DF = 400
K_TOTAL = 70
K_NAME = 25
K_ADDR = 25
K_COMBO = 20
S1_CHUNK = 25_000

KEY_CHUNK = 500_000

# key type -> code; codes < N_NAME_TYPES are name keys, codes < N_ADDR_END address
# keys, the rest combo keys. The code doubles as the hash seed so the same string
# under two key types gives two different keys.
TYPES = {"n": 0, "k": 1, "z": 2, "b": 3, "e": 4, "p": 5, "a": 6, "m": 7, "g": 8, "x": 9}
N_NAME_TYPES = 6
N_ADDR_END = 9
X_NAME_TOKENS = 4   # x keys: first 4 name tokens (len >= 3) ...
X_ADDR_WORDS = 8    # ... times up to 8 address words


def _hash_keys(df, typ):
    """Hash the key strings in column "t" of one key type into (rid, key, typ) rows."""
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
    """Emit all blocking keys (types n, k, z, b, e, p, a, m, g, x) for one slice of records."""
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
        .unique(["rid", "t"], maintain_order=True)  # fixed order: head(8) below must pick the same words
    )
    # number x word combos: up to 3 longest numbers x up to 8 address words
    nums = (
        df.select("rid", pl.col("addr_nums").str.split(" ").list.tail(3).alias("num"))
        .explode("num")
        .filter(pl.col("num").str.len_chars() > 0)
    )
    combo = (
        atok.group_by("rid", maintain_order=True).head(8)
        .join(nums, on="rid")
        .with_columns((pl.col("num") + "|" + pl.col("t")).alias("t"))
    )
    exact = df.select("rid", pl.col("name_core").alias("t")).filter(pl.col("t").str.len_chars() >= 3)
    prefix = (df.select("rid", pl.col("name_nospace").str.slice(0, 6).alias("t"))
              .filter(pl.col("t").str.len_chars() >= 6))
    aword = (
        df.select("rid", pl.col("addr_norm").str.split(" ").alias("t"))
        .explode("t")
        .filter((pl.col("t").str.len_chars() >= 2) & ~pl.col("t").str.contains(r"^\d+$"))
    )
    abigram = (
        aword.with_columns(pl.col("t").shift(-1).over("rid").alias("t2"))
        .filter(pl.col("t2").is_not_null())
        .select("rid", (pl.col("t") + " " + pl.col("t2")).alias("t"))
    )
    xname = tok.filter(pl.col("t").str.len_chars() >= 3).unique(["rid", "t"], maintain_order=True).group_by("rid", maintain_order=True).head(X_NAME_TOKENS)
    xcombo = (
        xname.join(atok.group_by("rid", maintain_order=True).head(X_ADDR_WORDS).rename({"t": "w"}), on="rid")
        .select("rid", (pl.col("t") + "|" + pl.col("w")).alias("t"))
    )
    parts = [
        _hash_keys(tok, "n"),
        _hash_keys(skel, "k"),
        _hash_keys(nospace, "z"),
        _hash_keys(bigram, "b"),
        _hash_keys(atok, "a"),
        _hash_keys(combo, "m"),
        _hash_keys(exact, "e"),
        _hash_keys(prefix, "p"),
        _hash_keys(abigram, "g"),
        _hash_keys(xcombo, "x"),
    ]
    return pl.concat(parts).unique(["rid", "key"])


def generate_candidates(s1, targets, verbose=True):
    """s1, targets: normalized frames. Targets are S2 and S3 records concatenated.

    Returns pairs (s1_id, match_id, name_score, addr_score, combo_score, blk_score,
    n_shared, blk_rank).
    """
    return candidates_for(s1, index_targets(targets, verbose), verbose)


def index_targets(targets, verbose=True):
    """Build the target key index once; candidates_for() can then be called on any
    number of S1 batches. Per-S1 results depend only on that S1 and this index, so
    batching gives exactly the same candidates as one call on all S1."""
    t0 = time.time()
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
    return {"ids": targets.select(pl.col("rid").alias("tid"), pl.col("entity_id").alias("match_id")),
            "tkeys": tkeys, "df": df}


def candidates_for(s1, index, verbose=True):
    """Block one batch of S1 records against a prebuilt target index; returns the kept
    candidate pairs with their name / address / combo / total scores and blocking rank."""
    t0 = time.time()
    s1 = s1.with_row_index("rid")
    tkeys, df = index["tkeys"], index["df"]
    out = []
    for start in range(0, s1.height, S1_CHUNK):
        # S1 keys per chunk (identical result, bounded memory for large test sets)
        chunk = _record_keys(s1.slice(start, S1_CHUNK)).join(df, on="key", how="inner")
        pairs = (
            chunk.join(tkeys, on="key")
            .group_by("rid", "tid")
            .agg(
                pl.col("idf").cast(pl.Float64).filter(pl.col("typ") < N_NAME_TYPES).sum().alias("name_score"),
                pl.col("idf").cast(pl.Float64).filter((pl.col("typ") >= N_NAME_TYPES) & (pl.col("typ") < N_ADDR_END)).sum().alias("addr_score"),
                pl.col("idf").cast(pl.Float64).filter(pl.col("typ") >= N_ADDR_END).sum().alias("combo_score"),
                pl.len().alias("n_shared"),
            )
            # round: float sums over a join of unfixed row order can differ in the last bits
            .with_columns(pl.col("name_score", "addr_score", "combo_score").round(4))
            .with_columns((pl.col("name_score") + pl.col("addr_score") + pl.col("combo_score")).round(4).alias("blk_score"))
        )
        # ties broken by target row id, so the kept set is identical on every run
        top = pl.concat([
            pairs.sort(["blk_score", "tid"], descending=[True, False]).group_by("rid", maintain_order=True).head(K_TOTAL),
            pairs.filter(pl.col("name_score") > 0).sort(["name_score", "tid"], descending=[True, False]).group_by("rid", maintain_order=True).head(K_NAME),
            pairs.filter(pl.col("addr_score") > 0).sort(["addr_score", "tid"], descending=[True, False]).group_by("rid", maintain_order=True).head(K_ADDR),
            pairs.filter(pl.col("combo_score") > 0).sort(["combo_score", "tid"], descending=[True, False]).group_by("rid", maintain_order=True).head(K_COMBO),
        ]).unique(["rid", "tid"])
        out.append(top)
        if verbose and start // S1_CHUNK % 5 == 0:
            print(f"  s1 {start:,}/{s1.height:,} ({time.time() - t0:.0f}s)")
    cands = pl.concat(out)
    cands = cands.sort("rid", "tid").with_columns(
        pl.col("blk_score").rank("ordinal", descending=True).over("rid").cast(pl.UInt16).alias("blk_rank")
    )
    cands = (
        cands.join(s1.select("rid", pl.col("entity_id").alias("s1_id")), on="rid")
        .join(index["ids"], on="tid")
        .select("s1_id", "match_id", "name_score", "addr_score", "combo_score", "blk_score", "n_shared", "blk_rank")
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
