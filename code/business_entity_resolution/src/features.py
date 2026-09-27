"""Pairwise features for (S1, candidate) pairs. All features are country-agnostic."""

import numpy as np
import polars as pl
from rapidfuzz import distance, fuzz, process

from blocking import skeleton

CHUNK = 2_000_000

FEATURES = [
    # blocking scores
    "name_score", "addr_score", "blk_score", "n_shared", "blk_rank",
    "blk_rel", "name_rel", "addr_rel", "n_cands",
    # name similarity
    "n_ratio", "n_tsort", "n_tset", "n_partial", "n_jw", "n_skel", "nospace_ratio",
    "dom_partial", "legal_eq", "legal_conflict", "n_len1", "n_len2", "n_tok_diff",
    "native1", "native2",
    # address similarity
    "a_ratio", "a_tset", "a_partial", "a_empty1", "a_empty2",
    "num_jacc", "num_share", "num_conflict", "first_num_eq",
    # source
    "is_s3",
]


def _cp(scorer, a, b, **kw):
    return process.cpdist(a, b, scorer=scorer, workers=-1, dtype=np.float32, **kw)


def _num_feats(nums1, nums2):
    jac, share, conflict, first = [], [], [], []
    for x, y in zip(nums1, nums2):
        a = set(x.split()) if x else set()
        b = set(y.split()) if y else set()
        inter = len(a & b)
        union = len(a | b)
        jac.append(inter / union if union else 0.0)
        share.append(inter)
        conflict.append(1 if a and b and not inter else 0)
        # longest number is usually the house / plot number
        first.append(1 if a and b and x.split()[-1] == y.split()[-1] else 0)
    return jac, share, conflict, first


def build_features(cands, s1, targets):
    """cands: blocking output; s1/targets: normalized frames. Returns cands + FEATURES."""
    cols = ["entity_id", "name_core", "name_legal", "name_nospace", "domain", "addr_norm", "addr_nums", "is_native"]
    left = s1.select(cols).rename({c: c + "_1" for c in cols}).rename({"entity_id_1": "s1_id"})
    right = targets.select(cols).rename({c: c + "_2" for c in cols}).rename({"entity_id_2": "match_id"})
    grp = pl.col("s1_id")
    base = cands.with_columns(
        (pl.col("blk_score") / pl.col("blk_score").max().over(grp)).alias("blk_rel"),
        (pl.col("name_score") / pl.col("name_score").max().over(grp).clip(1e-6)).alias("name_rel"),
        (pl.col("addr_score") / pl.col("addr_score").max().over(grp).clip(1e-6)).alias("addr_rel"),
        pl.len().over(grp).alias("n_cands"),
    )
    out = []
    for start in range(0, base.height, CHUNK):
        df = (
            base.slice(start, CHUNK)
            .join(left, on="s1_id", how="left")
            .join(right, on="match_id", how="left")
            .with_columns(
                skeleton(pl.col("name_core_1").str.replace_all(" ", "")).alias("sk1"),
                skeleton(pl.col("name_core_2").str.replace_all(" ", "")).alias("sk2"),
            )
        )
        n1, n2 = df["name_core_1"].to_list(), df["name_core_2"].to_list()
        a1, a2 = df["addr_norm_1"].to_list(), df["addr_norm_2"].to_list()
        jac, share, conflict, first = _num_feats(df["addr_nums_1"].to_list(), df["addr_nums_2"].to_list())
        feats = {
            "n_ratio": _cp(fuzz.ratio, n1, n2),
            "n_tsort": _cp(fuzz.token_sort_ratio, n1, n2),
            "n_tset": _cp(fuzz.token_set_ratio, n1, n2),
            "n_partial": _cp(fuzz.partial_ratio, n1, n2),
            "n_jw": _cp(distance.JaroWinkler.normalized_similarity, n1, n2),
            "n_skel": _cp(fuzz.ratio, df["sk1"].to_list(), df["sk2"].to_list()),
            "nospace_ratio": _cp(fuzz.ratio, df["name_nospace_1"].to_list(), df["name_nospace_2"].to_list()),
            "dom_partial": _cp(fuzz.partial_ratio, df["name_nospace_1"].to_list(),
                               df.select(pl.when(pl.col("domain_2") != "").then("domain_2")
                                         .otherwise("name_nospace_2"))["domain_2"].to_list()),
            "a_ratio": _cp(fuzz.ratio, a1, a2),
            "a_tset": _cp(fuzz.token_set_ratio, a1, a2),
            "a_partial": _cp(fuzz.partial_token_set_ratio, a1, a2),
            "num_jacc": np.array(jac, dtype=np.float32),
            "num_share": np.array(share, dtype=np.float32),
            "num_conflict": np.array(conflict, dtype=np.float32),
            "first_num_eq": np.array(first, dtype=np.float32),
        }
        df = df.with_columns(**{k: pl.Series(v) for k, v in feats.items()}).with_columns(
            (pl.col("name_legal_1") == pl.col("name_legal_2")).cast(pl.Float32).alias("legal_eq"),
            ((pl.col("name_legal_1") != "") & (pl.col("name_legal_2") != "")
             & (pl.col("name_legal_1") != pl.col("name_legal_2"))).cast(pl.Float32).alias("legal_conflict"),
            pl.col("name_core_1").str.len_chars().alias("n_len1"),
            pl.col("name_core_2").str.len_chars().alias("n_len2"),
            (pl.col("name_core_1").str.count_matches(" ") - pl.col("name_core_2").str.count_matches(" ")).abs().alias("n_tok_diff"),
            pl.col("is_native_1").alias("native1"),
            pl.col("is_native_2").alias("native2"),
            (pl.col("addr_norm_1") == "").cast(pl.Float32).alias("a_empty1"),
            (pl.col("addr_norm_2") == "").cast(pl.Float32).alias("a_empty2"),
            pl.col("match_id").str.starts_with("S3").cast(pl.Float32).alias("is_s3"),
        )
        out.append(df.select("s1_id", "match_id", *[pl.col(f).cast(pl.Float32) for f in FEATURES]))
        print(f"  features {min(start + CHUNK, base.height):,}/{base.height:,}")
    return pl.concat(out)
