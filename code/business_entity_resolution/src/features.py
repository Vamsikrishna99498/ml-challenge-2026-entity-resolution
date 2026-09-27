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
    "num_jacc", "num_share", "num_conflict", "first_num_eq", "long_num_eq", "long_num_conflict",
    # rarity-weighted token overlap (IDF from all S2/S3 records of the split)
    "n_idf_jacc", "n_idf_cov1", "n_idf_cov2", "a_idf_jacc", "a_idf_contain",
    # source
    "is_s3",
    # blocking v3: composite keys, exact / prefix name agreement, name frequency
    "combo_score", "combo_rel", "exact_name", "prefix_eq", "name_df",
    # rivals: how this candidate compares with the other candidates of the same S1
    *(RIVAL := ["n_tset_rank", "a_tset_rank", "n_tset_gap", "n_ge90", "n_exact_s1"]),
]


def _cp(scorer, a, b, **kw):
    """Pairwise rapidfuzz scorer over two aligned string lists (multithreaded, float32)."""
    return process.cpdist(a, b, scorer=scorer, workers=-1, dtype=np.float32, **kw)


def token_idf(targets):
    """IDF of name and address tokens over the target (S2/S3) records."""
    n = targets.height
    out = {}
    for col in ("name_core", "addr_norm"):
        out[col] = (
            targets.select(pl.col(col).str.split(" ").list.unique().alias("t"))
            .explode("t").filter(pl.col("t") != "")
            .group_by("t").len("df")
            .select("t", (np.log(n) - pl.col("df").log()).cast(pl.Float32).alias("idf"))
        )
    # how many S2/S3 records carry exactly this core name (common names need address support)
    out["name_df"] = targets.group_by("name_core").len("name_df").with_columns(pl.col("name_df").cast(pl.Float32))
    return out


def _idf_feats(df, idf):
    """Rarity-weighted overlap between the two sides' token sets.

    jacc = w(shared) / w(union); cov_i = w(shared) / w(side i); contain = w(shared) /
    min(w(side 1), w(side 2)). Unseen tokens get the maximum IDF.
    """
    res = {}
    base = df.select(pl.int_range(pl.len(), dtype=pl.UInt32).alias("pid"), "name_core_1", "name_core_2",
                     "addr_norm_1", "addr_norm_2")
    for col, key in (("name_core", "n"), ("addr_norm", "a")):
        table = idf[col]
        max_idf = table["idf"].max()
        sides = []
        for side in ("1", "2"):
            sides.append(
                base.select("pid", pl.col(f"{col}_{side}").str.split(" ").list.unique().alias("t"))
                .explode("t").filter(pl.col("t").is_not_null() & (pl.col("t") != ""))
                .join(table, on="t", how="left").with_columns(pl.col("idf").fill_null(max_idf))
            )
        w1 = sides[0].group_by("pid").agg(pl.col("idf").sum().alias("w1"))
        w2 = sides[1].group_by("pid").agg(pl.col("idf").sum().alias("w2"))
        ws = sides[0].join(sides[1].select("pid", "t"), on=["pid", "t"]).group_by("pid").agg(pl.col("idf").sum().alias("ws"))
        m = (base.select("pid").join(w1, on="pid", how="left").join(w2, on="pid", how="left")
             .join(ws, on="pid", how="left").fill_null(0).sort("pid"))
        w1, w2, ws = m["w1"].to_numpy(), m["w2"].to_numpy(), m["ws"].to_numpy()
        with np.errstate(divide="ignore", invalid="ignore"):
            union = w1 + w2 - ws
            res[f"{key}_idf_jacc"] = np.where(union > 0, ws / union, 0)
            if key == "n":
                res["n_idf_cov1"] = np.where(w1 > 0, ws / w1, 0)
                res["n_idf_cov2"] = np.where(w2 > 0, ws / w2, 0)
            else:
                res["a_idf_contain"] = np.where(np.minimum(w1, w2) > 0, ws / np.minimum(w1, w2), 0)
    return {k: v.astype(np.float32) for k, v in res.items()}


def _num_feats(nums1, nums2):
    """Address-number agreement features: Jaccard, shared count, conflict,
    longest-number match, long-number (>= 5 digits) match and conflict."""
    jac, share, conflict, first, leq, lconf = [], [], [], [], [], []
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
        # long numbers (>= 5 digits): PIN / postal codes, long plot numbers
        la = {v for v in a if len(v) >= 5}
        lb = {v for v in b if len(v) >= 5}
        leq.append(1 if la & lb else 0)
        lconf.append(1 if la and lb and not la & lb else 0)
    return jac, share, conflict, first, leq, lconf


def build_features(cands, s1, targets, idf=None):
    """cands: blocking output; s1/targets: normalized frames. Returns cands + FEATURES.

    idf: output of token_idf(); computed from ``targets`` when not given. Pass the
    table computed on *all* S2/S3 records of the split so weights are consistent
    when build_features is called on country or chunk subsets.
    """
    if idf is None:
        idf = token_idf(targets)
    passthrough = [c for c in ("label",) if c in cands.columns]
    cols = ["entity_id", "name_core", "name_legal", "name_nospace", "domain", "addr_norm", "addr_nums", "is_native"]
    left = s1.select(cols).rename({c: c + "_1" for c in cols}).rename({"entity_id_1": "s1_id"})
    right = targets.select(cols).rename({c: c + "_2" for c in cols}).rename({"entity_id_2": "match_id"})
    grp = pl.col("s1_id")
    base = cands.with_columns(
        (pl.col("blk_score") / pl.col("blk_score").max().over(grp)).alias("blk_rel"),
        (pl.col("name_score") / pl.col("name_score").max().over(grp).clip(1e-6)).alias("name_rel"),
        (pl.col("addr_score") / pl.col("addr_score").max().over(grp).clip(1e-6)).alias("addr_rel"),
        (pl.col("combo_score") / pl.col("combo_score").max().over(grp).clip(1e-6)).alias("combo_rel"),
        pl.len().over(grp).alias("n_cands"),
    )
    out = []
    for start in range(0, base.height, CHUNK):
        df = (
            base.slice(start, CHUNK)
            .join(left, on="s1_id", how="left")
            .join(right, on="match_id", how="left")
            .join(idf["name_df"].rename({"name_core": "name_core_2"}), on="name_core_2", how="left")
            .with_columns(
                skeleton(pl.col("name_core_1").str.replace_all(" ", "")).alias("sk1"),
                skeleton(pl.col("name_core_2").str.replace_all(" ", "")).alias("sk2"),
            )
        )
        n1, n2 = df["name_core_1"].to_list(), df["name_core_2"].to_list()
        a1, a2 = df["addr_norm_1"].to_list(), df["addr_norm_2"].to_list()
        jac, share, conflict, first, leq, lconf = _num_feats(df["addr_nums_1"].to_list(), df["addr_nums_2"].to_list())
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
            "long_num_eq": np.array(leq, dtype=np.float32),
            "long_num_conflict": np.array(lconf, dtype=np.float32),
            **_idf_feats(df, idf),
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
            (pl.col("name_core_1") == pl.col("name_core_2")).cast(pl.Float32).alias("exact_name"),
            ((pl.col("name_nospace_1").str.slice(0, 6) == pl.col("name_nospace_2").str.slice(0, 6))
             & (pl.col("name_nospace_1").str.len_chars() >= 6)).cast(pl.Float32).alias("prefix_eq"),
            pl.col("name_df").fill_null(1.0),
        )
        out.append(df.select("s1_id", "match_id", *passthrough,
                             *[pl.col(f).cast(pl.Float32) for f in FEATURES if f not in RIVAL]))
        print(f"  features {min(start + CHUNK, base.height):,}/{base.height:,}")
    # Rival features need every candidate of an S1 at once, so they are computed after
    # the chunks are joined. Callers pass all candidates of each S1 in one call
    # (train: the whole set; predict: S1-id chunks).
    res = pl.concat(out, rechunk=False)
    return res.with_columns(
        pl.col("n_tset").rank("min", descending=True).over(grp).cast(pl.Float32).alias("n_tset_rank"),
        pl.col("a_tset").rank("min", descending=True).over(grp).cast(pl.Float32).alias("a_tset_rank"),
        (pl.col("n_tset").max().over(grp) - pl.col("n_tset")).alias("n_tset_gap"),
        (pl.col("n_tset") >= 90).sum().over(grp).cast(pl.Float32).alias("n_ge90"),
        pl.col("exact_name").sum().over(grp).cast(pl.Float32).alias("n_exact_s1"),
    ).select("s1_id", "match_id", *passthrough, *FEATURES)
