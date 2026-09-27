"""Learned transliteration dictionary for native-script name tokens.

anyascii turns "इंटरनेशनल" into "imtrnesnl", while the Latin record says
"international". In the training ground truth, a native-script S2/S3 name and its
Latin S1 name often have the same number of tokens; aligning them by position and
counting gives a token dictionary (imtrnesnl -> international, projekts -> projects).

Only train entities outside the validation split are used, so validation scores
stay honest. Built purely from the provided training data.
"""

import polars as pl

import io_utils as io
from config import WORK_DIR

MIN_COUNT = 5     # alignment must be seen at least this often
MIN_SHARE = 0.6   # and be the dominant target for that source token


def dict_path():
    return WORK_DIR / "translit.parquet"


def learn(load_norm_raw, val_ids):
    """Learn and save the dictionary. load_norm_raw(split, source) -> normalized frame."""
    gt = io.load_ground_truth().filter(~pl.col("s1_id").is_in(val_ids.implode()))
    s1 = load_norm_raw("train", 1).select(pl.col("entity_id").alias("s1_id"), pl.col("name_core").alias("n1"))
    native = pl.concat([load_norm_raw("train", 2), load_norm_raw("train", 3)]).filter(pl.col("is_native") == 1)
    pairs = (
        gt.join(native.select(pl.col("entity_id").alias("match_id"), pl.col("name_core").alias("n2")), on="match_id")
        .join(s1, on="s1_id")
        .with_columns(pl.col("n1").str.split(" "), pl.col("n2").str.split(" "))
        .filter(pl.col("n1").list.len() == pl.col("n2").list.len())
    )
    aligned = (
        pairs.select(pl.col("n2").alias("src"), pl.col("n1").alias("dst"))
        .explode("src", "dst")
        .filter(pl.col("src") != pl.col("dst"))
    )
    counts = aligned.group_by("src", "dst").len("n")
    totals = aligned.group_by("src").len("tot")
    best = (
        counts.join(totals, on="src")
        .sort("n", descending=True)
        .group_by("src").first()
        .filter((pl.col("n") >= MIN_COUNT) & (pl.col("n") / pl.col("tot") >= MIN_SHARE))
        .select("src", "dst")
    )
    best.write_parquet(dict_path())
    print(f"  transliteration dictionary: {best.height} tokens from {pairs.height:,} aligned names")
    return best


def apply(df, mapping, legal_words):
    """Rewrite name_core / name_nospace of native-script rows using the dictionary.

    Tokens that map onto legal-form words move out of the core name (the legal
    field itself is left as normalized; it already captured transliterated forms
    via the static legal map).
    """
    native = df.filter(pl.col("is_native") == 1)
    if native.height == 0:
        return df
    lookup = dict(zip(mapping["src"].to_list(), mapping["dst"].to_list()))
    fixed = (
        native.select("entity_id", pl.col("name_core").str.split(" ").alias("t"))
        .explode("t")
        .with_columns(pl.col("t").replace(lookup))
        .filter(~pl.col("t").is_in(list(legal_words)) & (pl.col("t") != ""))
        .group_by("entity_id", maintain_order=True)
        .agg(pl.col("t").str.join(" ").alias("name_core_new"))
    )
    return (
        df.join(fixed, on="entity_id", how="left")
        .with_columns(
            pl.coalesce("name_core_new", "name_core").alias("name_core"),
        )
        .with_columns(pl.col("name_core").str.replace_all(" ", "").alias("name_nospace"))
        .drop("name_core_new")
    )
