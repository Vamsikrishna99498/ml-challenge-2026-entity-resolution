"""Reading the challenge TSVs and writing the two submission files."""

from pathlib import Path

import polars as pl

from config import DATA_DIR, WORK_DIR

SOURCE_SCHEMA = {
    "entity_id": pl.Utf8,
    "business_name": pl.Utf8,
    "business_address": pl.Utf8,
    "country": pl.Utf8,
}


def read_tsv(path, schema=None):
    """Read a challenge TSV. Quoting is disabled: names/addresses contain raw quotes."""
    return pl.read_csv(
        path,
        separator="\t",
        quote_char=None,
        schema=schema,
        infer_schema=schema is not None,
        infer_schema_length=0 if schema is None else None,
        missing_utf8_is_empty_string=True,
    )


def source_tsv_path(split, source):
    """split: 'train' or 'test'; source: 1, 2 or 3."""
    return DATA_DIR / split / f"{split}_source{source}.tsv"


def raw_parquet_path(split, source):
    return WORK_DIR / "raw" / f"{split}_source{source}.parquet"


def load_source(split, source):
    """Load a source table, caching it as parquet on first use."""
    pq = raw_parquet_path(split, source)
    if not pq.exists():
        pq.parent.mkdir(parents=True, exist_ok=True)
        read_tsv(source_tsv_path(split, source), SOURCE_SCHEMA).write_parquet(pq)
    return pl.read_parquet(pq)


def load_ground_truth():
    """Train ground truth as a long table: (s1_id, match_id). Singletons have no rows."""
    pq = WORK_DIR / "raw" / "train_ground_truth.parquet"
    if not pq.exists():
        pq.parent.mkdir(parents=True, exist_ok=True)
        gt = read_tsv(
            DATA_DIR / "train" / "train_ground_truth.tsv",
            {"source1_entity_id": pl.Utf8, "matched_entity_ids": pl.Utf8},
        )
        gt.write_parquet(pq)
    gt = pl.read_parquet(pq)
    return (
        gt.filter(pl.col("matched_entity_ids") != "")
        .select(
            pl.col("source1_entity_id").alias("s1_id"),
            pl.col("matched_entity_ids").str.split(",").alias("match_id"),
        )
        .explode("match_id")
    )


def write_id_lists(pairs, s1_ids, path, list_col):
    """Write one row per S1 id with a comma-joined list of matched/candidate ids.

    pairs:  DataFrame with columns s1_id, match_id (the kept pairs)
    s1_ids: every S1 id that must appear (empty list when it has no pairs)
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    grouped = (
        pairs.select("s1_id", "match_id")
        .unique()
        .group_by("s1_id")
        .agg(pl.col("match_id").sort().str.join(","))
    )
    out = (
        pl.DataFrame({"s1_id": s1_ids})
        .join(grouped, on="s1_id", how="left")
        .with_columns(pl.col("match_id").fill_null(""))
        .rename({"s1_id": "source1_entity_id", "match_id": list_col})
    )
    out.write_csv(path, separator="\t", quote_style="never")
    return out
