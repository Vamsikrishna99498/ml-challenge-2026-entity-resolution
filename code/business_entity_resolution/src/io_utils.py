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
    """Parquet cache path for one raw source table."""
    return WORK_DIR / "raw" / f"{split}_source{source}.parquet"


def fingerprint(path):
    """Size + modification time of a source file; caches built from it store this."""
    st = Path(path).stat()
    return f"{st.st_size}:{st.st_mtime_ns}"


def cache_is_fresh(cache, source_file):
    """True if ``cache`` exists and was built from the current ``source_file``.

    Guards against silently reusing caches after the input TSVs were replaced
    (e.g. a new test set dropped into the same data folder)."""
    stamp = Path(str(cache) + ".src")
    return cache.exists() and stamp.exists() and stamp.read_text() == fingerprint(source_file)


def mark_cache(cache, source_file):
    """Record the fingerprint of the TSV a cache was built from."""
    Path(str(cache) + ".src").write_text(fingerprint(source_file))


def load_source(split, source):
    """Load a source table, caching it as parquet (rebuilt when the TSV changes)."""
    pq = raw_parquet_path(split, source)
    tsv = source_tsv_path(split, source)
    if not cache_is_fresh(pq, tsv):
        pq.parent.mkdir(parents=True, exist_ok=True)
        df = read_tsv(tsv, SOURCE_SCHEMA).with_columns(
            pl.col("business_name", "business_address", "country").fill_null(""))
        df.write_parquet(pq)
        mark_cache(pq, tsv)
    return pl.read_parquet(pq)


def load_ground_truth():
    """Train ground truth as a long table: (s1_id, match_id). Singletons have no rows."""
    pq = WORK_DIR / "raw" / "train_ground_truth.parquet"
    gt_tsv = DATA_DIR / "train" / "train_ground_truth.tsv"
    if not cache_is_fresh(pq, gt_tsv):
        pq.parent.mkdir(parents=True, exist_ok=True)
        gt = read_tsv(
            DATA_DIR / "train" / "train_ground_truth.tsv",
            {"source1_entity_id": pl.Utf8, "matched_entity_ids": pl.Utf8},
        )
        gt.write_parquet(pq)
        mark_cache(pq, gt_tsv)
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


def write_id_lists_bucketed(pairs_parquet, s1_ids, path, list_col, n_buckets=16):
    """Memory-lean version of write_id_lists for very large pair sets (e.g. ~90M
    candidate pairs): processes S1 ids in hash buckets, reading only each bucket's
    rows lazily from ``pairs_parquet`` and appending them to one TSV."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ids = pl.DataFrame({"s1_id": s1_ids}).with_columns(
        (pl.col("s1_id").hash(seed=3) % n_buckets).alias("bucket")
    )
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"source1_entity_id\t{list_col}\n")
        for b in range(n_buckets):
            bucket_ids = ids.filter(pl.col("bucket") == b).select("s1_id")
            grouped = (
                pl.scan_parquet(pairs_parquet)
                .select("s1_id", "match_id")
                .filter((pl.col("s1_id").hash(seed=3) % n_buckets) == b)
                .unique()
                .group_by("s1_id")
                .agg(pl.col("match_id").sort().str.join(","))
                .collect()
            )
            out = (
                bucket_ids.join(grouped, on="s1_id", how="left")
                .with_columns(pl.col("match_id").fill_null(""))
            )
            out.write_csv(f, separator="\t", quote_style="never", include_header=False)
