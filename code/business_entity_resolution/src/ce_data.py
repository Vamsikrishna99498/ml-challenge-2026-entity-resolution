"""Stage 'ce_data': datasets for the neural (cross-encoder) re-scorer.

Everything is drawn from the *current* blocking output (work/pairs_*.parquet and the
scored test pairs), so the neural model sees exactly the candidate distribution the
pipeline produces at inference time.

Train set (entity-level stratified sample of TRAIN S1 entities only):
  * whole S1 entities are sampled, never single pairs (pairs of one S1 are correlated);
  * strata = country x has-native-script-match x true-match-count bucket (0, 1, 2-5, 6+),
    each stratum sampled at the same fraction, so natural proportions are kept and
    singletons (no true match) are included;
  * inside a sampled entity: all positives, all hard negatives (blk_rank <= HARD_RANK or
    n_tset >= HARD_TSET) and a uniform RAND_NEG_RATE share of the other negatives;
  * weight = 1 / inclusion probability (1 for kept-with-certainty pairs, 1/rate for the
    random negatives). With weights, the loss estimates the natural-distribution loss.
    The notebook trains *unweighted* by default (USE_WEIGHTS = False): the model is only
    applied to LightGBM's uncertain band, where hard cases dominate, and its output is
    recalibrated by the stacker fit on the natural validation band (ce_combine), so
    up-weighting easy negatives 10x would only add variance.
Monitor set: all candidates of MONITOR_ENTITIES other train S1 entities (natural
distribution, disjoint from the train sample) for held-out loss during training.
Band sets (val / test): pairs whose LightGBM probability is in [BAND_LO, BAND_HI].
"""

import sys

import numpy as np
import polars as pl

import io_utils as io
import prep
import train
from config import SEED, WORK_DIR

TRAIN_ENTITIES = 60_000
MONITOR_ENTITIES = 5_000
HARD_RANK = 10
HARD_TSET = 80
RAND_NEG_RATE = 0.10
BAND_LO, BAND_HI = 0.02, 0.98

CE_DIR = WORK_DIR / "ce"


def _texts(split, ids):
    """entity_id -> 'name | address' from the raw sources (native script kept)."""
    out = []
    for source in (1, 2, 3):
        out.append(
            pl.scan_parquet(io.raw_parquet_path(split, source))
            .filter(pl.col("entity_id").is_in(ids.implode()))
            .select("entity_id", (pl.col("business_name").fill_null("") + " | "
                                  + pl.col("business_address").fill_null("")).alias("text"))
            .collect()
        )
    return pl.concat(out)


def _attach_text(pairs, split):
    """Add the raw "name | address" texts of both records to each pair."""
    ids = pl.concat([pairs["s1_id"], pairs["match_id"]]).unique()
    t = _texts(split, ids)
    return (pairs.join(t.rename({"entity_id": "s1_id", "text": "text1"}), on="s1_id")
                 .join(t.rename({"entity_id": "match_id", "text": "text2"}), on="match_id"))


def _strata(pairs_path):
    """One row per train S1 entity in the pair cache, with its stratum label."""
    # sorted: random draws below are assigned by row order, so the order must be fixed
    ents = pl.scan_parquet(pairs_path).select("s1_id").unique().collect().sort("s1_id")
    gt = io.load_ground_truth()
    counts = gt.group_by("s1_id").len("n_true")
    native = pl.concat([
        pl.scan_parquet(prep.norm_path("train", s)).select(pl.col("entity_id").alias("match_id"), "is_native").collect()
        for s in (2, 3)
    ])
    nat = gt.join(native, on="match_id").group_by("s1_id").agg((pl.col("is_native").max() > 0).alias("has_native"))
    country = pl.scan_parquet(prep.norm_path("train", 1)).select(pl.col("entity_id").alias("s1_id"), "country").collect()
    return (
        ents.join(counts, on="s1_id", how="left").join(nat, on="s1_id", how="left").join(country, on="s1_id", how="left")
        .with_columns(pl.col("n_true").fill_null(0), pl.col("has_native").fill_null(False))
        .with_columns(bucket=pl.when(pl.col("n_true") == 0).then(pl.lit("0"))
                      .when(pl.col("n_true") == 1).then(pl.lit("1"))
                      .when(pl.col("n_true") <= 5).then(pl.lit("2-5")).otherwise(pl.lit("6+")))
        .with_columns(stratum=pl.concat_str(["country", pl.col("has_native").cast(pl.Utf8), "bucket"], separator="|"))
        .sort("s1_id")
    )


def build_train():
    """Build the neural training sample (entity-level stratified) and the monitor set."""
    path = train.pairs_path("train")
    ents = _strata(path)
    rng = np.random.default_rng(SEED)
    ents = ents.with_columns(u=pl.Series(rng.random(ents.height)))
    frac = TRAIN_ENTITIES / ents.height
    # proportional allocation: the same fraction inside every stratum
    ranked = ents.with_columns(
        r=pl.col("u").rank("ordinal").over("stratum"), n=pl.len().over("stratum"))
    chosen = ranked.filter(pl.col("r") <= (pl.col("n") * frac).round().clip(lower_bound=1))
    rest = ranked.join(chosen.select("s1_id"), on="s1_id", how="anti")
    monitor = rest.sort("u").head(MONITOR_ENTITIES)
    print("strata (share of train entities vs sample):")
    print(ents.group_by("stratum").len("all").join(chosen.group_by("stratum").len("sample"), on="stratum", how="left")
          .with_columns((pl.col("all") / pl.col("all").sum()).round(4).alias("p_all"),
                        (pl.col("sample") / pl.col("sample").sum()).round(4).alias("p_sample"))
          .sort("all", descending=True).head(12))

    cols = ["s1_id", "match_id", "label", "blk_rank", "n_tset"]
    pairs = (pl.scan_parquet(path).select(cols).filter(pl.col("s1_id").is_in(chosen["s1_id"].implode()))
             .collect().sort("s1_id", "match_id"))
    hard = (pl.col("label") == 1) | (pl.col("blk_rank") <= HARD_RANK) | (pl.col("n_tset") >= HARD_TSET)
    pairs = pairs.with_columns(u=pl.Series(rng.random(pairs.height)))
    pairs = pairs.filter(hard | (pl.col("u") < RAND_NEG_RATE)).with_columns(
        weight=pl.when(hard).then(1.0).otherwise(1.0 / RAND_NEG_RATE).cast(pl.Float32))
    pairs = _attach_text(pairs.select("s1_id", "match_id", "label", "weight"), "train")
    pairs = pairs.sample(fraction=1.0, shuffle=True, seed=SEED)
    print(f"train: {pairs.height:,} pairs from {chosen.height:,} entities; positives {pairs['label'].mean():.3f}; "
          f"weighted positive rate {float((pairs['label'] * pairs['weight']).sum() / pairs['weight'].sum()):.3f}")

    mon = pl.scan_parquet(path).select("s1_id", "match_id", "label").filter(
        pl.col("s1_id").is_in(monitor["s1_id"].implode())).collect()
    mon = _attach_text(mon, "train")
    print(f"monitor: {mon.height:,} pairs from {monitor.height:,} entities (natural distribution)")
    CE_DIR.mkdir(parents=True, exist_ok=True)
    pairs.write_parquet(CE_DIR / "ce_train.parquet")
    mon.write_parquet(CE_DIR / "ce_monitor.parquet")


def build_band(split, scored_path, out_name):
    """Uncertain band of a scored set (val_scored / test_scored) with texts."""
    sc = pl.read_parquet(scored_path).filter(pl.col("prob").is_between(BAND_LO, BAND_HI))
    keep = ["s1_id", "match_id", "prob"] + (["label"] if "label" in sc.columns else [])
    band = _attach_text(sc.select(keep).rename({"prob": "lgb_prob"}), split)
    CE_DIR.mkdir(parents=True, exist_ok=True)
    band.write_parquet(CE_DIR / out_name)
    print(f"{out_name}: {band.height:,} pairs")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "train"
    if what == "train":
        build_train()
    elif what == "bands":
        build_band("train", WORK_DIR / "val_scored.parquet", "ce_val.parquet")
        build_band("test", WORK_DIR / "test_scored.parquet", "ce_test.parquet")
