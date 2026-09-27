"""Stage 'train': build labelled candidate pairs and fit the LightGBM matcher.

Training pairs come from N_TRAIN_S1 train Source-1 entities outside the validation
split; each is blocked against *all* train S2/S3 records, so the negatives look
exactly like the ones seen at inference time.
"""

import json

import lightgbm as lgb
import numpy as np
import polars as pl

import blocking
import io_utils as io
import prep
from config import N_THREADS, SEED, WORK_DIR
from features import FEATURES, build_features

N_TRAIN_S1 = 400_000
# Capped for inference speed: scoring ~90M test pairs with 1,882 trees took ~50 min;
# validation log loss improved by only ~1% after tree 600.
MAX_TREES = 700

PARAMS = {
    "objective": "binary",
    "learning_rate": 0.1,
    "num_leaves": 127,
    "min_data_in_leaf": 200,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "num_threads": N_THREADS,
    "seed": SEED,
    "verbose": -1,
}


def pairs_path(name):
    return WORK_DIR / f"pairs_{name}.parquet"


def build_pairs(name, s1, targets, labels=None):
    """Blocking + features for one S1 set, cached as work/pairs_<name>.parquet."""
    path = pairs_path(name)
    if path.exists():
        return pl.read_parquet(path)
    cands = blocking.generate_by_country(s1, targets)
    feats = build_features(cands, s1, targets)
    if labels is not None:
        feats = feats.join(labels.with_columns(pl.lit(1, pl.Int8).alias("label")),
                           on=["s1_id", "match_id"], how="left").with_columns(pl.col("label").fill_null(0))
    feats.write_parquet(path)
    return feats


def train_s1_ids():
    val = prep.load_val_ids()
    s1 = prep.load_norm("train", 1).filter(~pl.col("entity_id").is_in(val.implode()))
    return s1.sample(n=N_TRAIN_S1, seed=SEED)["entity_id"]


def run():
    gt = io.load_ground_truth()
    s1_all = prep.load_norm("train", 1)
    targets = pl.concat([prep.load_norm("train", 2), prep.load_norm("train", 3)])

    val_ids = prep.load_val_ids()
    tr_ids = train_s1_ids()
    tr = build_pairs("train", s1_all.filter(pl.col("entity_id").is_in(tr_ids.implode())), targets, gt)
    va = build_pairs("val", s1_all.filter(pl.col("entity_id").is_in(val_ids.implode())), targets, gt)
    del targets
    print(f"train pairs {tr.height:,} (pos {tr['label'].mean():.3f}); val pairs {va.height:,}")

    dtr = lgb.Dataset(tr.select(FEATURES).to_numpy(), tr["label"].to_numpy(), feature_name=FEATURES)
    dva = lgb.Dataset(va.select(FEATURES).to_numpy(), va["label"].to_numpy(), reference=dtr)
    model = lgb.train(
        PARAMS, dtr, num_boost_round=MAX_TREES, valid_sets=[dva],
        callbacks=[lgb.early_stopping(50), lgb.log_evaluation(100)],
    )
    model.save_model(str(WORK_DIR / "model.txt"))
    imp = dict(zip(FEATURES, model.feature_importance("gain").round().tolist()))
    print(json.dumps(dict(sorted(imp.items(), key=lambda x: -x[1])), indent=0))

    va.select("s1_id", "match_id", "label").with_columns(
        pl.Series("prob", model.predict(va.select(FEATURES).to_numpy(), num_threads=N_THREADS))
    ).write_parquet(WORK_DIR / "val_scored.parquet")


if __name__ == "__main__":
    run()
