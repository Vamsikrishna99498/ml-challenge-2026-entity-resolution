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
from features import FEATURES, build_features, token_idf

# blocking outputs kept in the pairs cache, so features can be rebuilt without re-blocking
CAND_COLS = ["s1_id", "match_id", "name_score", "addr_score", "combo_score", "blk_score", "n_shared", "blk_rank"]

N_TRAIN_S1 = 220_000  # 220k x ~88 candidates (blocking v3) keeps training pairs ~19M (fits 15 GB)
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
    """Parquet cache path of the labelled candidate pairs for one S1 set."""
    return WORK_DIR / f"pairs_{name}.parquet"


def build_pairs(name, s1, targets, labels=None, idf=None):
    """Blocking + features for one S1 set, cached as work/pairs_<name>.parquet.
    Returns the cache path (the wide frame is not kept in memory).

    If the cache exists but lacks some current FEATURES (the feature set changed),
    only the features are rebuilt from the cached blocking candidates.
    """
    path = pairs_path(name)
    if path.exists():
        if set(FEATURES) <= set(pl.read_parquet_schema(path)):
            return path
        print(f"  rebuilding features for {name} from cached candidates")
        cands = pl.read_parquet(path, columns=CAND_COLS)
    else:
        cands = blocking.generate_by_country(s1, targets)
    if labels is not None:  # label the small candidate table, not the wide feature table
        cands = cands.join(labels.with_columns(pl.lit(1, pl.Int8).alias("label")),
                           on=["s1_id", "match_id"], how="left").with_columns(pl.col("label").fill_null(0))
    feats = build_features(cands, s1, targets, idf)
    feats.write_parquet(path)
    return path  # callers load only the columns they need, after freeing inputs


def train_s1_ids():
    """Random sample of N_TRAIN_S1 train S1 ids outside the validation split."""
    val = prep.load_val_ids()
    s1 = prep.load_norm("train", 1).filter(~pl.col("entity_id").is_in(val.implode()))
    return s1.sample(n=N_TRAIN_S1, seed=SEED)["entity_id"]


def build_caches():
    """Blocking + features for the train and validation S1 sets (stage 'pairs')."""
    gt = io.load_ground_truth()
    s1_all = prep.load_norm("train", 1)
    targets = pl.concat([prep.load_norm("train", 2), prep.load_norm("train", 3)])

    val_ids = prep.load_val_ids()
    tr_ids = train_s1_ids()
    idf = token_idf(targets)
    tr_path = build_pairs("train", s1_all.filter(pl.col("entity_id").is_in(tr_ids.implode())), targets, gt, idf)
    va_path = build_pairs("val", s1_all.filter(pl.col("entity_id").is_in(val_ids.implode())), targets, gt, idf)
    return tr_path, va_path


def run():
    """Build or load the pair caches, train LightGBM with early stopping on validation,
    save the model and the scored validation pairs."""
    tr_path, va_path = build_caches()

    x_tr = pl.read_parquet(tr_path, columns=FEATURES).to_numpy()
    y_tr = pl.read_parquet(tr_path, columns=["label"])["label"].to_numpy()
    x_va = pl.read_parquet(va_path, columns=FEATURES).to_numpy()
    va = pl.read_parquet(va_path, columns=["s1_id", "match_id", "label"])
    y_va = va["label"].to_numpy()
    print(f"train pairs {len(y_tr):,} (pos {y_tr.mean():.3f}); val pairs {len(y_va):,}")
    dtr = lgb.Dataset(x_tr, y_tr, feature_name=FEATURES)
    dva = lgb.Dataset(x_va, y_va, reference=dtr)
    model = lgb.train(
        PARAMS, dtr, num_boost_round=MAX_TREES, valid_sets=[dva],
        callbacks=[lgb.early_stopping(50), lgb.log_evaluation(100)],
    )
    model.save_model(str(WORK_DIR / "model.txt"))
    imp = dict(zip(FEATURES, model.feature_importance("gain").round().tolist()))
    print(json.dumps(dict(sorted(imp.items(), key=lambda x: -x[1])), indent=0))

    del dtr, x_tr, y_tr
    va.with_columns(
        pl.Series("prob", model.predict(x_va, num_threads=N_THREADS))
    ).write_parquet(WORK_DIR / "val_scored.parquet")


if __name__ == "__main__":
    run()
