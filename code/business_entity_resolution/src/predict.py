"""Stage 'predict': score candidates, apply the decision rule, write submission files.

Decision rule:
  1. Exclusive assignment: every S2/S3 record belongs to at most one S1 entity in
     the training data, so each candidate record is kept only for the S1 entity
     that gives it the highest match probability.
  2. A probability threshold, chosen to maximize macro F0.5 on the validation split.
"""

import json
import re

import lightgbm as lgb
import numpy as np
import polars as pl

import blocking
import io_utils as io
import prep
from config import ARTIFACT_DIR, N_THREADS, OUTPUT_DIR, WORK_DIR
from evaluate import macro_f05
from features import FEATURES, build_features, token_idf

S1_SCORE_CHUNK = 40_000
TEST_S1_BATCH = 150_000  # S1 per blocking batch (bounds memory on the largest country)
MIN_STORE_PROB = 0.02  # keep the uncertain band (for the neural re-scorer); thresholds are far above


USE_ARTIFACTS = False  # set by infer.py: read model/decision from ARTIFACT_DIR


def artifact(name):
    """Trained file: from ARTIFACT_DIR in inference mode, else this run's WORK_DIR."""
    return (ARTIFACT_DIR if USE_ARTIFACTS else WORK_DIR) / name


def decide(scored, threshold, exclusive=True):
    """scored: (s1_id, match_id, prob). Returns the kept (s1_id, match_id) pairs."""
    if exclusive:
        scored = scored.filter(pl.col("prob") == pl.col("prob").max().over("match_id"))
    return scored.filter(pl.col("prob") >= threshold).select("s1_id", "match_id")


def tune_threshold():
    """Grid-search the threshold on validation; save and return the best one."""
    scored = pl.read_parquet(WORK_DIR / "val_scored.parquet")
    truth = io.load_ground_truth()
    val_ids = prep.load_val_ids()
    truth = truth.filter(pl.col("s1_id").is_in(val_ids.implode()))
    results = {}
    for excl in (False, True):
        for t in np.arange(0.20, 0.96, 0.05):
            results[(excl, round(float(t), 2))] = macro_f05(decide(scored, t, excl), truth, val_ids)
    (excl, best_t), best = max(results.items(), key=lambda kv: kv[1])
    for (e, t), f in sorted(results.items()):
        print(f"  exclusive={e!s:5} t={t:.2f}  F0.5={f:.4f}")
    print(f"best: exclusive={excl} t={best_t} F0.5={best:.4f}")
    # per-country breakdown at the chosen setting
    s1 = prep.load_norm("train", 1).filter(pl.col("entity_id").is_in(val_ids.implode()))
    kept = decide(scored, best_t, excl)
    for c in s1["country"].unique().sort():
        ids = s1.filter(pl.col("country") == c)["entity_id"]
        print(f"  {c}: F0.5={macro_f05(kept, truth, ids):.4f}")
    cfg = {"threshold": best_t, "exclusive": excl, "val_f05": best}
    (WORK_DIR / "decision.json").write_text(json.dumps(cfg))
    return cfg


def score_test():
    """Block, featurize and score the full test set with bounded memory.

    One country at a time (records are only compared within a country, so this is
    exact); the target key index is built once per country and S1 records are blocked
    in batches of TEST_S1_BATCH (identical candidates, bounded memory); candidates go to
    disk per batch; only pairs with prob >= MIN_STORE_PROB
    are kept. Filtering before exclusivity gives the same final matches for any
    threshold >= MIN_STORE_PROB: a pair below the threshold is never kept, and the best
    probability of a target that has a kept pair is itself above the threshold.
    """
    model = lgb.Booster(model_file=str(artifact("model.txt")))
    targets = pl.concat([prep.load_norm("test", 2), prep.load_norm("test", 3)])
    idf = token_idf(targets)
    countries = targets["country"].unique().sort().to_list()
    del targets
    s1_countries = prep.load_norm("test", 1)["country"].unique().sort().to_list()
    cand_dir = WORK_DIR / "test_cands"
    cand_dir.mkdir(parents=True, exist_ok=True)
    for f in cand_dir.glob("*.parquet"):
        f.unlink()
    scored = []
    for country in s1_countries:
        print(f"country {country}")
        s1_c = prep.load_norm("test", 1).filter(pl.col("country") == country)
        tg_c = (pl.concat([prep.load_norm("test", 2), prep.load_norm("test", 3)])
                .filter(pl.col("country") == country)) if country in countries else None
        if tg_c is None or tg_c.height == 0:
            continue  # no S2/S3 records for this label: every S1 gets an empty list
        index = blocking.index_targets(tg_c)
        tag = re.sub(r"[^A-Za-z0-9]+", "_", country)
        for b in range(0, s1_c.height, TEST_S1_BATCH):
            cands = blocking.candidates_for(s1_c.slice(b, TEST_S1_BATCH), index, verbose=False)
            cands.select("s1_id", "match_id").write_parquet(cand_dir / f"{tag}_{b // TEST_S1_BATCH:03d}.parquet")
            ids = cands["s1_id"].unique().sort()
            for i in range(0, len(ids), S1_SCORE_CHUNK):
                chunk_ids = ids.slice(i, S1_SCORE_CHUNK)
                ch = cands.filter(pl.col("s1_id").is_in(chunk_ids.implode()))
                f = build_features(ch, s1_c, tg_c, idf)
                prob = model.predict(f.select(FEATURES).to_numpy(), num_threads=N_THREADS)
                scored.append(f.select("s1_id", "match_id").with_columns(pl.Series("prob", prob))
                              .filter(pl.col("prob") >= MIN_STORE_PROB))
                del f, ch
            print(f"  batch {min(b + TEST_S1_BATCH, s1_c.height):,}/{s1_c.height:,} S1: {cands.height:,} candidates")
            del cands
        del index
        del s1_c, tg_c
    scored = pl.concat(scored)
    scored.write_parquet(WORK_DIR / "test_scored.parquet")
    return scored


def write_outputs(scored_path=None, threshold=None):
    """Write both submission files. Defaults: LightGBM test scores and tuned threshold;
    ce_combine passes the stacked scores and its own threshold."""
    cfg = json.loads(artifact("decision.json").read_text())
    s1_ids = io.load_source("test", 1)["entity_id"]
    scored = pl.read_parquet(scored_path or WORK_DIR / "test_scored.parquet")
    kept = decide(scored, cfg["threshold"] if threshold is None else threshold, cfg["exclusive"])
    del scored
    io.write_id_lists(kept, s1_ids, OUTPUT_DIR / "matching_results.tsv", "matched_entity_ids")
    n_empty = len(s1_ids) - kept["s1_id"].n_unique()
    print(f"wrote matching_results.tsv: {kept.height:,} matches, {n_empty:,} S1 with no match")
    del kept
    # candidate_pairs.tsv = the LAST filtering stage, i.e. exactly the pairs the final
    # decision model (neural re-scorer + stacker + exclusive assignment + threshold) runs on:
    #   stage 1 blocking v3        ~150M pairs  (kept in work/test_cands/ for analysis)
    #   stage 2 LightGBM filter    keeps pairs with prob >= MIN_STORE_PROB (0.02), ~7.7M
    #   stage 3 final model        runs only on the stage-2 pairs -> matches are a subset
    # Pairs dropped by stage 2 can never be matched (all thresholds are >= 0.70).
    io.write_id_lists_bucketed(str(WORK_DIR / "test_scored.parquet"), s1_ids,
                               OUTPUT_DIR / "candidate_pairs.tsv", "candidate_entity_ids")
    print("wrote candidate_pairs.tsv (stage-2 candidates fed to the final model)")


if __name__ == "__main__":
    tune_threshold()
    score_test()
    write_outputs()
