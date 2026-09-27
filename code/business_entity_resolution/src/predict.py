"""Stage 'predict': score candidates, apply the decision rule, write submission files.

Decision rule:
  1. Exclusive assignment: every S2/S3 record belongs to at most one S1 entity in
     the training data, so each candidate record is kept only for the S1 entity
     that gives it the highest match probability.
  2. A probability threshold, chosen to maximize macro F0.5 on the validation split.
"""

import json

import lightgbm as lgb
import numpy as np
import polars as pl

import blocking
import io_utils as io
import prep
from config import N_THREADS, OUTPUT_DIR, WORK_DIR
from evaluate import macro_f05
from features import FEATURES, build_features, token_idf

S1_SCORE_CHUNK = 150_000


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
    """Block, featurize and score the full test set, chunked by S1 to bound memory."""
    model = lgb.Booster(model_file=str(WORK_DIR / "model.txt"))
    s1 = prep.load_norm("test", 1)
    targets = pl.concat([prep.load_norm("test", 2), prep.load_norm("test", 3)])
    idf = token_idf(targets)
    scored, cand_parts = [], []
    for country in s1["country"].unique().sort().to_list():
        print(f"country {country}")
        s1_c = s1.filter(pl.col("country") == country)
        tg_c = targets.filter(pl.col("country") == country)
        cands = blocking.generate_candidates(s1_c, tg_c)
        cand_parts.append(cands.select("s1_id", "match_id"))
        ids = cands["s1_id"].unique()
        for i in range(0, len(ids), S1_SCORE_CHUNK):
            chunk_ids = ids.slice(i, S1_SCORE_CHUNK)
            ch = cands.filter(pl.col("s1_id").is_in(chunk_ids.implode()))
            f = build_features(ch, s1_c, tg_c, idf)
            prob = model.predict(f.select(FEATURES).to_numpy(), num_threads=N_THREADS)
            scored.append(f.select("s1_id", "match_id").with_columns(pl.Series("prob", prob)))
        del cands
    scored = pl.concat(scored)
    scored.write_parquet(WORK_DIR / "test_scored.parquet")
    pl.concat(cand_parts).write_parquet(WORK_DIR / "test_candidates.parquet")
    return scored


def write_outputs():
    cfg = json.loads((WORK_DIR / "decision.json").read_text())
    s1_ids = io.load_source("test", 1)["entity_id"]
    scored = pl.read_parquet(WORK_DIR / "test_scored.parquet")
    kept = decide(scored, cfg["threshold"], cfg["exclusive"])
    del scored  # ~90M rows; free before the candidate file is written
    io.write_id_lists(kept, s1_ids, OUTPUT_DIR / "matching_results.tsv", "matched_entity_ids")
    n_empty = len(s1_ids) - kept["s1_id"].n_unique()
    print(f"wrote matching_results.tsv: {kept.height:,} matches, {n_empty:,} S1 with no match")
    del kept
    io.write_id_lists_bucketed(WORK_DIR / "test_candidates.parquet", s1_ids,
                               OUTPUT_DIR / "candidate_pairs.tsv", "candidate_entity_ids")
    print("wrote candidate_pairs.tsv")


if __name__ == "__main__":
    tune_threshold()
    score_test()
    write_outputs()
