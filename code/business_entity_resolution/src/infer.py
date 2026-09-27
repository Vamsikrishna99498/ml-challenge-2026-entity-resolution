"""Stage 'infer': produce both submission files for a (new) test set using only the
trained artefacts shipped in ARTIFACT_DIR. No training data and no retraining needed.

    normalize test -> blocking v3 -> LightGBM (model.txt) -> uncertain band
    -> cross-encoder (ce_model/) -> saved logistic stacker -> exclusive assignment
    + threshold -> output/matching_results.tsv, output/candidate_pairs.tsv

If the neural step is unavailable (no torch/transformers, no ce_model/, or --no-neural),
the LightGBM-only result is written with its own tuned threshold, and a warning says so.

Artefacts (ARTIFACT_DIR, default code/business_entity_resolution/artifacts/):
    model.txt          LightGBM matcher
    decision.json      LightGBM threshold + exclusivity (LightGBM-only fallback)
    translit.parquet   learned transliteration dictionary (train ground truth)
    ce_decision.json   stacker coefficients + threshold for LightGBM + neural
    ce_model/          fine-tuned cross-encoder (config, weights, tokenizer)
"""

import json

import numpy as np
import polars as pl

import ce_combine
import ce_data
import ce_score
import predict
import prep
import translit
from config import ARTIFACT_DIR, WORK_DIR

REQUIRED = ["model.txt", "decision.json", "translit.parquet"]


class SavedStacker:
    """Logistic stacker rebuilt from coefficients saved by ce_combine."""

    def __init__(self, cfg):
        self.coef = np.asarray(cfg["coef"], dtype=np.float64).reshape(-1)
        self.intercept = float(np.asarray(cfg["intercept"]).reshape(-1)[0])

    def predict_proba(self, x):
        """Stacker probabilities, shaped like sklearn predict_proba (columns: no match, match)."""
        p = 1.0 / (1.0 + np.exp(-(x @ self.coef + self.intercept)))
        return np.column_stack([1 - p, p])


def run(use_neural=True):
    """Run inference on the test files with the shipped artefacts and write both TSVs;
    falls back to LightGBM-only output if the neural step is unavailable."""
    missing = [f for f in REQUIRED if not (ARTIFACT_DIR / f).exists()]
    if missing:
        raise SystemExit(f"missing artefacts in {ARTIFACT_DIR}: {missing}")
    predict.USE_ARTIFACTS = True
    translit.USE_ARTIFACTS = True

    prep.run(splits=("test",))            # rebuilds caches if the test TSVs changed
    predict.score_test()                  # blocking + LightGBM, candidates to disk

    ce_cfg_path, ce_dir = ARTIFACT_DIR / "ce_decision.json", ARTIFACT_DIR / "ce_model"
    reason = None
    if not use_neural:
        reason = "disabled with --no-neural"
    elif not ce_cfg_path.exists():
        reason = f"{ce_cfg_path} not found"
    elif not ce_score.available(ce_dir):
        reason = "torch/transformers not installed or ce_model/ incomplete"
    if reason:
        print(f"WARNING: neural re-scoring skipped ({reason}); writing the LightGBM-only result")
        predict.write_outputs()
        return

    cfg = json.loads(ce_cfg_path.read_text())
    ce_data.build_band("test", WORK_DIR / "test_scored.parquet", "ce_test.parquet")
    ce_score.score(ce_data.CE_DIR / "ce_test.parquet", ce_dir, ce_data.CE_DIR / "ce_scores_test.parquet")
    scored = ce_combine._with_ce(pl.read_parquet(WORK_DIR / "test_scored.parquet"),
                                 pl.read_parquet(ce_data.CE_DIR / "ce_scores_test.parquet"))
    ce_combine._apply(scored, SavedStacker(cfg)).write_parquet(WORK_DIR / "test_scored_ce.parquet")
    predict.write_outputs(scored_path=WORK_DIR / "test_scored_ce.parquet", threshold=cfg["threshold"])


if __name__ == "__main__":
    import sys
    run(use_neural="--no-neural" not in sys.argv)
