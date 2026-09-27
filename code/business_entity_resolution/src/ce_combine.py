"""Stage 'ce_combine': merge neural (cross-encoder) scores with LightGBM, decide.

For pairs in the uncertain band (LightGBM prob in [BAND_LO, BAND_HI]) a logistic
stacker on (logit lgb_prob, logit ce_prob, their product) replaces the probability;
all other pairs keep lgb_prob.

Honest evaluation on validation: the stacker and the threshold are fit on half A of
the validation S1 entities (split by id hash) and scored on half B, against LightGBM
alone tuned the same way. A paired bootstrap over half-B entities gives a 95% interval
for the F0.5 difference. The neural scores are used only if that interval is above 0
and the gain is at least MIN_GAIN.
"""

import json

import numpy as np
import polars as pl
from sklearn.linear_model import LogisticRegression

import io_utils as io
import prep
from ce_data import BAND_HI, BAND_LO, CE_DIR
from config import SEED, WORK_DIR
from predict import decide

MIN_GAIN = 0.003
N_BOOT = 1000
THRESHOLDS = np.arange(0.40, 0.91, 0.05)


def _logit(x):
    """Numerically safe logit of a probability array."""
    x = np.clip(np.asarray(x, dtype=np.float64), 1e-6, 1 - 1e-6)
    return np.log(x / (1 - x))


def _design(df):
    """Stacker inputs: logit(LightGBM prob), logit(neural prob) and their product."""
    a, b = _logit(df["prob"].to_numpy()), _logit(df["ce_prob"].to_numpy())
    return np.column_stack([a, b, a * b])


def _with_ce(scored, ce):
    """scored: (s1_id, match_id, prob[, label]); ce: (s1_id, match_id, ce_prob)."""
    return scored.join(ce, on=["s1_id", "match_id"], how="left").with_columns(
        in_band=pl.col("prob").is_between(BAND_LO, BAND_HI) & pl.col("ce_prob").is_not_null())


def _apply(df, model):
    """Replace the probability of uncertain-band pairs with the stacker output;
    all other pairs keep their LightGBM probability."""
    band = df.filter(pl.col("in_band"))
    p = model.predict_proba(_design(band))[:, 1] if band.height else np.array([])
    band = band.with_columns(prob=pl.Series(p))
    return pl.concat([df.filter(~pl.col("in_band")).select(band.columns), band]).select(
        "s1_id", "match_id", "prob", *(["label"] if "label" in df.columns else []))


def _entity_f(kept, truth, ids):
    """Per-entity F0.5 (same definition as evaluate.macro_f05), one value per id."""
    k = kept.with_columns(pred=pl.lit(1))
    t = truth.with_columns(true=pl.lit(1))
    j = t.join(k, on=["s1_id", "match_id"], how="full", coalesce=True).fill_null(0)
    g = j.group_by("s1_id").agg(tp=(pl.col("true") * pl.col("pred")).sum(), p=pl.col("pred").sum(), t=pl.col("true").sum())
    g = pl.DataFrame({"s1_id": ids}).join(g, on="s1_id", how="left").fill_null(0)
    f = g.with_columns(f=pl.when((pl.col("t") == 0) & (pl.col("p") == 0)).then(1.0)
                       .when(pl.col("tp") == 0).then(0.0)
                       .otherwise(1.25 * pl.col("tp") / (pl.col("p") + 0.25 * pl.col("t"))))
    return f.sort("s1_id")["f"].to_numpy()


def _best_t(scored, truth, ids):
    """Threshold on THRESHOLDS that maximizes macro F0.5 (after exclusive assignment)."""
    res = {t: _entity_f(decide(scored, t), truth, ids).mean() for t in THRESHOLDS}
    t = max(res, key=res.get)
    return round(float(t), 2), res[t]


def evaluate():
    """Fit the stacker on validation half A, score half B against LightGBM alone with a
    paired bootstrap, then refit on all validation; saves work/ce_decision.json."""
    val_ids = prep.load_val_ids()
    truth = io.load_ground_truth().filter(pl.col("s1_id").is_in(val_ids.implode()))
    scored = _with_ce(pl.read_parquet(WORK_DIR / "val_scored.parquet"), pl.read_parquet(CE_DIR / "ce_scores_val.parquet"))
    half = pl.DataFrame({"s1_id": val_ids}).with_columns(h=(pl.col("s1_id").hash(seed=SEED) % 2))
    ids_a = half.filter(pl.col("h") == 0)["s1_id"].sort()
    ids_b = half.filter(pl.col("h") == 1)["s1_id"].sort()
    part = lambda df, ids: df.filter(pl.col("s1_id").is_in(ids.implode()))
    a, b = part(scored, ids_a), part(scored, ids_b)
    ta, tb = part(truth, ids_a), part(truth, ids_b)

    band_a = a.filter(pl.col("in_band"))
    model = LogisticRegression(C=1.0, max_iter=1000).fit(_design(band_a), band_a["label"].to_numpy())
    t_lgb, _ = _best_t(a.select("s1_id", "match_id", "prob"), ta, ids_a)
    t_ce, _ = _best_t(_apply(a, model), ta, ids_a)

    f_lgb = _entity_f(decide(b.select("s1_id", "match_id", "prob"), t_lgb), tb, ids_b)
    f_ce = _entity_f(decide(_apply(b, model), t_ce), tb, ids_b)
    diff = f_ce - f_lgb
    rng = np.random.default_rng(SEED)
    boots = np.array([diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(N_BOOT)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    gain = float(diff.mean())
    use = bool(lo > 0 and gain >= MIN_GAIN)
    print(f"half B: LightGBM {f_lgb.mean():.4f} (t={t_lgb})  +neural {f_ce.mean():.4f} (t={t_ce})  "
          f"gain {gain:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  -> use neural: {use}")

    # refit on all validation for the test set
    band = scored.filter(pl.col("in_band"))
    final = LogisticRegression(C=1.0, max_iter=1000).fit(_design(band), band["label"].to_numpy())
    t_all, f_all = _best_t(_apply(scored, final), truth, val_ids)
    cfg = {"use_neural": use, "gain_half_b": gain, "ci": [float(lo), float(hi)], "threshold": t_all,
           "val_f05_full_refit": f_all, "coef": final.coef_.tolist(), "intercept": final.intercept_.tolist()}
    (WORK_DIR / "ce_decision.json").write_text(json.dumps(cfg, indent=1))
    return cfg, final


def write_test():
    """Rescore the test band with the stacker and write the submission files."""
    cfg, model = evaluate()
    if not cfg["use_neural"]:
        print("neural scores rejected; test outputs left unchanged")
        return
    scored = _with_ce(pl.read_parquet(WORK_DIR / "test_scored.parquet"), pl.read_parquet(CE_DIR / "ce_scores_test.parquet"))
    _apply(scored, model).write_parquet(WORK_DIR / "test_scored_ce.parquet")
    import predict
    predict.write_outputs(scored_path=WORK_DIR / "test_scored_ce.parquet", threshold=cfg["threshold"])


if __name__ == "__main__":
    write_test()
