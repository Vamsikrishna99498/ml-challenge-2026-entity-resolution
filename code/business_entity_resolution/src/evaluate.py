"""Macro F0.5 (a replica of the leaderboard metric) and blocking diagnostics."""

import polars as pl

BETA2 = 0.25  # beta = 0.5


def macro_f05(pred, truth, s1_ids):
    """Macro-averaged F0.5 over every S1 id in ``s1_ids``.

    pred, truth: long DataFrames (s1_id, match_id).
    Per entity: empty truth & empty pred -> 1.0; empty truth & any pred -> 0.0;
    otherwise the standard F-beta (0 when there are no true positives).
    """
    pred = pred.select("s1_id", "match_id").unique()
    truth = truth.select("s1_id", "match_id").unique()
    tp = pred.join(truth, on=["s1_id", "match_id"], how="inner").group_by("s1_id").len("tp")
    n_pred = pred.group_by("s1_id").len("n_pred")
    n_true = truth.group_by("s1_id").len("n_true")
    df = (
        pl.DataFrame({"s1_id": s1_ids})
        .join(tp, on="s1_id", how="left")
        .join(n_pred, on="s1_id", how="left")
        .join(n_true, on="s1_id", how="left")
        .fill_null(0)
    )
    p = pl.col("tp") / pl.col("n_pred")
    r = pl.col("tp") / pl.col("n_true")
    f = (
        pl.when((pl.col("n_true") == 0) & (pl.col("n_pred") == 0)).then(1.0)
        .when(pl.col("tp") == 0).then(0.0)
        .otherwise((1 + BETA2) * p * r / (BETA2 * p + r))
    )
    return df.select(f.alias("f")).mean().item()


def blocking_report(cands, truth, s1_ids):
    """Recall ceiling (share of true pairs present in candidates) and size stats."""
    truth = truth.filter(pl.col("s1_id").is_in(s1_ids))
    cands = cands.select("s1_id", "match_id").unique()
    hit = truth.join(cands, on=["s1_id", "match_id"], how="inner").height
    n = len(s1_ids)
    # Best achievable macro F0.5 if the matcher were perfect on these candidates.
    kept = truth.join(cands, on=["s1_id", "match_id"], how="inner")
    ceiling = macro_f05(kept, truth, s1_ids)
    return {
        "pair_recall": hit / max(truth.height, 1),
        "cands_per_s1": cands.height / max(n, 1),
        "n_cands": cands.height,
        "f05_ceiling": ceiling,
    }


if __name__ == "__main__":
    # Self-check against the README example: expected 0.714.
    pred = pl.DataFrame({"s1_id": ["S1-00001"] * 3, "match_id": ["S2-00047", "S2-00193", "S3-00812"]})
    truth = pl.DataFrame({"s1_id": ["S1-00001"] * 2, "match_id": ["S2-00047", "S3-00812"]})
    score = macro_f05(pred, truth, ["S1-00001"])
    print(f"README example F0.5 = {score:.3f} (expected 0.714)")
    # Singleton handling: correct empty -> 1.0, wrong merge on singleton -> 0.0
    s = macro_f05(pred.head(1).with_columns(s1_id=pl.lit("S1-X")), truth, ["S1-00001", "S1-X", "S1-Y"])
    print(f"singleton check = {s:.3f} (expected 0.333: miss, false-merge, correct-empty)")
