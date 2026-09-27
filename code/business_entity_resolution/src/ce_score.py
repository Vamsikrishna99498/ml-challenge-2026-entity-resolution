"""Score candidate pairs with the fine-tuned cross-encoder (GPU if available, else CPU).

Same tokenization and output as the notebook's Part B: the pair (text1, text2) is
encoded jointly, truncated to MAX_LEN tokens, and sigmoid(logit) is the match
probability. Pairs are processed in order of text length to minimize padding (a large
speed-up on CPU); the output keeps the input order.

    python ce_score.py <pairs.parquet> <model_dir> <out.parquet>
"""

import sys
import time

import numpy as np
import polars as pl

MAX_LEN = 96
BATCH_GPU = 256
BATCH_CPU = 64


def score(pairs_path, model_dir, out_path):
    """Score a band file with the fine-tuned cross-encoder (GPU if available) and write
    (s1_id, match_id, ce_prob)."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(max(1, torch.get_num_threads()))
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device).eval()
    df = pl.read_parquet(pairs_path)
    t1, t2 = df["text1"].to_list(), df["text2"].to_list()
    batch = BATCH_GPU if device == "cuda" else BATCH_CPU
    order = np.argsort((df["text1"].str.len_chars() + df["text2"].str.len_chars()).to_numpy(), kind="stable")
    probs = np.empty(df.height, dtype=np.float32)
    t0 = time.time()
    with torch.no_grad():
        for n, i in enumerate(range(0, df.height, batch)):
            idx = order[i:i + batch]
            enc = tok([t1[j] for j in idx], [t2[j] for j in idx], truncation=True,
                      max_length=MAX_LEN, padding=True, return_tensors="pt").to(device)
            if device == "cuda":
                with torch.autocast("cuda", dtype=torch.float16):
                    logits = model(**enc).logits.squeeze(-1)
            else:
                logits = model(**enc).logits.squeeze(-1)
            probs[idx] = torch.sigmoid(logits.float()).cpu().numpy()
            if n % 2000 == 0:
                print(f"  ce_score {min(i + batch, df.height):,}/{df.height:,} pairs ({time.time() - t0:.0f}s, {device})",
                      flush=True)
    df.select("s1_id", "match_id").with_columns(ce_prob=pl.Series(probs)).write_parquet(out_path)
    print(f"  ce_score done: {df.height:,} pairs in {time.time() - t0:.0f}s on {device}")


def available(model_dir):
    """True if torch/transformers are installed and the model folder is complete."""
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except ImportError:
        return False
    from pathlib import Path
    d = Path(model_dir)
    return (d / "config.json").exists() and any((d / f).exists() for f in ("model.safetensors", "pytorch_model.bin"))


if __name__ == "__main__":
    score(*sys.argv[1:4])
