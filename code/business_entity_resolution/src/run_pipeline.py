"""End-to-end entry point.

    python run_pipeline.py --stage all        # prep -> train -> tune -> predict test
    python run_pipeline.py --stage prep       # normalize sources, make validation split
    python run_pipeline.py --stage pairs      # blocking + features for train/val S1 (cached)
    python run_pipeline.py --stage ce_data    # sample the neural re-scorer's training data
    python run_pipeline.py --stage train      # labelled pairs + LightGBM
    python run_pipeline.py --stage tune       # threshold / decision rule on validation
    python run_pipeline.py --stage predict    # score test, write output/*.tsv
"""

import argparse
import time

import ce_data
import predict
import prep
import train

STAGES = {  # "all" runs every stage except ce_data (the neural track is optional)
    "prep": prep.run,
    "pairs": train.build_caches,
    "ce_data": ce_data.build_train,
    "train": train.run,
    "tune": predict.tune_threshold,
    "predict": lambda: (predict.score_test(), predict.write_outputs()),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=[*STAGES, "all"], default="all")
    args = ap.parse_args()
    stages = [s for s in STAGES if s != "ce_data"] if args.stage == "all" else [args.stage]
    for name in stages:
        t = time.time()
        print(f"=== stage {name}")
        STAGES[name]()
        print(f"=== stage {name} done in {time.time() - t:.0f}s")


if __name__ == "__main__":
    main()
