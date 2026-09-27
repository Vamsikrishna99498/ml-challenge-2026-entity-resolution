# Business Entity Resolution — reproducible pipeline

CPU-only pipeline: rule-based normalization → weighted token blocking → pairwise
similarity features → LightGBM matcher → exclusive assignment + F0.5-tuned threshold.
No external data, APIs or pretrained models are used.

## Environment
Python 3.12, 12 CPU cores, 16 GB RAM (peak usage ≈ 11 GB).

```bash
python3 -m venv .venv && . .venv/bin/activate      # or: uv venv && uv pip install -r requirements.txt
pip install -r requirements.txt
```

## Data layout
By default the pipeline expects the challenge files at `<project>/dataset/{train,test}/`,
where `<project>` is two levels above this folder. Override with environment variables:

```bash
export BER_DATA_DIR=/path/to/dataset      # contains train/ and test/
export BER_WORK_DIR=/path/to/work         # caches + model (≈ 3 GB)
export BER_OUTPUT_DIR=/path/to/output     # matching_results.tsv, candidate_pairs.tsv
```

## Run end to end
```bash
cd src
python run_pipeline.py --stage all
```

Stages (each can be run on its own with `--stage <name>`):

| stage | what it does | output |
|---|---|---|
| `prep` | normalize all 6 source tables, create 10% validation split of train S1 | `work/norm/*.parquet`, `work/val_s1_ids.parquet` |
| `train` | block + featurize 400k train S1 and the validation S1; fit LightGBM | `work/pairs_*.parquet`, `work/model.txt` |
| `tune` | choose decision rule / threshold maximizing macro F0.5 on validation | `work/decision.json` |
| `predict` | block, featurize and score test; write submission files | `output/matching_results.tsv`, `output/candidate_pairs.tsv` |

Then validate:
```bash
python3 ../../../utils/validate_submission.py --matching ../../../output/matching_results.tsv \
    --candidate ../../../output/candidate_pairs.tsv --test-dir ../../../dataset/test
```

## Source files
| file | role |
|---|---|
| `config.py` | paths, seed, validation fraction |
| `io_utils.py` | TSV reading (tab, no quoting) and writing of the two submission files |
| `normalize.py` | transliteration (anyascii), name/legal-form split, address canonicalization, number extraction |
| `prep.py` | normalization cache + validation split |
| `blocking.py` | weighted token blocking (name tokens, phonetic skeletons, bigrams, no-space name/domain, address words, number×word keys) |
| `features.py` | pairwise features (rapidfuzz similarities, number agreement, blocking scores) |
| `train.py` | labelled pair construction, LightGBM training |
| `predict.py` | exclusive assignment, threshold tuning, test scoring, output writing |
| `evaluate.py` | macro F0.5 replica of the leaderboard metric, blocking recall report |
| `run_pipeline.py` | entry point |
