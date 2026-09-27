# Business Entity Resolution: reproducible pipeline

These are the final submission's matches (validation macro F0.5 **0.9753**; public leaderboard 0.967 with the earlier 1-epoch neural model). The pipeline has five parts:
1. **Normalization.** Rule-based, with a transliteration dictionary learned from the training ground truth.
2. **Blocking v3.** IDF-weighted token blocking with composite keys.
3. **LightGBM matcher.** 51 country-agnostic features.
4. **Neural re-scoring.** A multilingual cross-encoder re-scores the uncertain band (LightGBM probability 0.02–0.98), and a logistic stacker combines the two scores.
5. **Decision.** Exclusive assignment of each S2/S3 record to its best S1, then a threshold tuned for F0.5.

No external data, APIs or lookups are used. The only pretrained model is `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (Apache-2.0, 118M parameters). It is downloaded once from the Hugging Face Hub and fine-tuned on the training pairs.

## 1. Environment
```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt          # CPU pipeline (Python 3.12)
pip install -r requirements-gpu.txt      # neural step (torch + transformers); CPU also works, just slower
```
- **Hardware used:** 12 CPU cores, 16 GB RAM; peak RAM 13.5 GB. The neural fine-tuning ran on one NVIDIA GPU with 20 GB.
- On a 16 GB machine, run heavy stages under a memory cap, so a spike kills only the job and not the machine:
  `systemd-run --user --scope -p MemoryMax=13G -p MemorySwapMax=0 python run_pipeline.py ...`

## 2. Data and folders
By default the challenge data is expected at `<root>/dataset/{train,test}/*.tsv`, where `<root>` is two levels above this folder. Override the locations with environment variables:
```bash
export BER_DATA_DIR=/path/to/dataset       # contains train/ and test/
export BER_WORK_DIR=/path/to/work          # caches, models, intermediate files (~15 GB)
export BER_OUTPUT_DIR=/path/to/output      # matching_results.tsv, candidate_pairs.tsv
export BER_ARTIFACT_DIR=/path/to/artifacts # default: ./artifacts (shipped trained files)
```
- Every cache records the size and modification time of the TSV it was built from. **If a TSV is replaced, the cache is rebuilt automatically**, so a new test set can be placed in the same folder.
- Test-time candidates, scores and outputs are always recomputed.

## 3. Option A: predict on a (new) test set with the shipped models (no training)
```bash
cd src
python run_pipeline.py --stage infer               # LightGBM + neural + stacker
python run_pipeline.py --stage infer --no-neural   # LightGBM only (no torch needed)
```
This needs only `dataset/test/test_source{1,2,3}.tsv` and the files in `artifacts/`:

| artefact | contents |
|---|---|
| `model.txt` | LightGBM matcher (E5) |
| `decision.json` | LightGBM threshold 0.75 + exclusivity (used by `--no-neural`) |
| `translit.parquet` | learned transliteration dictionary |
| `ce_decision.json` | stacker coefficients + threshold 0.70 for LightGBM + neural |
| `ce_model/` | fine-tuned cross-encoder (config, weights, tokenizer). **Not in the submission zip** (~450 MB, over the upload limit): train it with notebook Part A and copy it here. Without it, `infer` writes the LightGBM-only result. |

**Steps:**
1. Normalize the test sources.
2. Block (blocking v3, one country at a time, S1 in batches of 150k).
3. Score with LightGBM.
4. Re-score the uncertain band with the cross-encoder (GPU if available, otherwise CPU).
5. Apply the stacker.
6. Apply exclusive assignment and the threshold.
7. Write both TSVs.

**Robustness:**
- Any `country` label is accepted, including ones unseen in training; records are compared only within the same label.
- A country with no S2/S3 records gets empty match lists, and every test S1 gets exactly one output row.
- If `torch`/`transformers` or `ce_model/` are missing, the LightGBM-only result is written and a warning is printed.

**Runtime on the full test set:** about 50 min for blocking and LightGBM, plus the neural band (~2.7M pairs): about 9 min on a GPU or about 1–2 h on CPU.

We checked that rebuilding the stacker from `ce_decision.json` reproduces the submitted `matching_results.tsv` exactly (5,684,262 matches).

## 4. Option B: full retrain from the training data
```bash
cd src
python run_pipeline.py --stage all        # prep -> pairs -> train -> tune -> predict (LightGBM-only outputs)
python run_pipeline.py --stage ce_data    # neural training sample -> work/ce/ce_train.parquet, ce_monitor.parquet
python ce_data.py bands                   # uncertain bands -> work/ce/ce_val.parquet, ce_test.parquet
# GPU: run ../notebooks/ce_lightning.ipynb
#   Part A (RUN_TRAINING=True) trains ce_model/ from ce_train/ce_monitor
#   Part B (RUN_TRAINING=False) writes ce_scores_val.parquet, ce_scores_test.parquet
# copy ce_scores_*.parquet into work/ce/
python ce_combine.py                      # stacker (fit on validation), gate check, final output/*.tsv
```

| stage | time | peak RAM | output |
|---|---|---|---|
| `prep` | ~3 min | ~8 GB | `work/norm/*.parquet`, validation split, `work/translit.parquet` |
| `pairs` | ~11 min | 13.4 GB | `work/pairs_{train,val}.parquet` (blocking v3 + 51 features) |
| `train` | ~13 min | 13.2 GB | `work/model.txt`, `work/val_scored.parquet` |
| `tune` | ~1 min | low | `work/decision.json` |
| `predict` | ~50 min | 13.5 GB | `work/test_scored.parquet`, `output/*.tsv` |
| `ce_data` + `bands` | ~1 min | ~3 GB | `work/ce/*.parquet` |
| notebook | ~30 min train + ~9 min scoring (GPU) | | `ce_model/`, `ce_scores_*.parquet` |
| `ce_combine.py` | ~2 min | ~5 GB | `work/ce_decision.json`, final `output/*.tsv` |

- **Seeds are fixed, and blocking is deterministic** (identical candidates across runs).
- **GPU fine-tuning** can differ slightly between hardware and library versions. The stacker and threshold are refit on validation, which absorbs such differences.
- To use a retrained model for Option A, copy `work/model.txt`, `work/decision.json`, `work/translit.parquet`, `work/ce_decision.json` and `ce_model/` into `artifacts/`.

## 5. Validate the outputs
```bash
python3 ../../../utils/validate_submission.py --matching $BER_OUTPUT_DIR/matching_results.tsv \
    --candidate $BER_OUTPUT_DIR/candidate_pairs.tsv --test-dir $BER_DATA_DIR/test
```
`candidate_pairs.tsv` is the **last filtering stage**: the pairs the final model (neural re-scorer + stacker + decision) runs on. The pipeline is a cascade:
1. **Blocking v3** proposes ~150M test pairs, written to `work/test_cands/`.
2. **LightGBM** keeps the pairs with probability ≥ 0.02: 7,665,145 pairs, stored in `work/test_scored.parquet`.
3. **The final model** decides among those stage-2 pairs only.

Every match is therefore a subset of `candidate_pairs.tsv`.

## 6. Source files
| file | role |
|---|---|
| `config.py` | paths (env overridable), seed, validation fraction |
| `io_utils.py` | TSV reading (tab, no quoting), fingerprinted caches, writing the two submission files |
| `normalize.py` | transliteration (anyascii), name / legal-form split, address canonicalization, number extraction |
| `translit.py` | learned native-script → Latin token dictionary |
| `prep.py` | normalization cache, validation split, dictionary learning |
| `blocking.py` | blocking v3 (10 key types, IDF scoring, top-K per score channel, batched and deterministic) |
| `features.py` | 51 pairwise features (similarities, rarity, numbers, rivals) |
| `train.py` | pair caches, LightGBM training |
| `predict.py` | threshold tuning, memory-bounded test scoring, output writing |
| `evaluate.py` | macro F0.5 replica of the leaderboard metric, blocking recall report |
| `ce_data.py` | neural training sample (entity-level stratified) and uncertain-band export |
| `ce_score.py` | cross-encoder scoring (GPU or CPU) |
| `ce_combine.py` | stacker, held-out gain + bootstrap gate, final outputs |
| `infer.py` | Option A: inference on new test data from the shipped artefacts |
| `run_pipeline.py` | entry point |
| `../notebooks/ce_lightning.ipynb` | GPU notebook: fine-tune (Part A) and score (Part B) the cross-encoder |
