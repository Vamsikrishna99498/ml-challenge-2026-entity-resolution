# ML Challenge 2026: Business Entity Resolution Solution

**Team Name:** The Undergrads  
**Team Members:** Srinivas, Farhan Alam, Vangapandu Vamsi Krishna  
**Submission Date:** 27 September 2026

---

## 1. Executive Summary
We built a cascade pipeline. Everything runs on CPU except one GPU fine-tuning step for the neural re-scorer.
- **Rule-based normalization** with a transliteration dictionary learned from the training ground truth.
- **IDF-weighted token blocking with composite keys:** name × address word, exact name, name prefix and address bigram. Pair recall on validation is 97.2%, and the best possible F0.5 is 0.990.
- **A LightGBM matcher** on 51 country-agnostic similarity and rival features. It scores every blocked pair and acts as a filter: pairs below probability 0.02 are dropped.
- **A final decision model** on the remaining pairs:
  - a multilingual cross-encoder re-scores the uncertain band
  - a logistic stacker combines its score with LightGBM's
  - each S2/S3 record is assigned exclusively to its best S1 entity
  - a probability threshold tuned for macro F0.5 makes the final cut

The main innovation was error-driven blocking. 99.8% of the true pairs lost by plain token blocking shared a word with their S1 record, but only a common word whose key was discarded by the frequency cap. Combining two common words into one key makes it rare again, and that raised the recall ceiling from 0.981 to 0.990.

Held-out validation macro F0.5 is **0.9662** with LightGBM alone (US 0.972, India 0.957). An optional multilingual cross-encoder (Apache-2.0, 118M parameters) re-scores the uncertain 2% of pairs; combined with LightGBM through a small stacker, the **final validation F0.5 is 0.9753** (public leaderboard 0.967 with the earlier 1-epoch neural model). Validation has tracked the public leaderboard within ~0.008 across all four submissions (0.937 → 0.948 → 0.958 → 0.967).

---

## 2. Methodology

### 2.1 Problem Analysis
| | S1 | S2 | S3 |
|---|---|---|---|
| train rows | 2.21M | 5.03M | 5.29M |
| test rows | 1.73M | 4.89M | 5.08M |

- **Countries:** train S1 is 60% US and 40% India. Test adds France (259k S1), which is absent from training. Every rule and feature is therefore country-agnostic; `country` is used only to compare records within the same label.
- **Matches per S1:** 0 → 5.6%, 1 → 5.4%, 2–5 → 78%, 6+ → 11%. That averages 3.5 matches per S1.
- **Exclusivity:** in the training data, no S2/S3 record is matched to two different S1 entities (7.64M matched ids, 0 shared). We use this directly in the decision rule. About 26% of S2/S3 records match nothing.
- **Name noise:**
  - native scripts (Devanagari, Tamil, Kannada) and mixed-script names such as `Raj Investments எல்எல்பி`
  - domain-style names (`maurewilliamscolombier.com`)
  - OCR digits (`Consu1tancy`), accents, junk prefixes (`--`, `<<`)
  - legal suffixes that come and go (`Pvt Ltd`, `LLC`, `SARL`, `EI`)
  - DBA or trade names that share nothing with the legal name (`Dréxkor`)
- **Address noise:**
  - 3% empty in S2/S3, and `null` tokens
  - reordered components, uppercase, abbreviations (`ST`/`SAINT`, `TN`, `UP`, `R`/`RUE`)
  - state names in native script
  - number variants (`AF-684` vs `AF-0684`, `45th` vs `45ND`), and house numbers that are truncated or missing

### 2.2 Solution Strategy
**Approach type:** a hybrid cascade:
1. blocking
2. gradient-boosted classifier (also the candidate filter)
3. neural cross-encoder re-scoring of the uncertain pairs, with a logistic stacker
4. a global decision rule (exclusive assignment + threshold)

**Core innovations:**
1. A **learned transliteration dictionary.** Native-script and Latin versions of the same name in the training ground truth are aligned token by token (496 mappings, e.g. `imtrnesnl → international`). It covers 67% of native-script name tokens in test.
2. **Composite blocking keys**, derived from an analysis of the true pairs that blocking missed.
3. **Rival features and exclusive assignment**, which judge a candidate against the other candidates of the same S1 entity and against the other S1 entities competing for the same S2/S3 record.

**Validation protocol:**
- 10% of train S1 entities are held out (220,682 entities, split by S1 id). Their candidates are blocked against **all** train S2/S3 records, so the difficulty is realistic.
- All model, feature and threshold decisions were made on this split, and every reported score is macro F0.5 computed exactly like the leaderboard, with singletons included.

---

## 3. Candidate Generation (Blocking)
Records are normalized first (`normalize.py`):
- anyascii transliteration, then the learned dictionary
- lower-casing; `&` becomes "and"; OCR digit repair
- legal-form words moved to a separate field
- address abbreviations canonicalized; numbers extracted with leading zeros stripped

**Blocking keys** (`blocking.py`). Each record emits hashed keys, and records are compared only within the same country label:

| type | key | recovers |
|---|---|---|
| n | name token | normal overlap |
| k | consonant skeleton of a token | typos, transliteration |
| b | name token bigram | common words that are specific in pairs |
| z | name without spaces; domain stem | domain-style names |
| e | exact core name | identical names |
| p | first 6 characters of the no-space name | truncated names / suffix noise |
| a | address word | same street or city |
| m | house number × address word | same building, DBA names |
| g | address word bigram | same street without a house number |
| x | name token × address word | common name + same city |

- **Frequency cap and scoring:** keys shared by more than 400 target records are dropped. Each S1-target pair is scored by the summed IDF of shared keys, split into name, address and combo scores.
- **What we keep per S1:** the union of the top 70 by total score and the top 25 / 25 / 20 by name, address and combo score.
- **Determinism:** ties at the cut are broken by target row id, and scores are summed in float64. Two independent runs give identical candidates.
- **Bounded memory:** at test time the target index is built once per country, and S1 records are processed in batches of 150k. This gives exactly the same output as a single call.

**Recall on validation:**

| blocking version | pair recall | candidates / S1 | F0.5 ceiling (perfect matcher) |
|---|---|---|---|
| v1: n, k, z, b, a, m keys, top-50/20/20 | 93.5% | 54 | 0.975 |
| v2: + learned transliteration | 94.2% | 54 | – (not measured) |
| v2 + larger top-K (70/25/25) | 94.7% | 73 | 0.981 |
| **v3: + e, p, g, x composite keys** | **97.2%** (US 98.0%, India 96.0%) | **88** | **0.990** |

**Candidate pairs on test (a three-stage cascade):**

| stage | what it does | test pairs |
|---|---|---|
| 1. blocking v3 | the keys above, top-K per score channel | ~150M (~87 per S1) |
| 2. LightGBM filter | scores every stage-1 pair and keeps those with probability ≥ 0.02 | **7,665,145** |
| 3. final model | neural re-scorer + stacker + exclusive assignment + threshold, run **only** on the stage-2 pairs | 5,684,262 matches |

Following the instruction that `candidate_pairs.tsv` is the *last* filtering stage (the set the final model actually runs inference on), `output/candidate_pairs.tsv` contains the **7,665,145 stage-2 pairs**:
- Every final match is among them, as the validator confirms.
- A stage-1 pair dropped at stage 2 can never be matched, because every decision threshold is ≥ 0.70.
- The full stage-1 blocking output is kept and can be regenerated with `predict.score_test()`, which writes it to `work/test_cands/`. Stage-1 blocking recall is reported above (97.2% on validation).
- **Note:** `candidate_pairs.tsv` is the output of blocking **and** the LightGBM filter, so a recall ceiling measured from it covers both stages. The blocking-only recall is 97.2% (validation).

**How true matches were protected:**
- Several independent key families cover names, phonetic forms, addresses and name × address combinations.
- Separate top-K lists per score channel mean a match can survive through its address alone, or its name alone.
- The key design was driven by a categorised analysis of the missed true pairs:

  | share of misses | category |
  |---|---|
  | 64% | shared common words |
  | 22% | name only, with an empty address |
  | 14% | address only |
  | 0.2% | no shared word at all |

---

## 4. Matching Model
**Features (51, all country-agnostic; `features.py`):**
- **Blocking evidence:** name, address, combo and total IDF scores; number of shared keys; blocking rank; score relative to the best candidate of the same S1; candidate count.
- **Name:**
  - rapidfuzz ratio, token-sort, token-set, partial and Jaro-Winkler on the core name
  - skeleton similarity; no-space and domain partial match
  - legal-form equal / conflict; lengths and token-count difference; native-script flags
  - IDF-weighted token Jaccard and coverage
  - exact-name and 6-character-prefix agreement
  - name frequency (how many S2/S3 records carry this exact name)
- **Address:**
  - ratio, token-set and partial token-set; empty-address flags
  - number Jaccard, shared count, conflict and longest-number agreement
  - long-number (PIN / postal code) match and conflict
  - IDF-weighted address Jaccard and containment
- **Rivals** (context of the same S1): rank of name and address similarity among its candidates, gap to the best name similarity, number of candidates with name similarity ≥ 90, and number of exact-name candidates.
- **Source:** S2 vs S3.

**Model type:** LightGBM binary classifier (MIT license, a few MB).
- Parameters: 700 trees, learning rate 0.1, 127 leaves, min_data_in_leaf 200, feature/bagging fraction 0.8, L2 = 1.
- Trained on 19.3M labelled candidate pairs from 220k training S1 entities, blocked exactly as at inference time.
- Most important features by gain: blk_score, blk_rank, num_jacc, dom_partial, num_conflict, n_tsort, a_idf_contain, n_jw, a_ratio, a_tset.

**Decision rule and threshold selection:**
1. **Exclusive assignment:** each S2/S3 record is kept only for the S1 entity that gives it the highest probability, since this is always the case in the training data.
2. **Threshold:** a grid search maximizes macro F0.5 on the validation split. For LightGBM alone the chosen value is **0.75**, and the curve is flat between 0.65 and 0.80. With the neural stacker, the final submitted pipeline uses **0.70**; see the neural re-scorer section below.

   F0.5 penalizes a wrong match four times more than a missed one. A candidate is worth adding only if its probability exceeds F / 1.25, where F is the entity's current F0.5, which explains the high threshold.
3. **Rejected alternatives:** expected-F0.5 per-entity decoding (0.9480 vs 0.9494 at the time) and a stage-2 "rivals" model on stage-1 probabilities (−0.0005). The fixed threshold was better calibrated.

**Optional neural re-scorer** (`ce_data.py`, `notebooks/ce_lightning.ipynb`, `ce_combine.py`):
- A multilingual cross-encoder, `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (Apache-2.0, 118M parameters), fine-tuned on a GPU (final model: the 1.5-epoch checkpoint of a 3-epoch run; an earlier 1-epoch model gave the E6 submission).
- **Training sample:** 2.1M pairs from an entity-level, stratified sample of training S1 entities (country × native-script × match-count bucket, proportional allocation), containing all positives, all hard negatives and 10% of other negatives.
- **Held-out monitor:** log loss 0.0077 / AUC 0.99978 after 1 epoch; **0.0062 / 0.99985** for the final 1.5-epoch checkpoint.
- **How it is used:** it re-scores only the uncertain band (LightGBM probability 0.02–0.98). A logistic stacker combines it with LightGBM.
- **Acceptance rule:** it is used only if, on held-out validation half B, the gain over LightGBM alone is ≥ +0.003 with a paired-bootstrap 95% interval above zero. **Result:** accepted. Final model: on validation half B, F0.5 went from 0.9659 (LightGBM alone) to **0.9748** (+ neural), a gain of +0.0088 with a 95% bootstrap interval of [+0.0084, +0.0093]. After refitting on all of validation, F0.5 is **0.9753** at threshold 0.70. Uncertain-band AUC: neural 0.955 vs LightGBM 0.919. (The 1-epoch model, E6: half B 0.9742, refit 0.9747.)

---

## 5. Results & Error Analysis
| version | change | validation macro F0.5 | public leaderboard |
|---|---|---|---|
| v1 | baseline blocking + 34 features | 0.9455 | 0.937 |
| v2 | learned transliteration dictionary | 0.9494 | – |
| E2 | IDF-weighted and long-number features | 0.9547 | – |
| E4 | larger candidate lists | 0.9559 | 0.948 |
| E5 | blocking v3 + 51 features (composite keys, rivals) | 0.9662 (US 0.9722, India 0.9572) | 0.958 |
| E6 | + neural cross-encoder (1 epoch) on the uncertain band, logistic stacker | 0.9747 (half-B gain +0.0082) | 0.967 |
| **E7 (final)** | **neural re-scorer: 1.5-epoch checkpoint** | **0.9753** (half-B gain +0.0088) | [pending] |

- **F0.5 score (macro, validation):** **0.9753** for the final pipeline (0.9662 with LightGBM alone). The blocking ceiling is 0.990, so ~0.016 is lost in matching and ~0.010 in blocking.
- **Common false positives (wrong merges):**
  - Look-alike businesses in the same area: chains, branches, and family firms with near-identical names (70% of wrong merges have name similarity ≥ 90).
  - Records with empty addresses, where only the name is available.
  - Some pairs that look like true duplicates by name and address but are separate entities in the ground truth.
- **Common false negatives (missed matches):**
  - Name-only S2/S3 records with empty addresses (a third of model misses).
  - Heavy typos combined with a partial address.
  - Native-script names whose tokens are not in the learned dictionary.
  - True pairs that blocking never proposed (2.8% of pairs, mostly India).

---

## 6. Conclusion
Error analysis drove every major gain:
- aligning native-script names with their Latin versions
- weighting evidence by rarity
- composite keys that make common words discriminative again

Together these took validation F0.5 from 0.9455 to 0.9662 with a CPU-only LightGBM pipeline. A multilingual cross-encoder then re-scored only the uncertain 2% of pairs and added +0.008, for a final **0.9753 on validation** (0.967 on the public leaderboard with the 1-epoch model). The remaining gap is mostly look-alike businesses and name-only records. Keeping train, validation and test on exactly the same blocking procedure, and tuning directly on the leaderboard metric, made validation a reliable guide throughout.

---

## Appendix

### A. Code Artefacts
The code is in `code/business_entity_resolution/`: all source in `src/`, plus `README.md` and `requirements.txt` with pinned versions. Everything runs from one entry point:
```bash
cd code/business_entity_resolution/src
python run_pipeline.py --stage all      # prep → pairs → train → tune → predict
```
It writes `output/matching_results.tsv` and `output/candidate_pairs.tsv` (LightGBM-only; full retrain).

**Predicting on a new test set without retraining:** `python run_pipeline.py --stage infer` uses the trained artefacts shipped in `code/business_entity_resolution/artifacts/`: the LightGBM model, thresholds, the transliteration dictionary and the stacker coefficients.

The fine-tuned cross-encoder (`ce_model/`, ~450 MB) is **not included**, because of the upload size limit. It is re-created with notebook Part A and placed in `artifacts/ce_model/`. Without it, `--stage infer` writes the LightGBM-only result (validation 0.9662). Caches are fingerprinted against the source TSVs, so replaced test files are always re-read. Rebuilding the stacker from the saved coefficients reproduces the submitted file exactly. Stages can be run one at a time with `--stage prep|pairs|train|tune|predict`.

The optional neural track:
1. `--stage ce_data`
2. the notebook on a GPU
3. `python ce_combine.py`

Key modules:

| module | purpose |
|---|---|
| `normalize.py`, `translit.py` | normalization and the learned dictionary |
| `blocking.py` | candidate generation |
| `features.py` | pairwise features |
| `train.py` | model training |
| `predict.py` | threshold tuning, test scoring, writing outputs |
| `evaluate.py` | leaderboard-metric replica |

**Hardware:** 12 CPU cores and 16 GB RAM; peak RAM ≈ 13.5 GB. End-to-end runtime ≈ 1 h 45 min.

### B. Additional Results
Threshold curve (v1 model, validation): 0.40 → 0.938, 0.60 → 0.945, 0.70 → 0.9455, 0.80 → 0.944, 0.90 → 0.938. It is flat around the optimum, so the chosen threshold is robust to small calibration shifts on test (e.g. France).
