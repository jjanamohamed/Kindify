# After Milestone 3: Stress Testing and Retraining MARBERTv2

> **Post-run data-audit update (2026-12-22):** pair IDs 460/461 were corrected after the saved J11 results, and pair 96 was moved to the held-out test group with its cross-label near-duplicate pair 480. The results below and files under `j11_out/` are historical pre-correction results; they do not validate the corrected pair dataset. Rebuild/verify the split and retrain before reporting new pair-test performance. No retraining was run as part of this audit.

`J11_corrected_Colab.ipynb` is the separate fresh-output retraining handoff. It checks the corrected CSV and writes to `kindify_j11_corrected_out`, keeping historical `j11_out` untouched. Its HAYAA review gate is intentionally closed: do not enable it until the exact cleaned HAYAA revision and all 90 saved row decisions have been checked against original text. This bundle does not contain that text or snapshot.

A good test score can hide weak spots. This phase stress-tested the best model with deliberately hard comments, found what it misses and why, and retrained it on a small, targeted dataset under strict rules against leakage.

---

## Research questions of this phase

| # | Question | Short answer |
|---|---|---|
| Q7 | What does the best model still miss, and why? | Threats and indirect insults: HAYAA's labels taught it they are Safe; messy input also confused it |
| Q8 | Can cleaning the input fix part of it, without retraining? | Partly: 16 → 26 of 58 toxic stress-test cases caught |
| Q9 | Can a small targeted dataset fix the blind spot without hurting overall accuracy? | Partly: held-out threats and indirect insults caught 7% → 42%, no new false alarms, −0.007 F1. The goal of ~80% was not reached |

---

## 1. The stress test: Extreme Testing Suite

A hand-made set of **140 hard comments** (`scripts/extreme_suite.py`): Egyptian indirect insults, sarcasm, other dialects, Franco-Arabic, English and code-switching, disguised spelling, negation, emojis and symbols, very short and very long texts, threats, and nonsense input. 100 cases have a clear Toxic/Safe answer (58 Toxic, 42 Safe).

**Rule:** the suite is a final test only. It is never used for training, thresholds or rules.

**First result:** MARBERTv2 never called a Safe comment Toxic, but caught only **16 of 58** toxic ones.

### Diagnosis: two different causes
1. **Input the model had never seen.** HAYAA's training text has no stretched letters, diacritics, invisible characters, Latin letters or emojis, so "غببببي", "enta 8aby" and "انت💀غبي" looked foreign.
2. **What the labels taught.** HAYAA labels many threats and indirect insults Safe, so the model learned that they are acceptable. Only retraining can change this.

## 2. The demo layer (`kindify_extras.py`, in the project root)

The layer prepares the input and summarizes the verdicts. **It is not part of the evaluated models.**

| Technique | What it does |
|---|---|
| Cleaning | Removes what HAYAA's text never contains: diacritics, tatweel, stretched letters, invisible characters; joins dotted or spaced-out letters ("غ ب ي" → "غبي"); keeps emojis for the retrained model |
| Franco-Arabic → Arabic | Number-to-letter rules (3→ع, 7→ح, 5→خ, 8→غ …), vowel rules and a general word list |
| English → Arabic | Local OPUS-MT model (`Helsinki-NLP/opus-mt-en-ar`) |
| Input check | **Unsupported** for symbols, numbers, links or one repeated letter; emoji-only input is **Context-dependent** |
| Overall answer | Toxic or Safe when the models agree; Context-dependent when they disagree or MARBERTv2 is close to its threshold (within 30% of the gap from the threshold to 0 or 1) |

**Effect (Q8):** MARBERTv2 correct 58 → 64 of 100; toxic caught 16 → 26 of 58; no Safe comment gets an overall Toxic answer (`suite_results_before.csv`, `suite_results_demo_layer.csv`).

## 3. Retraining MARBERTv2

### Why continued training, and not something else
Eight options were compared: stop here, a word-list flag, a full retrain, continued training, a separate small model, a large language model as judge, large-model relabelling, and lowering the threshold. **Continued training of the existing model on targeted data** was chosen: the gap comes from *what* the model was taught, not *how much* it saw, so a small, focused dataset is the most direct fix and costs far less GPU time. A cheap test with the hybrid LR came first.

### The new data (`data/`)

| Data | Size | Purpose |
|---|---|---|
| **Toxic/Safe pairs** (in the repo) | 494 pairs, 988 sentences | Each pair uses the same words with opposite meaning — a threat against a person vs the same words about an object, an insult vs a compliment — so the model must learn meaning, not single words. Egyptian (60%) and other dialects. |
| HAYAA relabels (row positions in the repo) | 90 rows | Safe-labelled training rows matching strict threat patterns, relabelled under an agreed definition: 60 Toxic, 29 Safe, 1 dropped |
| OSACT5 tweets (local) | 4,929 tweets | Arabic tweets with emojis, which HAYAA lacks |

`data/pairs_all.csv` lists every sentence with its label, category, dialect and split; the 10 `data/pairs_b*.py` files are the drafted batches it is built from (`scripts/build_pairs.py`). The HAYAA relabels and the one excluded HAYAA row are published without their text, as row positions plus labels: `data/hayaa_relabel_rows.csv` (`train_row`, `key_md5`, `action`, `new_label`, `reason`) and `data/hayaa_exclude_rows.csv`. `train_row` is the row's position in the train split of `clean_v1.parquet`, which the Milestone 2 notebook builds from the public HAYAA dataset; the training scripts look each row up there and check it against `key_md5` (the MD5 of the row's near-duplicate key), so they stop if the rebuilt HAYAA data differs. The files were made from the local review sheets with `scripts/export_hayaa_rows.py`. OSACT5 stays local because it is another dataset's text; rebuild it with `scripts/build_osact5.py` (it downloads OSACT5 from Hugging Face). With these files the retraining can be rerun from the repo.

### Safeguards against leakage and bias
- **Away from the suite:** any draft with character 3-gram similarity ≥ 0.35 to a suite case was rejected.
- **Away from HAYAA's test data:** no new sentence matches HAYAA's validation or test sets (same near-duplicate key as the cleaning). One HAYAA training row that duplicated a held-out test sentence was excluded.
- **Held-out test (historical run):** pairs split by idea group: 70% train, 15% validation, **15% test** (73 pairs before the audit update above). The corrected source now yields 346 train, 74 validation, 74 test pairs and has no cross-split 3-gram near-duplicate at the configured 0.35 threshold.
- **Goals fixed before training**, judged on the held-out pairs: about **80%** of Toxic caught; **≤ 10%** of Safe look-alikes called Toxic; HAYAA test F1 drop **≤ 0.01**.

### Training steps
| Step | Script | What |
|---|---|---|
| 1. Cheap test | `scripts/j11a_lr.py`, `J11a_Colab.ipynb` | Hybrid LR retrained with the new data. The refit reproduces the Milestone 3 scores exactly (max difference 2.7e-13). |
| 2. MARBERTv2 | `scripts/j11_marbert.py`, `J11_Colab.ipynb` (run with output: `J11_Colab_run.ipynb`); the trained model is the [v1.0 release file](https://github.com/iceltamer/kindify/releases/tag/v1.0) | Historical run used 694 pair sentences ×5. The corrected builder now has 692 training pair sentences; this model must be retrained before it can represent the corrected dataset. The historical setup used 40,000 HAYAA rows, relabels, OSACT5 once, and 2 epochs on a T4 GPU. |
| 3. Evaluation | `scripts/j12_evaluate.py` | One table, and the suite run once (`j12_table.csv`, `suite_results_j11.csv`, `j11_out/j11_pairs_test.csv`) |

## 4. Results

**Held-out pairs** (73 Toxic, 73 Safe):

| Model | HAYAA test F1 | Toxic caught | Threats | Indirect | Safe called Toxic |
|---|---|---|---|---|---|
| Hybrid LR, Milestone 3 | 0.736 | 7% | 0% | 11% | 0% |
| Hybrid LR + new data | 0.731 | 33% | 36% | 31% | 4% |
| MARBERTv2, Milestone 3 | 0.764 | 7% | 0% | 11% | 0% |
| **MARBERTv2, retrained** | **0.757** | **42%** | **54%** | **36%** | **0%** |

**Stress test, run once** (MARBERTv2, 100 cases):

| | Milestone 3 model | Retrained |
|---|---|---|
| Correct, raw input | 58 | 74 |
| Correct, with the demo layer | 64 | **80** |
| Toxic caught, with the demo layer | 26 of 58 | **42 of 58** |

Threats went from 2 to 7 of 8, Egyptian indirect insults from 4 to 8 of 10. No new false alarm; one case got worse ("خرااا عليك" is now missed).

![Held-out Toxic caught, before and after](j12_caught.png)

**Against the goals:** Safe called Toxic ≤ 10% ✅ · F1 drop ≤ 0.01 ✅ · about 80% caught ❌ (42%). Still missed: idiomatic threats ("نام وعينك مفتوحة") and dialects with few pairs (Iraqi, Moroccan). The demo now uses the retrained MARBERTv2; LR and SVM remain the Milestone 3 models.

---

## Challenges and how we solved them

| Challenge | Why it mattered | Solution |
|---|---|---|
| An earlier version trained MARBERTv2 on 84 suite cases | Test leakage: a perfect score that means nothing | Removed; strict rule that test data is never used for training, thresholds or rules |
| Short English phrases came back from translation as repeated nonsense | Wrong text reached the models | Tested decoding settings; capitalize the fragment, add a full stop, decode greedily, clean the output |
| The suite found a crash on presentation-form letters (ﻏﺒﻲ) | The demo failed on real input | Unicode NFKC normalization before counting letters |
| Strict threat patterns matched only 90 HAYAA rows, and few were real threats | Relabelling could not carry the retraining | Raised the hand-written pairs from 300 to 500, making them the main lever |
