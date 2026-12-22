# Milestone 2: Cleaning Pipeline, Three Models and the Imbalance Question

Milestone 2 built the data pipeline, trained the three models, ran five experiments and analyzed 30 errors by hand. Its central finding — that only *real* extra Toxic examples help — fixed the training set for the rest of the project.

| File | Contents |
|---|---|
| `Milestone2_Notebook.ipynb` | The full milestone (runs on Colab with a GPU for MARBERTv2) |
| `results/tables/` | Every result table (CSV) |
| `results/figures/` | Charts: data overview, experiments, PR curves, final test, confusion matrices |
| `results/metadata.json` | Settings, thresholds and versions of every run |

---

## Research question of this milestone

> **The classes are imbalanced (21% Toxic). Which way of adding Toxic training data helps most: copies, synthetic variants, or resampled real rows?**

Supporting questions: which of the three models is best (Experiment 1), how much balance helps (Experiment 4), and whether simple preprocessing changes matter (Experiment 5, part of RQ2).

---

## What we did

### 1. Cleaning (used in every later milestone)
HAYAA's official splits contain near-copies of the same comment across train, validation and test, and some texts appear with both labels. Left in, they would leak test answers into training and inflate every score.

| Step | Train | Validation | Test |
|---|---|---|---|
| Official splits | 798,071 | 99,759 | 99,759 |
| Cross-split near-duplicates removed | 791,592 | 99,317 | 99,759 |
| Conflicting labels removed (train) | 791,244 | 99,317 | 99,759 |
| Repeats removed (train) | **781,473** | **99,317** | **99,759** |

Near-duplicates are found with a strict **normalization key**: links, mentions, diacritics, tatweel, punctuation and spaces removed, letter forms unified and repeated letters collapsed. The key is used only for matching; the models see the original text.

**Fair evaluation:** validation is split into two stratified halves of 20,000 rows. Half A chooses settings and thresholds, half B compares setups, and the test set is scored once at the end. Each model's decision threshold is the one that maximizes Toxic F1 on half A.

### 2. Models
| Model | Role | Setup |
|---|---|---|
| Logistic Regression | Baseline | TF-IDF word 1–2-grams + character 2–5-grams |
| Linear SVM | Classical | Same TF-IDF |
| MARBERTv2 | Advanced | Fine-tuned transformer pre-trained on Arabic tweets; learning rate 2e-5, batch 32, 2 epochs, 10% warm-up, max length 128 |

Training uses a 40,000-row base sample drawn in proportion to each source. Fine-tuning MARBERTv2 on all 781k rows was too costly for the available GPU time.

### 3. Training sets
All sets share the same 40,000 real base rows. S1–S5 reach 40% Toxic at the same size (52,443 rows), so the **only difference is where the extra Toxic rows come from**.

| Set | Extra Toxic rows |
|---|---|
| S0 | None (21.3% Toxic) |
| S1 | Exact duplicates |
| S2 | Light edits: typos, word swaps, deletions (filtered by a toxicity check) |
| S3 | MARBERTv2 masked-word replacement (filtered) |
| **S4** | **Unused real Toxic rows from the training split** |
| S5 | Real rows up to 30%, then S3 variants up to 40% |

### 4. Experiments (validation Toxic F1)
| # | Question | Result |
|---|---|---|
| 1 | Which model is best? (S0) | MARBERTv2 0.757 · SVM 0.685 · LR 0.679 |
| 2 | Does synthetic augmentation help? | **No.** Duplicates lowered F1 for every model (LR −0.010, SVM −0.017, MARBERTv2 −0.009); no synthetic set beat S0 |
| 3 | Augmentation, resampling or class weights? | **Real rows (S4) were best for every model:** LR +0.016, SVM +0.013, MARBERTv2 +0.013. Class weights: +0.002 (LR), −0.009 (SVM) |
| 4 | How much balance? (LR) | Real rows: F1 rises with the Toxic share (21%: 0.679 → 30%: 0.688 → 40%: 0.695 → 50%: 0.701). Synthetic rows: F1 falls at every step |
| 5 | Do ى→ي or punctuation removal help? (LR) | No: every change is within 0.001 F1 |

S4 (40% Toxic) was chosen for all models: 50% was slightly better for LR but needs almost all real Toxic rows and moves further from the real class balance.

---

## Final test results

Chosen on validation before the test set was scored. Paired bootstrap with 2,000 resamples.

| Model | Training set | Test Toxic F1 | 95% CI | Change vs S0 |
|---|---|---|---|---|
| Logistic Regression | S4 | 0.695 | 0.690–0.700 | +0.018 |
| Linear SVM | S4 | 0.697 | 0.692–0.702 | +0.015 |
| **MARBERTv2** | **S4** | **0.764** | 0.760–0.769 | +0.013 |

- **Answer to the research question:** extra Toxic rows help only when they bring **new, real content**. Copies and edited variants repeat what the model has already seen.
- **Model gap:** MARBERTv2 is 0.067 F1 above the best classical model. Pre-training on Arabic and dialectal text matters more than how the imbalance is handled.
- **Stable across seeds:** MARBERTv2 S4 scores 0.765 ± 0.001 on the test set over three seeds.

## Error analysis

15 missed Toxic comments and 15 false alarms from MARBERTv2 were read and labelled by hand (`results/tables/error_review_labelled.csv`).

| Category | Count | Example |
|---|---|---|
| **Annotation error** | **13** | A phone advert labelled abusive; a sports commentator called a hypocrite (منافق) labelled Safe |
| Ambiguous language | 4 | Harsh criticism that may or may not be an insult |
| Sarcasm | 4 | "Who tied the donkey and let you loose?" (an indirect insult) |
| Dialect | 2 | Levantine teasing |
| Missing context | 2 | A political remark whose target is unclear |
| Domain terms | 2 | War vocabulary in neutral news |
| Negation | 2 | A chain of "ما يعجبني ولا … ولا" (dislike, not insult) |
| Unseen vocabulary | 1 | A rare or misspelled dialect word |

**Finding:** the largest group is not a model mistake. HAYAA's sources disagree on what is toxic (for example, "فاشل" is labelled Toxic in only 44% of rows), which caps what any model can reach. This finding returned in the retraining phase.

---

## Challenges and how we solved them

| Challenge | Why it mattered | Solution |
|---|---|---|
| First augmentation attempt (adding tatweel ـ to Toxic rows) did not help | Tatweel adds no new words and never appears in evaluation text | Replaced by the systematic S0–S5 comparison at equal size and Toxic share |
| An early version augmented both classes, leaving the Toxic share at 21% | It could not answer the imbalance question | Balanced only the Toxic class, so every set reaches exactly 40% |
| Early results used a 5,000-row test sample before duplicate removal | Not comparable and possibly leaked | Rebuilt everything on the cleaned splits and the full test set |
| Synthetic variants can lose their toxicity (a typo or deletion removes the insult) | Mislabelled training rows | A toxicity filter, chosen on validation (it improved S2 from 0.665 to 0.675); 12 variants checked by hand |
| Fine-tuning is noisy: the same setup gave F1 values 0.006 apart | A lucky seed could fake a gain | Repeated MARBERTv2 with three seeds: every S4 run beat every S0 run |
| The "50%" synthetic set reached only 45.6% Toxic | Not enough variants passed the filter | Reported as is; the conclusion does not depend on it |
| MARBERTv2 is expensive to train | Limited GPU time | 40,000-row base sample for all models, same rows for every set |
