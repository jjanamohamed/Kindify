# Independent synthetic challenge evaluation

## Protocol

`heldout_200.csv` contains 200 manually authored examples. Labels were written independently of predictions and training. It covers Egyptian, Gulf, Levantine, Maghrebi, and MSA; direct and indirect insults; threats; bullying; sarcasm; criticism; negation; quotations and reports; disguised spellings; Franco-Arabic; English and code-switching; short, long, emoji, mention, hashtag, and URL examples. `development_40.csv` is a separate development set and was not scored or used for model or threshold selection. No challenge examples were used for training.

The held-out set has 180 clear binary examples (97 Toxic, 83 Safe) and 20 context-sensitive examples. The context cases are excluded from binary metrics and remain visible in the prediction CSV. All 200 inputs routed successfully, including English through the locally cached OPUS-MT model. Scores below reflect the app's preprocessing/translation path and each model's actual score type.

## Frozen-threshold results

Threshold candidates were selected using only a deterministic, balanced 400-row sample of the pinned current HAYAA validation parquet, split into 200 selection and 200 untouched check rows (seed 2026). Thresholds maximize macro F1 on the selection half. The LR candidate was rejected because it reduced macro F1 on the untouched check half. The SVM and S4 candidates improved macro F1 on that half and were written to `validation_thresholds.json`; the original classifier bundle and S4 weights remain unchanged.

| Model | Threshold used | Score | Accuracy | Toxic precision | Toxic recall | Toxic F1 | Macro F1 | FP | FN |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| LR | 0.56898 (saved) | probability | 0.589 | 0.848 | 0.289 | 0.431 | 0.555 | 5 | 69 |
| SVM | -0.21797 (validation override) | decision margin | 0.628 | 0.813 | 0.402 | 0.538 | 0.613 | 9 | 58 |
| MARBERTv2 S4 | 0.31003 (validation override) | probability | 0.650 | 0.854 | 0.423 | 0.566 | 0.636 | 7 | 56 |

Confusion matrices (TN, FP, FN, TP): LR `(78, 5, 69, 28)`; SVM `(74, 9, 58, 39)`; S4 `(76, 7, 56, 41)`.

## Before/after threshold comparison on held-out challenge

| Model | Saved threshold macro F1 / recall / FP / FN | Applied threshold macro F1 / recall / FP / FN | Change |
|---|---|---|---|
| LR | 0.555 / 0.289 / 5 / 69 | 0.555 / 0.289 / 5 / 69 | Kept saved cutoff; the candidate failed the untouched validation-check comparison. |
| SVM | 0.556 / 0.278 / 3 / 70 | 0.613 / 0.402 / 9 / 58 | +0.057 macro F1, +0.124 recall, 6 more FP and 12 fewer FN. |
| MARBERTv2 S4 | 0.619 / 0.381 / 5 / 60 | 0.636 / 0.423 / 7 / 56 | +0.017 macro F1, +0.041 recall, 2 more FP and 4 fewer FN. |

## Error pattern and limitation

The three models retain high precision and miss many Toxic examples. S4's recall on direct insults was materially better than its recall on indirect insults, threats, and bullying in this authored suite; those latter categories remain weak. This points to a coverage/domain problem in the trained data and representation, not a preprocessing or threshold-only failure. The example `أنت غبي ومش فاهم حاجة.` is tokenized as seven Arabic words; saved LR/SVM linear margins are below their cutoffs, while S4's 0.7372 probability is below its old 0.7641 cutoff. With the validation-only S4 override, S4 returns Toxic; LR and SVM remain Safe. The overall UI therefore surfaces disagreement/context rather than hiding it.

These are synthetic challenge results, not official HAYAA test metrics. They are a single manually authored suite with uncertain semantic boundaries and are not a population estimate. The observed low Toxic recall is strong evidence that retraining is needed for the intended use. Do not retrain until the HAYAA label/revision review is resolved; this challenge must stay isolated from training and threshold tuning.
