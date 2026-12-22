# Kindify frozen models

The Classify tab offers Compare all and four individual choices. Compare all preserves the three original votes. The derived ensemble never adds a fourth vote. Individual choices display and save just that decision. The app still computes shared model outputs. The blend requires marbert_S4 and reports/frozen/recall.json. Leave GPU retraining paused.

## Separate validation confirmation

Pinned HAYAA revision 0750d0d24c0b6a3fe9542a41e0ade38b3fb4d370. These 798 validation comments include 156 toxic and 642 safe labels. They were excluded from the new calibration and tuning. The historical training snapshot and prior 400-row threshold study membership could not be verified, so these are validation estimates only.

|Model|Accuracy|Toxic precision|Recall|F1|Macro F1|FP|FN|
|---|---:|---:|---:|---:|---:|---:|---:|
|LR|88.10%|67.04%|76.92%|71.64%|82.05%|59|36|
|SVM|83.08%|53.99%|91.03%|67.78%|78.16%|121|14|
|S4|84.84%|57.20%|89.10%|69.67%|79.78%|104|17|
|Weighted Ensemble|85.84%|59.15%|89.10%|71.10%|80.86%|96|17|

The blend reduced false alarms by eight relative to S4 at equal aggregate recall. This small difference does not establish statistical superiority or a gain on external dialects. LR had the best macro F1. SVM had the highest recall. Per-model thresholds remain unchanged.

## Protocol

Use the prepared current revision validation parquet. Run python -m research.frozen_scores, python -m research.robust_check, python -m research.frozen_compare and python -m research.recall_check in order with the project Python environment. Reproduce in a separate working copy because these research scripts write results under reports/frozen. The earlier synthetic challenge was excluded from optimization. Only validation labels were used. Unique nonempty duplicate keys and supported inputs without Latin letters were sampled with seed 93271. We removed later near matches at binary character trigram Jaccard 0.65 on the duplicate keys. This cannot detect all paraphrases.

798 rows fit regularized sigmoid calibration independently on LR and S4 clipped logits and the SVM margin. 796 different rows selected cutoffs and weights by maximizing 50% macro F1, 25% precision and 25% recall. The grid required positive weights in steps of 0.1. On a separate 799-row check the first blend (20/10/70) raised macro F1 from 77.38% to 83.66% but increased misses from 20 to 44. See comparison.csv for all individual cutoff experiments. We rejected that operating point.

A follow-up search on the same tuning fold constrained recall to meet S4 there. We searched positive-example score cutoffs. The locked weights were 10% LR, 10% SVM and 80% S4 after sigmoid calibration. Threshold 0.17450230317043172. The table above uses a further validation sample drawn after the first 4,000 shuffled records. No base weights were fitted. Scores are domain-dependent estimates.

## Input experiments

All 2,400 initial prepared texts were unchanged across normalization variants. We separately altered the first eligible word on 80 tuning examples per condition. Examples can overlap. S4 macro F1 on star-separated letters rose from 0.631 to 0.762, with FP 28 to 15 and FN 0 to 1. Keyboard substitution recovery rose from 0.762 to 0.776. Spacing plus punctuation, tatweel and stretching showed no added gain over existing cleaning. See ablation.csv. Keep existing diacritic stripping and elongation handling. The app also restores separated letters and Arabic keyboard variants. Very short initials can be ambiguous. Twelve authored code-switching development cases improved from 6 to 12 exact transcriptions after expanding negation spellings. These are development checks only. No toxicity label follows from a spelling rule.

## Human review

python -m research.blind_review produced 200 local HAYAA test comments across 39 source combinations with hidden labels. It screened near matches against prepared train, validation and the review pool at hashed trigram Jaccard 0.55. Two reviewers should independently complete reports/frozen/blind/reviewer_1.csv and reviewer_2.csv using retraining/data/ANNOTATION_GUIDELINES.md. Reconcile by id, preserve uncertainty and document disagreements. Do not tune against these rows. The sheets are excluded from the ZIP. A newly collected external set still requires fresh comments and human labels.

## Checks

Run the unit tests and python -m research.verify_frozen_app from the project root. The latter uses a temporary history database, an offline model cache, Gradio HTTP and individual prediction API calls. A fresh installation still requires downloading dependencies and caching models.
