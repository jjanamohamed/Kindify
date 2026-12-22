# Current-revision experiment preparation and root-cause notes

## Data source and reproducibility

The historical `clean_v1.parquet` training snapshot remains unavailable. The local experiment is separate and pins `youssefreda9/HAYAA` revision `0750d0d24c0b6a3fe9542a41e0ade38b3fb4d370`. `prepare_current_revision.py` reproduces the M2/M3 near-duplicate key and split-priority cleanup, writes a new experiment directory, and never modifies source Parquet or reviewed CSVs.

| Item | Result |
|---|---:|
| Cleaned current rows before review/exposure exclusion | 980,549 |
| Exact M2/M3 conflicting keys/rows removed | 160 / 348 |
| Previously exported conflict review queue | 117 groups / 251 rows |
| Historical action/exclusion hashes | 91 |
| Hashes matching current revision, all unapproved | 65; all 65 matched training rows excluded |
| Historical hashes absent from current revision | 26 |
| Challenge/development-near HAYAA rows excluded, all splits | 192 (163 from train) |
| Boundary pairs excluded from auxiliary training | IDs 180, 356, 394 |
| Reviewed pair training rows after leakage filtering | 648 (324 complete pairs) |
| Final experiment train/validation/test rows | 781,893 / 99,303 / 99,744 |

The 117-group review CSV and 160-key M2/M3 cleaning count come from distinct saved audit definitions; the current M3-clean train contains zero remaining rows matching the 117-export's conflict-key strings. All 117 groups are still exported for human adjudication; conflict removal is not a label correction. The 494 pair file passes the pair-level 346/74/74 split and one-Safe/one-Toxic checks. Corrected IDs 460 and 461 have the confirmed orientations. Twenty-one training pair IDs that touch challenge-near or held-out HAYAA content are excluded as whole pairs; original `pairs_all.csv` is unchanged.

Final train labels are 614,855 Safe and 167,038 Toxic including 648 synthetic pair rows. The HAYAA-only part is 614,531 Safe / 166,714 Toxic (21.2% Toxic). Validation is 78,107 / 21,196; test is 78,495 / 21,249. HAYAA source tags are overlapping source metadata, not dialect gold labels.

## Source distribution signal

Source tags have sharply different Toxic proportions, so pooled metrics can hide source shift. Among larger training source tags, `Arabic_Superset` has about 4.8% Toxic (345,425 tagged rows), `HateDay` 3.6% (29,578), `AwaneArabizi` 66.9% (30,250), `AraTox` 62.4% (29,053), and `Mubarak_AlJazeera` 74.2% (24,756). Tags overlap because a row may be contributed by multiple sources. This is evidence of source composition/label-policy differences, not proof that any source is mislabeled. Per-dialect evaluation still requires human dialect annotation.

## Observed root causes and what remains unmeasured

- **Threshold/calibration:** the original S4 cutoff 0.7641 was too conservative for the challenge. A validation-only cutoff of 0.3100 reduced challenge false negatives from 60 to 56 and raised Toxic recall from 38.1% to 42.3%, but the gap remains large. The challenge did not select this cutoff.
- **Coverage/generalization:** on the existing inspected diagnostic challenge, S4 detects 25/34 direct insults (73.5%) but 0/18 indirect insults, 2/12 threats, and 1/12 bullying cases. Disguised profanity performs better (6/6). This points to missing linguistic/context coverage and source/domain shift in addition to threshold choice.
- **Preprocessing/tokenization:** the known insult `أنت غبي ومش فاهم حاجة.` remains intact through M3 normalization and MARBERT tokenization. Hybrid word/character evidence is positive but the frozen embedding contribution dominates negatively. This example does not show negation or token loss as the cause. The notebook measures truncation on a fixed train sample before training; no corpus-wide truncation conclusion is claimed yet.
- **Class balance:** current HAYAA is about 21% Toxic, while the diagnostic challenge is nearly balanced. The experiment compares natural sampled proportions with moderated class weighting; neither is assumed to help.
- **Label noise:** 17 historical decisions explicitly require context/policy review; 26 additional historical hashes have no text in this revision. OOF char-model disagreements are exported as review priorities only. No model or keyword prediction relabels a row.

## Human review required

`data/current_revision_experiment_<revision>/conflict_group_review_queue.csv` contains all 117 groups with blank adjudication columns. `historical_decision_review_queue.csv` contains all 91 hashes and recovered text only for the 65 current matches. `pair_boundary_review_queue.csv` contains three manually flagged pair IDs. Review requires dialect-aware human context and the supplied annotation guide. Until approval, matched HAYAA actions remain excluded and all recommendations remain nonbinding.

## Training and evaluation status

The single Colab notebook `Kindify_Final_Retraining_Colab.ipynb` runs three reproducible experiments: S4 + standard cross-entropy, S4 + moderated class weighting, and fresh pinned MARBERTv2 + standard cross-entropy. It supports Drive checkpoints/resumption, mixed precision, validation early stopping, validation-only precision-constrained threshold choice, held-out pinned-current HAYAA test metrics, and Safetensors output. The application now checks `retraining/outputs/Kindify_MARBERT_Improved` before J11/S4 and keeps S4 as the fallback when that directory is absent. Training has **not** run locally because this machine has no Colab GPU. Local smoke checks cover full data preparation, pair/leakage checks, notebook JSON/code syntax, and a small OOF SGD run; model-training performance remains unmeasured.

`independent_eval_template.csv` is blank by design. A truly new independent real-comment evaluation requires new examples and human adjudication before training starts, so the notebook can exclude their near matches. The old 200-case challenge is not reused for fitting, model selection, or threshold tuning. If the fresh set is unavailable, report the current pinned HAYAA test separately and state that the new independent per-dialect/category evaluation is blocked.

## Corrected Unicode inference trace

For أنت غبي ومش فاهم حاجة. the S4 checkpoint returned Toxic (0.737211 against 0.310026). LR returned Safe (0.137859 against 0.568977) and SVM returned Safe (margin -0.393972 against -0.217967). The earlier PowerShell pipe corrupted Arabic input. Discard the previous single-input trace. No benchmark was rerun.

The updated notebook handles unweighted loss, exports model files directly at ZIP root, and prefers runs meeting the validation precision floor. Full GPU execution remains pending.
