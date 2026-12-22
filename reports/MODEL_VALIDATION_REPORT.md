## Local CPU comparison

[Eight-model evaluation and annotation protocol](../local_study/RESULTS.md). The four production options remain in place. Experimental models increased false positives and did not qualify for release. No GPU training is needed to run this application.

# Model validation and evaluation report

## Current synthetic challenge and validation-only threshold update (2026-12-22)

See [the full challenge report](../retraining/challenge/CHALLENGE_REPORT.md). The new independent 200-example suite produced 180 binary-clear rows and 20 context rows. At deployed thresholds, held-out macro F1 was LR 0.555, SVM 0.613, and MARBERTv2 S4 0.636. Toxic recall was 0.289, 0.402, and 0.423, with 69, 58, and 56 false negatives. These synthetic results are reported separately from HAYAA.

Thresholds were selected on one half of a balanced 400-row sample from the pinned current validation revision and compared on its untouched half. LR's candidate was rejected because its check-half macro F1 fell from 0.855 to 0.833. Validation candidates were applied to SVM and S4, whose check-half macro F1 rose from 0.845 to 0.854 and 0.890 to 0.895. Held-out challenge macro F1 then rose SVM 0.556 to 0.613 and S4 0.619 to 0.636. Overrides are stored separately in `retraining/challenge/validation_thresholds.json`; original model weights and the LR/SVM joblib thresholds remain intact. This is a small provisional study because the accessible current HAYAA revision differs from historical `clean_v1`.

The false-negative pattern is systematic: direct insults are detected more often than indirect insults, threats, and bullying. The sample `أنت غبي ومش فاهم حاجة.` retains all seven words through preprocessing and MARBERT tokenization. Hybrid word/character contributions are positive, but the frozen embedding contribution dominates negatively; LR probability 0.1379 is below 0.56898 and SVM margin -0.3940 is below 0.08708. S4 probability 0.7372 was just below the original 0.7641 threshold and is Toxic with the validation-only 0.31003 threshold. Retraining is needed for research-quality coverage, but it remains blocked on completing the label and revision audit. No challenge examples were used in training or threshold selection.

## Live inference fix (2026-12-22)

The hybrid joblib artifact identifies its encoder as `UBC-NLP/MARBERTv2`. The failure was caused by loading the model ID without a pinned revision or safe-format requirement, allowing Transformers to select the repository's legacy `pytorch_model.bin`. The loader now pins encoder weights to the Hugging Face Safetensors conversion commit `6f218da63c9249f14dedc87cde07fdb374bf7094` and passes `use_safetensors=True`. Tokenizer files are pinned to parent commit `fe88db9db8ccdb0c4e1627495f405c44a5f89066`; the conversion commit added only `.gitattributes` and `model.safetensors`, leaving those tokenizer files inherited unchanged. The conversion commit identifies the new file as equivalent to the pickle checkpoint.

The local cache contains `config.json` and `model.safetensors` for the exact conversion revision (weight SHA-256 `0944DC69867E95CFA29E24C7736E542D10842EC5B38EC651E756DB9C68125851`, 654,168,328 bytes) and tokenizer files at the pinned parent. Runtime loading succeeded with `.venv` CPython 3.12, torch 2.16.0, Transformers 5.27.1, scikit-learn 1.9.1, and Gradio 6.34.0. `AutoModel` reports the masked-language-model `cls.*` weights as unexpected because the hybrid needs the base `BertModel` encoder only; its encoder weights load and produce finite hidden states. No unsafe pickle mode or package downgrade was used.

The hybrid LR/SVM bundle and fine-tuned S4 checkpoint also loaded in `Kindify`. Actual two-text inference and the app callback ran under `HF_HUB_OFFLINE=1`; each result contained LR probability, SVM margin, and S4 probability. A temporary SQLite database confirmed the two callback runs were saved newest-first with all three model outputs. One illustrative insult (`أنت غبي ومش فاهم حاجة.`) was called Safe by LR and SVM; S4 returned 0.7372 below its 0.7641 threshold. This is a real sample-level likely false negative and is separate from the resolved load failure. It is not a benchmark metric.

If the pinned snapshot is missing on another machine, run this PowerShell command in an environment with Hugging Face access; it downloads only the encoder, config, and tokenizer files into the standard HF cache:

```powershell
.\.venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download; print(snapshot_download(repo_id='UBC-NLP/MARBERTv2', revision='6f218da63c9249f14dedc87cde07fdb374bf7094', allow_patterns=['config.json','model.safetensors','tokenizer_config.json','special_tokens_map.json','vocab.txt']))"
```

## Latest artifact update (2026-12-22)

The older Milestone 3 S4 MARBERT checkpoint was recovered from the user's `Kindify.zip` and copied, without overwriting files, to `milestone3/kindify_m3/models/marbert_S4/`. Its Safetensors header is structurally readable (201 tensor specs); its config maps `0 = Safe`, `1 = Toxic`, and the checkpoint-specific threshold file contains `0.7641004323959351`. Checkpoint SHA-256: `c62f6bf47b4fcf9f3b3d388231a231639ecf1588be51792693bc830359cfe36d`.

Runtime follow-up supersedes the initial header-only check: the recovered S4 checkpoint loaded through Transformers and produced predictions. No local J11 weights were found, so the app selects S4. The 90 HAYAA row decisions remain unverified, so no new training run is academically cleared. S4 is the older HAYAA-only model and does not contain the later pair corrections.

## Validation status

The model runtime and sample predictions were reproduced as documented above. The official HAYAA result tables below were not fully re-evaluated on the recovered artifacts and remain saved historical results. Current-revision raw HAYAA split files were read using DuckDB and reconciled against notebook cleaning; the historical first-upload validation and test splits were downloaded, but the historical training split failed to download.

The joblib bundle is present (3,030,407 bytes), loaded successfully with scikit-learn 1.9.1, and its LR and SVM estimators returned predictions. No `marbert_j11/` directory was found.

## Saved HAYAA test metrics

`milestone3/kindify_m3/tables/F4_final_comparison.csv` and `F3_confusion_matrices.csv` report final M3 hybrid LR/SVM and M2 fine-tuned MARBERTv2 test performance. The test has 99,759 rows: 21,251 Toxic and 78,508 Safe, implied by the saved confusion counts.

| Model | Toxic precision | Toxic recall | Toxic F1 | Safe F1 | Macro F1 | Weighted F1* | PR-AUC | Accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LR hybrid (M3) | 0.7166 | 0.7572 | 0.7363 | 0.9260 | 0.8312 | 0.8856 | 0.8160 | 0.8845 |
| Linear SVM hybrid (M3) | 0.7105 | 0.7600 | 0.7344 | 0.9249 | 0.8297 | 0.8843 | 0.8107 | 0.8829 |
| MARBERTv2 S4 (M2, before J11) | 0.7481 | 0.7809 | 0.7641 | 0.9344 | 0.8492 | 0.8981 | 0.8421 | 0.8973 |

*Weighted F1 and per-class Safe metrics were calculated from the exact saved confusion counts; all other values are in F4. Confusion counts are LR TN/FP/FN/TP = 72,144/6,364/5,160/16,091; SVM = 71,928/6,580/5,101/16,150; M2 MARBERTv2 = 72,919/5,589/4,656/16,595. The saved Toxic F1 95% intervals are respectively 0.732–0.741, 0.730–0.739, and 0.760–0.769.

These metrics support the historical report only. They have not been reproduced against a fresh HAYAA download or the current model files.

## J11 retraining result

`retraining/j11_out/j11_results.csv` reports the continued-trained J11 checkpoint at validation threshold 0.8453049659729004:

- HAYAA test Toxic F1: 0.7574319484
- Toxic precision: 0.7223431963
- Toxic recall: 0.7961037128
- PR-AUC: 0.8312762028
- HAYAA validation B Toxic F1: 0.7609734415
- Held-out pair Toxic caught: 42.47%; threats: 53.57%; indirect insults: 35.56%; Safe called Toxic: 0%

The CSV does not include J11 accuracy, macro/weighted F1, or a confusion matrix, so those are not claimed here. The J11 weights themselves are absent from this bundle. The saved held-out pair metrics predate the corrected labels and the pair-96 split move; do not report them as results for the corrected split.

There is a threshold provenance discrepancy worth preserving: the J11 CSV's “S4 (before)” comparison uses threshold 0.7247241139, while M2 metadata records threshold 0.7778909802 for `MARBERTv2|S4|42`. A checkpoint-specific threshold JSON should take precedence. The application fallback for the older S4 path is the M2 metadata threshold; the two historical evaluation contexts should not be conflated.

The recovered S4 folder itself contains `kindify_threshold.json` with threshold `0.7641004323959351` and an accompanying test summary (Toxic F1 `0.763885...`). This value differs from the M2 seed table threshold `0.7778909802`. The runtime correctly prefers the checkpoint-local file over its fallback, but the relationship between this recovered checkpoint and the historical M2 result table has not been established. Do not use either historical result table as a fresh validation of this exact file until the checkpoint provenance and predictions are reproduced.

## Leakage, selection, and reproducibility

The M3 notebook source states that validation half A selects settings/thresholds, half B compares configurations, and test is reserved for final evaluation. Its duplicate key and `BLOCKED` key set cover all train/validation/test rows when synthetic variants are generated. The report also acknowledges an earlier training run that used stress-suite examples and says it was removed. These are source-level safeguards, not a new verification of data rows.

Current-revision raw HAYAA files were read using DuckDB for counts, cleaning, hashes and conflict analysis. The separate historical first-upload train file remains unavailable. No threshold, model, or preprocessing choice was tuned on the 140-case suite during this audit. Fresh J11 training and pair-test evaluation are required before making new pair performance claims.

The training script now refuses to start unless `KINDIFY_HAYAA_AUDIT_APPROVED=1` is explicitly set after the missing text-level review. The corrected Colab notebook also has a closed approval cell and pair-file preflight, and writes to a new output folder. This gate is intentional: the 90 source-row decisions remain unverified here, so neither full nor smoke retraining has been performed.

## Model limitations

- The J11 model's documented held-out toxic catch rate is 42%, with small held-out pair counts and a stated failure to meet the approximately 80% goal.
- HAYAA source labels contain disagreement, and the project reports unseen-source/dialect recall loss.
- Franco-Arabic transliteration is heuristic and ambiguous. English OPUS-MT can change dialectal tone or context. Showing the converted text helps, but does not verify semantic preservation.
- Softmax/LR outputs are uncalibrated scores. SVM scores are margins. The UI now labels these semantics directly and does not display them as calibrated confidence percentages.
- The evaluated test distribution is much more Safe-heavy than a toxicity deployment may be; test metrics do not guarantee live-input performance.

## Required before making a fresh validity claim

Reproduce full evaluation predictions, confusion matrices, macro/weighted metrics, and official test reports against the exact historical dataset without selecting anything on test data. Recover the historical train split if possible; otherwise disclose its unavailability. Translation and full interactive UI validation also remain outside the completed inference-loader checks.
