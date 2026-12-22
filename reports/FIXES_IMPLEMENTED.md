# Fixes implemented

## Validation threshold review and challenge findings (2026-12-22)

- Added an isolated 200-example manually authored held-out challenge and 40-example development set under `retraining/challenge/`. The challenge is never imported by training code.
- Added threshold overrides based solely on the current pinned HAYAA validation data. LR retained its original threshold because the candidate worsened macro F1 on the untouched validation-check half. SVM and S4 received separate overrides after improving check-half macro F1. Original trained weights and hybrid bundle thresholds remain unchanged.
- Fixed local translation model discovery: when cached files exist, tokenizer and model load from local snapshots without Hub metadata requests. Verified local English translation and the actual app callback through offline inference.
- On the clear held-out challenge, SVM and S4 macro F1 increased from 0.556 to 0.613 and 0.619 to 0.636 after those validation-selected cutoffs. Toxic recall remains only 0.402 and 0.423, and LR recall remains 0.289; this is a model/data coverage limitation and supports retraining after HAYAA review.
- Added explicit documentation of challenge metrics, false negatives, and threshold-selection provenance in `retraining/challenge/CHALLENGE_REPORT.md`.

## Safe MARBERTv2 base-encoder loading

- Verified `kindify_hybrid.joblib` names `UBC-NLP/MARBERTv2`.
- Pinned the base encoder to revision `6f218da63c9249f14dedc87cde07fdb374bf7094` and set `use_safetensors=True`, preventing selection of the legacy pickle file.
- Pinned the unchanged tokenizer assets to the conversion's parent revision and added local-snapshot detection so the model runs from the standard Hugging Face cache without Hub requests after first download.
- Confirmed actual inference through LR, SVM, and S4, plus the app callback and temporary history persistence while `HF_HUB_OFFLINE=1`.
- Added a regression test asserting the model ID, revisions, and Safetensors-only loader call.

## Runtime acceptance and presentation follow-up (2026-12-22)

- Removed fixed historical F1 values from the prediction cards and removed the About-page claim that J11 improves threat detection. The UI now describes the loaded checkpoint and reports its current score/threshold semantics without implying the saved research result is a live evaluation.
- Made emoji preprocessing checkpoint-specific: the recovered S4 baseline receives the normalized emoji-stripped text it was trained on; only a present J11 checkpoint receives the emoji-preserving text used for its targeted retraining.
- Added `safetensors` explicitly to the runtime dependencies because the Colab validation notebook reads and verifies the checkpoint container directly.
- Added `colab/runtime_validation_colab.ipynb` for clean-environment checkpoint loading, hybrid model loading, smoke predictions, routing, unit tests, and Gradio launch. It has been syntax-checked but not executed.
- Assembled an earlier candidate (now archived outside the project) with the recovered S4 and hybrid artifacts, core app, tests, Windows launcher, and status documentation. It is explicitly marked unverified and not submission-ready until runtime checks pass.

## Execution-stage fixes and recoveries (2026-12-22)

- Created a project-local CPython 3.12 virtual environment. Dependency installation was attempted but the host could not reach PyPI; `.venv/` is now ignored by Git.
- Fixed `HistoryStore` to close SQLite connections after each transaction. A Windows-oriented smoke check confirmed newest-first retrieval and immediate database-file deletion.
- Recovered the original Milestone 3 S4 checkpoint from the supplied Kindify ZIP into the path used by inference. No existing files were overwritten. Its class map, threshold metadata, tensor header, and SHA-256 are recorded in `MODEL_VALIDATION_REPORT.md`.
- Downloaded current HAYAA train/val/test Parquet files at a pinned Hub revision into a separate source snapshot directory; no original data was replaced. Dataset analysis used a separately installed DuckDB reader; original labels were not changed.
- Installed DuckDB only inside `.venv` to read the snapshot without adding an app dependency. Recovered 65 row hashes by content and exported those rows plus the 251 current-snapshot conflict rows separately. All recovered decisions remain unapproved; the 26 missing hashes and 17 context-sensitive examples keep retraining gated.


## Inference and artifacts

- Added `KINDIFY_MODEL_ROOT` as the single override for packaged artifact paths.
- Added explicit missing/incompatible hybrid-artifact errors and validation that label 1 is present in the LR model class order.
- Kept LR probability outputs separate from SVM decision margins; the UI does not call either score calibrated confidence.
- Corrected default thresholds for J11 (0.8453049659729004) and M2 S4 (0.7778909802436829), with checkpoint JSON taking priority.
- Added CUDA/CPU device selection, batched tensor transfer, and CPU return for transformer outputs.

## Input and translation

- Added explicit translation failure handling and rejection of translations that contain no Arabic output.
- Translator tokenizer/model are cached only after both load successfully.
- Added URL/mention removal during unsupported-input checks and preserved input emoji for the fine-tuned MARBERTv2 text path after conversion.
- Split mixed Latin input into Franco-Arabic and English runs so Arabizi tokens are transliterated while adjacent English is translated; translation remains an explicit local OPUS-MT dependency.
- Added table-driven unit checks for dialectal/standard Arabic routing, Franco-Arabic, English/Arabic and English/Franco mixing, translation errors, invisible characters, long/short inputs, URLs, mentions, emoji-only, and punctuation/numbers. These tests were not executed because Python is unavailable in this environment.
- Corrected the two reversed manual pairs (460/461) in source and generated data; exported row-level corrections and reviewed all 494 pairs.
- Fixed pair split grouping to compare near-duplicates across all Toxic/Safe orientations. Pair 96 now shares the held-out test group with pair 480; updated split has 346/74/74 pairs.
- Added separate HAYAA review worklist for all 90 row-index decisions. The original HAYAA text was absent, so no HAYAA labels were changed.
- Added retraining preflight checks for the audited pair labels/split and a closed HAYAA review approval gate in the training script. Added `retraining/J11_corrected_Colab.ipynb` with a fresh output location so the stale release/checkpoint is preserved.

## Application and persistence

- Added `kindify_history.py`, backed by one project-relative SQLite path: `data/kindify_history.sqlite3`.
- Added a newest-first Run History tab with the original text, converted Arabic, overall result, model results, scores, and thresholds.
- Added an explicit notice when prediction succeeds but history persistence fails.
- Corrected missing-checkpoint agreement wording to identify only the available models.
- Added a score explanation that distinguishes decision margin and uncalibrated probability output.

## Packaging and documentation

- Replaced stale/unavailable version claims with a Python 3.12 setup and the scikit-learn version embedded in the joblib artifact.
- Updated README install, model-file, translation, history, and test instructions.
- Added the requested audit, fix, test-status, and model-validation reports.

## Preservation

Before edits, copied the complete extracted bundle (including `.dist`) to `C:/Users/PC/OneDrive/Desktop/kindify-main_backup_2026-12-22/`. The original `kindify-main.zip` was not modified. The source bundle contained no Kindify SQLite database, so there were no existing history records available to migrate. No model weights, datasets, notebooks, or historical results were overwritten.
