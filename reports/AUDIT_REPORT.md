# Kindify project audit

## Follow-up acceptance evidence (2026-12-22)

Runtime functionality is verified for local inference, translation routing, the actual classification callback, and temporary SQLite history persistence. The independent challenge found no failed translations and no direct software crash. It did expose substantial model false negatives (LR 69/97 Toxic misses, SVM 58/97, S4 56/97 at applied cutoffs), especially for indirect abuse, threats, and bullying. Thus the app can be demonstrated, but the prediction-quality acceptance condition is not met. Retraining is warranted after the existing HAYAA revision/label audit is completed; no new training was started and challenge inputs were never added to training or validation.

## Execution update (2026-12-22)

### Runtime follow-up

The dependency and model-load blockers described in the initial audit are resolved for local inference. All 11 tests pass. The hybrid bundle's base id is `UBC-NLP/MARBERTv2`; the loader uses the pinned Safetensors conversion and detects its cached local snapshot. Actual LR/SVM/S4 predictions and the app callback passed in offline mode, with temporary SQLite history verification. See `MODEL_VALIDATION_REPORT.md` for exact revisions, hash, versions, and a sample-level model miss. These results supersede older runtime-blocked statements below. Historical HAYAA data integrity remains a separate open issue.

Follow-up confirmed the first Hugging Face data commit (`41167e47cb81c7a964ffa3fdafbe7f404478963c`) has distinct validation/test Parquet files. Both downloaded and hashed, but its 61.1 MB training split failed twice with a browser network error; historical clean_v1 and all 91 hashes remain unresolved. PyPI also remains unreachable from this shell. A Colab validation notebook and separate unverified submission candidate were added. The live app’s saved-only F1 badges and unsupported J11 performance claim were removed. No full runtime or model prediction has yet been verified.

The initial static audit has since been extended: CPython 3.12.14 was found in the local Codex runtime, a project `.venv` was created, source compilation passed, a SQLite history smoke check passed after fixing connection closing, and the original S4 checkpoint plus current-revision raw HAYAA Parquet files were recovered. DuckDB was installed from the official PyPI wheel and used for split counts, conflict scans, and hash recovery. 65/91 HAYAA hashes match text in the current cleaned snapshot, but the cleaning count differs from saved historical results and 26 hashes are absent even in raw train. Runtime model loading and predictions are now verified as described above; the historical dataset remains incomplete.

Audit date: 2026-12-22  
Project: extracted `kindify-main` bundle  
Backup: `C:/Users/PC/OneDrive/Desktop/kindify-main_backup_2026-12-22/`

## Scope and evidence

Inspected the application and inference modules, translation/input layer, requirements, project and milestone READMEs, retraining scripts, experiment notebooks, results tables/metadata, and packaged model files. The project has 1 hybrid `kindify_hybrid.joblib` artifact (3,030,407 bytes), saved CSVs and research notebooks. During follow-up work, the older S4 MARBERT checkpoint was recovered from the supplied ZIP and raw HAYAA train/val/test Parquet files were downloaded at a pinned revision. These could not be loaded/evaluated because dependencies are unavailable.

The machine did not expose conventional `py`/`python` commands, but CPython 3.12.14 was subsequently found in the Codex runtime and used to create the project virtual environment. Dependency installation initially failed because this shell could not reach PyPI; the user later installed dependencies successfully. Current runtime results are recorded in the follow-up section above.

## Pipeline traced

1. Gradio accepts text and calls `kindify_extras.check_input`.
2. `normalize` applies Unicode NFKC, removes invisible characters, diacritics and tatweel, collapses elongation, and optionally retains emoji.
3. `to_arabic` leaves Arabic text in Arabic, converts recognized Franco-Arabic with a word table/transliteration rules, and sends English spans to local OPUS-MT after the model is downloaded.
4. `Kindify.predict` applies the saved preprocessing, word/character TF-IDF, and frozen MARBERTv2 embeddings. LR uses probability output; SVM uses its decision margin. Fine-tuned MARBERTv2 uses its own checkpoint and validation threshold when present.
5. The app renders per-model decisions and an agreement/context summary. Successful runs now go to one SQLite history file.

## Confirmed issues and changes

| Finding | Evidence | Action |
|---|---|---|
| J11 fallback threshold could silently use the older S4 threshold. | `retraining/j11_out/j11_results.csv` records J11 threshold 0.8453049659729004; M2 metadata records S4 threshold 0.7778909802436829. Previous code used the latter for either checkpoint when threshold JSON was absent. | Added checkpoint-specific defaults and kept a checkpoint `kindify_threshold.json` as first choice. |
| Class-1 probability selection assumed column 1 without checking label order. | Previous `[:, 1]` use in the hybrid LR branch. | Selects the output column by `classes_` and errors if label 1 is absent. SVM remains a raw margin. |
| Model paths included a user-home cache path and did not support one explicit root. | `FT_DIRS` mixed project paths and `Path.home()/kindify_cache`. | Centralized paths under `KINDIFY_MODEL_ROOT` or the project root. |
| Translation failure could escape the UI flow, and a partial translator load could leave a broken global cache. | Translation occurred outside the model error handler; tokenizer/model were published separately. | Added explicit `TranslationError`, all-or-nothing translator cache initialization, and a visible “no prediction made” failure message. |
| URLs and mention-only input could be treated as text; emoji retention differed after translation. | Input check counted handle/domain letters; converted input was normalized without preserving emoji for MARBERTv2. | Strip URLs/handles for input validation and preserve source emoji on the transformer-only text. |
| Raw probability-like scores were described as toxicity probabilities/confidence. | LR and transformer softmax are not shown to be calibrated. | UI labels them as uncalibrated model probability outputs and explicitly avoids a calibrated-confidence claim. SVM remains a margin. |
| Overall result text claimed all three models agreed even when MARBERTv2 was absent. | App permits LR/SVM-only operation if fine-tuned weights are missing. | Agreement text now names the available models. |
| No Run History tab or project database existed in the extracted source. | No Kindify database file was present; app documentation said runs were not saved. | Added a project-relative SQLite store, newest-first history view, and persistence error notice. No existing Kindify records were available to migrate. |
| Requirement pins disagreed with the actual hybrid pickle metadata. | The compressed joblib payload contains the string `1.9.1`; old M2 metadata records sklearn 1.6.1. | Kept/pinned sklearn 1.9.1 for the hybrid artifact and documented that M2 metadata is from an earlier experiment. |

## Data and academic integrity review

The M3 notebook source documents strict duplicate keys, cross-split duplicate blocking, training-only TF-IDF fitting, validation half A for selection/thresholds, validation half B for comparison, and final test evaluation. M2/M3 CSVs and notebooks contain matching historical result summaries. The retraining README says the 140-case suite is held out and describes a prior leakage incident that was removed.

These controls are present in source/documentation, but they were not rerun. Raw source splits have since been downloaded, but cannot be parsed in this environment. Full split duplicate counts, near-duplicate leakage, row-level conflicting labels, class balance, and whether retraining pairs overlap with the exact current HAYAA download therefore cannot be certified. Do not present those as independently reproduced in this audit.

The pair dataset was independently checked from its included CSV: all 494 pairs have exactly one label-1 and one label-0 row. A 3-gram Jaccard scan across all label orientations found one cross-split overlap (pair 96 vs 480, 0.386), caused by the builder comparing only same-label sides. The builder and current CSV now group both sides together in test. See `DATASET_LABEL_AUDIT.md` for pair duplicates, boundary cases, HAYAA error evidence, and retraining consequences.

## Model and artifact status

- The hybrid joblib bundle is present and its compressed payload inflates to a pickle stream containing scikit-learn 1.9.1 metadata. This is evidence of a readable compressed payload, not proof that `joblib.load` succeeds or that predictions reproduce.
- The J11 model directory remains absent. The older S4 checkpoint now loads and predicts through Transformers. The base MARBERTv2 Safetensors conversion is cached at a pinned revision and runs offline.
- CPU model execution and local cache selection were verified. Full translation quality testing remains separate and was not part of the loader fix.
- The app must run with LR/SVM only when the fine-tuned checkpoint is absent. It must never represent that as a loaded MARBERTv2 prediction.
- The externally documented J11 checkpoint predates the pair fixes and split correction. Retrain it on the corrected pair data before using it as the current research model. Historical J11 pair metrics are not valid for the corrected held-out split.

## Readiness assessment

Code-path and documentation fixes are in place, but this bundle is **not submission-ready yet**. Dependencies could not be installed; the S4 checkpoint has only a structural header check; the J11 checkpoint remains absent; raw HAYAA files are present but unreadable without a Parquet engine; and the hybrid model has not been deserialized or evaluated. See `TEST_RESULTS.md` and `MODEL_VALIDATION_REPORT.md` for exact remaining checks.
