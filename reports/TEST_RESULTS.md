## Contextual Ensemble testing build

The default selection now loads the saved CPU experimental mix from local_study/contextual.joblib. Compare all shows five cards and keeps the three independent model votes for its summary. An individual selection uses only that model for the banner and saved verdict. The testing default has higher false-positive risk. Earlier release notes describe the original four options.

The saved 0.25 cutoff and 40% Weighted Ensemble, 20% calibrated local SVM and 40% calibrated embedding LR were preserved. The loader verifies the artifact SHA-256 before deserializing. No fitting takes place. Restart the application after updating.

24 regression tests passed. Gradio HTTP, individual options, Compare all, translation and temporary SQLite history passed offline. Across 168 synthetic indirect and threat test items, all live decisions matched the archived experiment within 3e-7 score error. The model detected 34/50 indirect attacks and 26/34 threats, with 7 and 5 false positives respectively. Two extra user probes are excluded. See [live scores](../local_study/live_contextual.csv). The previously reported full experiment metrics remain in local_study/metrics.csv under mix.

## Frozen ensemble update

Choose Compare all or one of LR, Linear SVM, MARBERTv2 and Weighted Ensemble. See [the validation report](FROZEN_MODEL_REPORT.md) for current results and limitations. The original checkpoints are unchanged. GPU retraining is paused. The project passed 18 unit tests and an offline Gradio API smoke check with temporary history. Earlier sections describe prior milestones.

# Test results

## Challenge and app integration verification (2026-12-22)

- The submission-candidate app was started from its own folder as a hidden local process; `http://127.0.0.1:7860` returned HTTP 200. The temporary empty candidate history DB created by page initialization was removed afterward.
- Created a separate 200-example held-out synthetic challenge suite plus 40 development examples. The runner scored 180 clear Toxic/Safe examples and excluded 20 explicitly context-sensitive examples from binary metrics; zero translation failures occurred.
- With validation-only SVM/S4 overrides, actual challenge metrics were LR accuracy 0.589, Toxic F1 0.431, macro F1 0.555, FP 5/FN 69; SVM 0.628/0.538/0.613, FP 9/FN 58; S4 0.650/0.566/0.636, FP 7/FN 56. Full metrics, confusion matrices, and error data are in `retraining/challenge/CHALLENGE_REPORT.md` and `challenge_predictions.csv`.
- Through `app.classify`, Arabic-only, Franco-Arabic, English, and mixed input each produced all three model cards. English was translated locally; Franco conversion and mixed-language routing completed; the Arabic-only route skipped translation. Punctuation-only and forced translation failure did not create history records.
- Four successful app runs were persisted in a temporary SQLite DB, retrieved newest first after reads, and contained LR, SVM, and MARBERTv2 records. This used a temporary test DB; the user's history file was not touched.
- Validation-only threshold review kept the original LR threshold because the candidate threshold reduced macro F1 on the untouched validation-check half. SVM and S4 overrides improved check-half macro F1; the original trained artifacts were preserved.
- This is not full interactive browser acceptance. The Gradio app had previously launched successfully; current verification exercised its actual callback and history integration, not a click-through browser session.

## Runtime update (2026-12-22)

- All **11 unit tests passed** with `.venv\Scripts\python.exe -m unittest discover -s tests -v`, including the new pinned-Safetensors loader regression test.
- `Kindify()` loaded the cached `UBC-NLP/MARBERTv2` Safetensors base encoder, the hybrid LR/SVM bundle, and S4. Actual predictions returned scores and threshold decisions from all three models.
- With `HF_HUB_OFFLINE=1`, the actual app `classify()` callback produced all three model cards for two Arabic inputs and saved both records into a temporary SQLite database; history returned newest-first.
- The direct toxic example `أنت غبي ومش فاهم حاجة.` received Safe from all three models (S4 score 0.7372, threshold 0.7641). Record this as a model-quality miss for that example, not a software/runtime failure; no aggregate challenge metrics were computed.
- The installed conversion cache is at `%USERPROFILE%\.cache\huggingface\hub\models--UBC-NLP--MARBERTv2\snapshots\6f218da63c9249f14dedc87cde07fdb374bf7094`; tokenizer snapshot is the pinned parent revision. The existing cache enabled local/offline inference.

## Latest execution update (2026-12-22)

- Inspected the verified Hugging Face first-upload revision (`41167e47cb81c7a964ffa3fdafbe7f404478963c`). Its validation and test Parquet files downloaded to `C:\Users\PC\Downloads`; their SHA-256 hashes differ from the later pinned revision. The historical train split failed twice with Chrome “Check Internet connection”, so historical `clean_v1` and row-hash verification remain blocked.
- Re-ran full `unittest` discovery from `.venv`; it still fails at test-module import because `requests` is missing. A secure pip install attempt against official PyPI failed with `WinError 10051` after retries. No SSL bypass was used.
- Added `colab/runtime_validation_colab.ipynb` for fresh-runtime dependency installation, S4 Transformers loading, hybrid LR/SVM loading, smoke predictions, basic routing checks, unit tests, and Gradio launch. It is prepared but has not been executed.
- Removed static historical F1 numbers from live model cards and the About text so saved-only scores are not presented as current-checkpoint performance.
- Updated inference routing so only a present J11 checkpoint receives emoji-preserving transformer input; the S4 baseline receives the training-normalized text. Source compilation is re-run after this change below.
- `compileall` passed for the modified app, inference/input/history modules, tests, and retraining scripts. The Colab notebook parses as valid nbformat-4 JSON and all Python code cells compile after removing Colab magics; the notebook itself has not been run.

- Located CPython 3.12.14 in the local Codex runtime and created project `.venv`; `compileall` passed for project Python files.
- Ran `python -m unittest discover -s tests -v` from the project root. The suite could not load because `requests` is absent. `pip install -r requirements.txt` failed because this shell cannot reach PyPI. This is an environment/dependency failure, not a model prediction failure.
- A standard-library SQLite history smoke check passed: two records persisted, newest-first retrieval and JSON results worked, and the database file could be deleted immediately after the connection-lifecycle fix in `kindify_history.py`.
- Attempted `import app`; it stopped at `ModuleNotFoundError: gradio`. The app was not launched.
- The recovered S4 safetensors header parses: 201 tensor specs, 325,709,308-byte file, SHA-256 `c62f6bf47b4fcf9f3b3d388231a231639ecf1588be51792693bc830359cfe36d`. This is a container/header integrity check, not a successful Transformers load or prediction.
- HAYAA split files were downloaded and hashed. Initial `pyarrow` access was unavailable; DuckDB was later installed for dataset-only parsing, as detailed below.
- To unblock dataset-only work, installed DuckDB 2.0.1 from its official PyPI Windows wheel into `.venv`; it parsed all three files. Verified raw split counts and binary class counts. A notebook-style clean pass produced 787,691 train rows, which differs from the saved historical 781,473.
- Searched the 91 decision/exclusion hashes across cleaned and raw train rows: 65 hashes match a cleaned current-snapshot key; the remaining 26 do not match the current raw train split. All 65 recovered rows remain unapproved in separate review CSVs. This is evidence that the current dataset revision is not the historical `clean_v1` snapshot.
- A current-revision near-duplicate conflict scan found 117 conflicting key groups (251 rows); 51 groups span multiple base source names. The rows are exported without label edits for review.

## Execution status

**The latest full automated test suite passed: 11/11 tests.** Earlier import failures occurred before dependencies were installed and are superseded by the runtime update above. The test file is `tests/test_input_and_history.py` and can be run with:

```bash
python -m unittest discover -s tests -v
```

## Static pair-data checks completed

Using the current `pairs_all.csv`, a non-Python audit counted 494 unique pairs and 988 text rows, verified one row for each binary label per pair, and scanned normalized three-gram Jaccard overlap across all text/label orientations. After the pair-96 move, no cross-split pair had similarity >= 0.35. Split counts are 346/74/74 pairs. Four exact normalized Toxic texts repeat within the same split/label; they are disclosed in `DATASET_LABEL_AUDIT.md`. These are completed CSV checks, not executed Python tests or model evaluations.

## Added software checks

The tests assert routing and software behavior only; they do not hardcode toxicity predictions:

- Egyptian, Gulf, Levantine, Maghrebi, and Modern Standard Arabic comments, including insults, negated insults, indirect/quoted language, and sarcasm-shaped text, are accepted for model routing.
- Franco-Arabic with numerals, English/Arabic code-switching, and a mixed English/Franco sentence use the corresponding conversion before classification.
- Translation failure raises an explicit error rather than returning an Arabic-looking success.
- Emoji-only, punctuation-only, numbers-only, URL-only, mention-only, one-letter, repeated-letter, whitespace-only, short, and over-limit inputs have defined statuses.
- NFKC forms, zero-width characters, elongation, hashtags, mentions, and URLs are exercised.
- A missing hybrid model file gives a specific artifact error.
- Positive probability-column selection follows the model's positive class label.
- SQLite persistence returns records newest first and retains converted text and model scores.
- Current pair data has 494 IDs, two rows per ID, one Toxic and one Safe label. A three-gram Jaccard scan across all label orientations found one cross-split near-twin (pair 96 vs 480); both are now grouped in test. The corrected pair counts are 346/74/74. No cross-split pair overlaps remain at Jaccard >= 0.35.

## Not run / blocked

- Full interactive browser/UI testing and end-to-end English translation quality checks. Direct Arabic app callback inference was run offline, and the user reports that Gradio launches.
- Fresh official HAYAA metrics and re-evaluation of saved confusion tables against the exact checkpoint/data revision.
- The independent 200-example held-out challenge suite and its aggregate metrics.
- J11 retraining and corrected pair-test evaluation. Historical J11 metrics predate the pair label fixes and split change; HAYAA review gates remain closed.
- Historical first-upload HAYAA train split download, exact historical clean_v1 recovery, and adjudication of context-sensitive decisions/conflict groups.

The model loading/runtime blocker is resolved. Remaining blockers are dataset provenance/review, missing J11, and unrun independent challenge and full UI/translation validation—not missing local inference dependencies.

## Current experiment handoff (2026-12-22)

- Rebuilt `retraining/Kindify_Final_Retraining_Colab.ipynb`; all 9 code cells parse. Full Colab execution and GPU availability are not locally verified.
- Pinned-current-revision data preparation completed and passed its split, pair orientation, leakage, and exclusion assertions. It produced 781,893 train, 99,303 validation, and 99,744 test rows without applying proposed relabels.
- Existing software tests: 11 passed. This does not claim retraining or improved prediction quality.
- Detailed dataset counts, source-shift notes, and limitations: `retraining/CURRENT_REVISION_EXPERIMENT.md`.


## Latest verification

12 tests passed in each folder. Both notebook loss branches passed a CPU gradient smoke test with simulated logits. Colab execution remains unverified. See retraining/CURRENT_REVISION_EXPERIMENT.md for the corrected Unicode trace.
