# Dataset label audit

## Verification update (2026-12-22)

### Historical first-upload revision follow-up

The verified first data upload is commit `41167e47cb81c7a964ffa3fdafbe7f404478963c` (the Hugging Face page identifies it as “Upload 3 files,” 2026-07-25). Its `val.parquet` and `test.parquet` were downloaded, copied into `retraining/data/hayaa_source_41167e47cb81c7a964ffa3fdafbe7f404478963c/`, and hashed as `ED9944B3BD505D7ACBC77592E347E3786EEE39A4BC17C23D971723BC1850BF78` and `8EE601E13A5E499D00F019F2EDF6EF02A500D14B665E02D68771787A8DB1C8E9` respectively. They differ from the later pinned snapshot's files, confirming that the repository history contains a distinct earlier data snapshot. The 61.1 MB historical `train.parquet` download failed twice with Chrome “Check Internet connection”; its bytes are not available for local clean-count or row-hash verification. Therefore the historical 781,473-row clean set and all stored hashes remain unresolved.

Raw Hugging Face split files were downloaded from `youssefreda9/HAYAA` at repository revision `0750d0d24c0b6a3fe9542a41e0ade38b3fb4d370` and preserved under `retraining/data/hayaa_source_0750d0d24c0b6a3fe9542a41e0ade38b3fb4d370/`. SHA-256: train `06d6977082f73b0932465ceb735079efac04b44d3541e1a6832d9b8a95bfbede`; val `a4085078b53af28ac531af827342c9d12a066e2704eeaf4da3dc582c5b010c64`; test `795e987d064c3a02080e8d1c82a54b43e0884ffdf96cfd916699a66d9b36dfda`. This identifies the downloaded files, but does not establish that this is the unpinned revision used for historical results.

The Milestone 2 notebook was checked: it calls `load_dataset("youssefreda9/HAYAA")` without a revision, takes `text`, `label`, and `source`, removes null/blank text, and applies the documented duplicate-key cleaning in train/validation/test order. The export scripts define the 90 row hashes as MD5 of the cleaned train split's `key`. DuckDB 2.0.1 was installed locally from the official PyPI wheel to read the Parquet files. This enabled counts and hash recovery without installing or changing the model environment.

The current files contain 798,071/99,759/99,759 rows in train/validation/test. Raw labels are 0=Safe and 1=Toxic; train has 628,057 Safe and 170,014 Toxic, validation 78,507/21,252, test 78,508/21,251. Reproducing the notebook's cleaning against this revision yields 787,691 cleaned train rows and 117 conflicting near-duplicate key groups (251 train rows). Historical M2 artifacts instead record 781,473 cleaned train rows and 348 conflicting-label rows. Therefore, despite identical raw split counts, this current revision is **not** the snapshot used for the saved clean data and results.

The 91 stored relabel/exclusion hashes were searched against the reconstructed cleaned train rows and then the raw train split. 65 hashes matched a unique cleaned row somewhere in the current snapshot; 26 hashes did not match even a raw train row. The recovered rows are exported in `hayaa_relabel_recovered_text_unapproved_0750d0d24c0b6a3fe9542a41e0ade38b3fb4d370.csv`. A separate semantic review export records 46 decisions supported by their available text, 17 requiring context/policy review, one context-poor row drop, and one cross-split exclusion; every `approved` value remains false. The 26 unavailable hashes comprise 19 proposed Toxic relabels and 7 proposed Safe decisions. No correction has been applied to HAYAA or used for retraining.

The current train split has 49 base source names after splitting composite source tags (563 distinct composite tag strings). An audit using the notebook's near-duplicate key found 117 conflicting groups; 51 span more than one base source. All 251 rows are preserved in `hayaa_current_snapshot_conflicts_unreviewed_0750d0d24c0b6a3fe9542a41e0ade38b3fb4d370.csv` for manual adjudication. These are conflict candidates, not automatic relabels.

Audit date: 2026-12-22. No retraining was started.

## Pair data: 494 manually reviewed pairs

`retraining/data/pairs_all.csv` contains 988 text rows, IDs 0–493, with one label 1 and one label 0 per pair. Each of the 494 pairs was reviewed for obvious semantic reversal. Two clear reversals were confirmed and corrected in both `retraining/data/pairs_b9_egy_online.py` and `pairs_all.csv`:

| Pair | Toxic (label 1) | Safe (label 0) |
|---:|---|---|
| 460 | الموظف ده حيوان ومش متربي | الدليفري اتأخر والموظف رد بطريقة وحشة |
| 461 | اللي بيبيعوا المنتج ده نصابين ولاد ستين كلب | المنتج وصل مكسور ومحدش رد عليا |

The previous source order assigned complaints as Toxic and personal insults as Safe. The four row-level changes are preserved in `retraining/data/pairs_label_corrections_reviewed.csv`. `pairs_semantic_audit.csv` records the manual review for all pairs. No prediction or keyword rule was used to assign these corrections.

Three other examples are explicitly flagged for policy review, not silently relabeled: pair 180 (a possibly non-abusive personal boundary), pair 356 (profanity about a team performance, not a person), and pair 394 (waiting outside a stadium can be neutral or threatening without context). Their labels remain as authored until the project defines those boundary cases.

## Pair split integrity

The original split grouping compared Toxic text only with Toxic text and Safe only with Safe. A 3-character Jaccard audit across **all four** label orientations found pair 96 (train, `الطلقة الجاية مش هتبقى في الهوا`) at 0.386 similarity to pair 480 (test, `المرة الجاية مش هيبقى في الزحمة دي`). They share a phrase template across opposite labels. That meant the J11 training data had a close train/test phrase overlap.

The builder now groups both same-label and cross-label near twins before finalizing split membership, and assigns any connected component to its most held-out split (`test` over `validation` over `train`). Pair 96 is now in group 480 and test. The affected component consists of pair IDs 27, 36, 96, 182, 465, and 480; all are in test. The corrected counts are 346 train pairs, 74 validation pairs, and 74 test pairs (692/148/148 text rows). No cross-split pair overlap at the 0.35 three-gram Jaccard threshold remained in the corrected file.

Four exact normalized Toxic text duplicates remain **within** a split and with the same label: pair IDs 42/493, 229/272, and 243/286 in train; 288/324 in validation. They do not cross splits or conflict in label, but repeat some Toxic texts and can increase their training weight. They are listed here instead of silently deleted because each belongs to a separately authored contrast pair. A future data revision should decide whether to rewrite or deduplicate these pairs before training.

The corrected train set has 346 pairs, so the old J11 input of 347 pairs/694 texts is no longer current. Saved J11 pair-test CSVs/results predate both the label fixes and pair 96 split change. Treat their held-out pair scores as historical and re-evaluate on a freshly trained model with the corrected split.

## HAYAA data and source-level label noise

The raw HAYAA Parquet is now present and was parsed with DuckDB. Historical M2 artifacts report cleaned splits of 781,473/99,317/99,759. `data_cleaning.csv` reports 6,479 cross-split near duplicates removed, 348 conflicting-label rows removed from train, and 9,771 repeated training rows removed. A fresh pass on current revision `0750d0d...` yields different cleaned counts, so the historical row decisions cannot be attributed to the current revision.

The saved 30-row manual model-error review classifies 13 cases as probable annotation errors (6 Safe-to-Toxic false alarms and 7 missed Toxic examples), 4 as ambiguous, 4 as sarcasm, 2 as dialect, 2 as missing context, 2 as domain terms, 2 as negation, and 1 as unseen vocabulary. Examples include an insult labelled Safe and neutral/safety-oriented comments labelled Toxic. This is evidence of noise in a small, selected error sample; it is not an unbiased estimate of all HAYAA label quality and does not justify bulk relabeling.

The source column has substantial prevalence differences: saved M3 `A5_sources.csv` reports 2.4% Toxic for Arabic_Superset, 61.5% for AraTox, 61.9% for SaudiCodeMixing, and 74.2% for AwaneArabizi|Mubarak_AlJazeera in the test split. These differences show source/domain imbalance. They do not by themselves prove that a particular text has conflicting labels. The notebooks describe removing duplicate keys with conflicting labels in train, but the source rows were not available to recalculate conflicts across the underlying sources.

The project README says HAYAA combines 49 source datasets. The current upstream [HAYAA dataset card](https://huggingface.co/datasets/youssefreda9/HAYAA) describes 51 sources; its official split counts match the counts recorded in the project. The project notebooks call `load_dataset("youssefreda9/HAYAA")` without a pinned revision. The count difference may reflect source counting/merging or dataset-card drift; this bundle does not identify the exact commit used. A current main-branch row must not be assumed to be the exact training snapshot solely because split counts match.

## Existing 90 HAYAA training-row decisions

`hayaa_relabel_rows.csv` contains 90 row-index/key-hash records: 60 `relabel Toxic`, 29 `keep Safe`, and 1 `drop from training`. It contains no text. `hayaa_exclude_rows.csv` contains one additional exclusion with a row index/hash and rationale. The exact historical revision remains unidentified. Hashes recover 65 text rows from the current snapshot, reviewed in a separate file, while 26 hashes remain unavailable. `hayaa_relabel_review.csv` preserves all 90 decisions as an unapproved worklist; no HAYAA label was changed.

Do not treat the relabel set as independently validated until the exact cleaned source snapshot and the row texts are reviewed. No relabeling was done solely from keywords or model outputs.

## Retraining decision

- **J11 MARBERTv2 weights:** retraining is required before presenting the current J11 checkpoint as trained on the corrected pair data. IDs 460/461 were in its train split and the J11 script repeated pair training rows five times. The external J11 weights are not in this bundle, so they could not be opened or repaired here.
- **J11a pair-augmented LR experiment:** its saved results predate these corrections; no J11a deployed weights are present. Re-run if those results are to be reported for the corrected data.
- **M2/M3 HAYAA-only models and M3 `kindify_hybrid.joblib`:** the two pair corrections were not part of their training. Their weights do not need retraining because of these pair fixes. They still require runtime artifact validation.
- **Any next training run:** wait until the HAYAA source revision and 90 row decisions are verified. The current bundle does not allow that final label audit.

