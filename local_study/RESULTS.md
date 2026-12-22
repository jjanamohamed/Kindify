# Local CPU experiment

The four production choices, Compare all, translation and history remain available. No experimental classifier met the validation criteria in protocol.md. No GPU fine-tuning was run. The existing CPU environment has no CUDA runtime. The pre-study ZIP is preserved as colab/kindify_submission_candidate.zip.

## Validation decision

New models trained on 783 sampled HAYAA training comments and 177 complete contextual pairs. Another 246 HAYAA and 64 pair rows calibrated logistic mappings on the new decision scores. On 248 HAYAA and 72 pair validation rows the mixture used 40% existing ensemble, 20% new linear SVM and 40% frozen embedding LR with cutoff 0.25. It caught 30/36 pair attacks versus 5/36, but raised pair false positives from 0 to 6. HAYAA validation false positives increased from 13 to 18 and macro F1 fell from .878 to .860. The models stayed experimental before test reporting.

## Held-out results

All eight systems scored the same rows within each comparison. Columns are accuracy, balanced accuracy, Toxic precision, Toxic recall, Safe recall, Toxic F1, macro F1 and error counts.

|Set and system|Acc|Bal|P|R|Safe|F1|Macro|FP|FN|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|HAYAA sample 500, original ensemble|.876|.879|.671|.885|.873|.763|.840|49|13|
|HAYAA sample 500, experimental mix|.856|.851|.638|.841|.860|.725|.814|54|18|
|Existing pair test 144, original|.535|.535|.857|.083|.986|.152|.416|1|66|
|Existing pair test 144, mix|.799|.799|.841|.736|.861|.785|.798|10|19|
|New synthetic 56, original|.696|.696|.739|.607|.786|.667|.694|6|11|
|New synthetic 56, mix|.714|.714|.688|.786|.643|.733|.713|10|6|

In the existing test pairs the mix caught 21/28 threats and 32/44 indirect attacks versus 1/28 and 5/44. In the fresh synthetic contrasts it caught 5/6 threats and 2/6 indirect attacks versus 3/6 and 3/6. It flagged all five harmless disguise counterparts. Gains on familiar writing styles did not consistently transfer. Keep existing preprocessing. No new lexical overrides were introduced.

[All metrics](metrics.csv) covers individual models, domains, dialects, categories and HAYAA source combinations. Use TP, TN, FP and FN to check support. Single-class slices have undefined absent-class rates, stored as zero for arithmetic only. Avoid interpreting such macro scores. Labels indicate source tags, without platform guarantees. No dialect inference from HAYAA source tags. Egyptian contrasts are also in egyptian.tsv. The Moroccan examples represent one Maghrebi variety.

## Isolation and limits

Current HAYAA revision 0750d0d24c0b6a3fe9542a41e0ade38b3fb4d370 differs from historical training data. The 500-row sample excludes the reserved blind set. These are sample estimates only. Existing checkpoints may have unknown historical exposure. Label counts are in counts.csv. Controlled synthetic examples are authored, unadjudicated and small. No external-platform accuracy claim is supported. MuDAS targets sexism specifically. MAGHREB-HOF listed an embargo. Direct external dataset downloads were unavailable. The new 56 texts had zero duplicate-key matches and zero hashed trigram Jaccard matches at 0.55 against the pinned raw splits. This cannot certify historical independence.

Only the prepared experiment's training split supplied new training examples. Original pair groups remain intact. Whole groups with flagged or excluded training members were removed before fit. Screening uses normalized keys, trigram overlap, and centered frozen embeddings across partitions. Reference-only challenge and stress text was used to reject potential overlaps, without label fitting. Similarity filters cannot guarantee exclusion of every semantic paraphrase and may remove unrelated texts. Two boundary pairs were outside the test comparison. Review overlap.csv and selection.json. The independent test metrics must not guide future model selection.

## Label review

All 117 conflicting groups (251 distinct strings) reduce to equivalent normalized text within groups. 85 share source tags across labels and 32 have disjoint tags. See conflict_patterns.csv. The substring فاشل appeared in 995 Safe and 787 Toxic prepared HAYAA training rows. Treat a failed product or service as criticism. A personal put-down targeting someone's worth is abusive. Determine the target and scope of quotes, jokes and negation before deciding. For example, المشروع فاشل criticizes a project while أنت فاشل ومالكش قيمة attacks a person. Preserve ambiguity as Context or Uncertain. No automated corrections were applied. The substring is used solely to collect review candidates and never for predictions.

Use retraining/data/ANNOTATION_GUIDELINES.md. Independently review the shuffled conflict_1.csv and conflict_2.csv sheets under local_study/private, separately for context_1.csv and context_2.csv. Keep the key files private. Enter 0, 1, Context or Uncertain and a rationale for every row. Run the following with the project environment, changing conflict to context for the second review.

    python -m research.local_review --agree local_study/private/conflict_1.csv local_study/private/conflict_2.csv

The command computes nominal kappa overall and on mutually binary cases. It writes disagreement and ambiguous rows for adjudication and returns null for undefined agreement. No human agreement has been measured.

## Reproduction

Use the existing Windows environment or install requirements and cache the documented models. The archive omits HAYAA text and machine-specific caches. Place the pinned train.parquet, val.parquet and test.parquet under retraining/data/hayaa_source_0750d0d24c0b6a3fe9542a41e0ade38b3fb4d370. Run these scripts in order in a fresh working copy using the project interpreter.

    python retraining/prepare_current_revision.py
    python -m research.local_prepare
    python -m research.local_review
    python -m research.local_features
    python -m research.local_stress
    python -m research.local_fit

The feature cache and experimental.joblib remain private and separate from production. Use a fresh working directory when changing model versions. The existing environment passed pip check. An isolated pip install could not retrieve NumPy and the local wheel cache was empty.
