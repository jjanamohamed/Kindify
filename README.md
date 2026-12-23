## 🎥 Project Demo

Watch the Demo Video: [cick here](https://drive.google.com/file/d/11uIBRLWF5_oYHfK45oXORmdryv3BqS4j/view?usp=drive_link)

## 📑 Project Presentation

[View Kindify Presentation on Canva](https://canva.link/qw8gx5qsjsxnxlq)

## 🎥 Project Demo

[Watch Kindify Demo](YOUR_VIDEO_LINK)

# KINDIFY | Local application

Run from the directory containing this README with Python 3.12 and the dependencies in requirements.txt. On this Windows installation, activate the existing environment with .\.venv\Scripts\Activate.ps1 in PowerShell. Then run

    python app.py

Open http://127.0.0.1:7860. The included checkpoint is S4. Keep this configuration for the contextual model. The older J11 setup instructions below describe a different experiment. The base encoder and English translation model use the Hugging Face cache and may require internet access on another computer.

## Project guide

- app.py and kindify_*.py implement the interface, inference, explanations, translation and history.
- assets/ contains the logo. data/ holds local SQLite history, created on first launch. Keep this history private.
- milestone1/ through milestone3/ contain the original research and S4 artifacts. retraining/ holds subsequent experiments and data preparation.
- local_study/ contains the contextual model and results. reports/ holds the final report, presentation, calibration and audits.
- research/ contains offline analysis tools. Run them from this directory as Python modules. Some write results or fit models. Use a separate working copy for experiments.
- colab/ contains the runtime validation notebook. Use Kindify.zip for runtime validation. The original kindify_submission_candidate.zip in the local colab/ directory is the input for the historical retraining workflow.
- The optional historical AraVec experiment requires gensim separately. The submission omits local history, private study files, the virtual environment, raw dataset snapshots, prepared Parquet files and historical ZIPs.

## Verification

    python -m unittest discover -s tests -v
    python -m research.verify_frozen_app

The second command requires cached models and tests Gradio with temporary history.

## Research and release notes

The following sections document multiple project versions. For the bundled application, use the launch instructions above.

## Contextual Ensemble testing build

The default selection now loads the saved CPU experimental mix from local_study/contextual.joblib. Compare all shows five cards and keeps the three independent model votes for its summary. An individual selection uses only that model for the banner and saved verdict. The testing default has higher false-positive risk. Earlier release notes describe the original four options.

The saved 0.25 cutoff and 40% Weighted Ensemble, 20% calibrated local SVM and 40% calibrated embedding LR were preserved. The loader verifies the artifact SHA-256 before deserializing. No fitting takes place. Restart the application after updating.

24 regression tests passed. Gradio HTTP, individual options, Compare all, translation and temporary SQLite history passed offline. Across 168 synthetic indirect and threat test items, all live decisions matched the archived experiment within 3e-7 score error. The model detected 34/50 indirect attacks and 26/34 threats, with 7 and 5 false positives respectively. Two extra user probes are excluded. See [live scores](local_study/live_contextual.csv). The previously reported full experiment metrics remain in local_study/metrics.csv under mix.

## Local CPU comparison

[Eight-model evaluation and annotation protocol](local_study/RESULTS.md). The four production options remain in place. Experimental models increased false positives and did not qualify for release. No GPU training is needed to run this application.

## Frozen ensemble update

Choose Compare all or one of LR, Linear SVM, MARBERTv2 and Weighted Ensemble. See [the validation report](reports/FROZEN_MODEL_REPORT.md) for current results and limitations. The original checkpoints are unchanged. GPU retraining is paused. The project passed 18 unit tests and an offline Gradio API smoke check with temporary history. Earlier sections describe prior milestones.

# Kindify | لُطف — Arabic Toxic Content Detection

**Kindify** classifies an Arabic social-media comment as **Safe** or **Toxic**. It handles Modern Standard Arabic and the major dialects, and its demo also accepts English and Franco-Arabic (Arabizi). The project compares classical machine learning with an Arabic transformer, explains when each one works and when it fails, and closes with a targeted retraining that fixes part of the best model's blind spot.

Course project for **Natural Language Processing (C-AI424)**, built in three milestones and a final robustness phase.

## Runtime verification (2026-12-22)

The S4 inference crash is fixed. The hybrid bundle confirms the base encoder is `UBC-NLP/MARBERTv2`; its loader now pins base weights to the Safetensors conversion revision `6f218da63c9249f14dedc87cde07fdb374bf7094`, sets `use_safetensors=True`, and uses the cached matching tokenizer. All 11 unit tests pass. Real LR, SVM, and S4 inference plus the app callback were exercised with the local cache in offline mode. A new independent challenge set has been evaluated; it shows low Toxic recall, so the old saved research metrics should remain explicitly historical. The HAYAA label/revision review is still incomplete.

The challenge suite has 200 held-out examples (180 clear binary labels, 20 context-sensitive) and 40 separate development examples. With validation-only cutoffs, macro F1 is 0.555 for LR, 0.613 for SVM, and 0.636 for S4; Toxic recall is 0.289, 0.402, and 0.423. See [`retraining/challenge/CHALLENGE_REPORT.md`](retraining/challenge/CHALLENGE_REPORT.md) for the full protocol and errors. Retraining is necessary for the stated research-quality objective, after the HAYAA label and provenance questions are settled.

| | |
|---|---|
| **Task** | Binary text classification: Safe (0) / Toxic (1) |
| **Data** | [HAYAA](https://huggingface.co/datasets/youssefreda9/HAYAA): 997,589 Arabic comments merged from 49 published datasets, 21.3% Toxic |
| **Models** | Logistic Regression (baseline), Linear SVM, fine-tuned MARBERTv2 (advanced) |
| **Best model** | Fine-tuned MARBERTv2, test Toxic F1 **0.764** (95% CI 0.760–0.769) |
| **Best model without a GPU** | Hybrid Logistic Regression (TF-IDF + frozen MARBERTv2 vectors), test Toxic F1 **0.736** |
| **Retrained MARBERTv2** (historical J11 result) | Held-out threats and indirect insults caught: **7% → 42%**, no new false alarms, test F1 0.757; the J11 checkpoint is not in this extracted bundle |
| **Deliverables** | Gradio demo (`app.py`), notebooks, result tables, final report and presentation (`reports/`) |

---

## Contents
1. [Research questions and answers](#research-questions-and-answers)
2. [Results](#results)
3. [Approach](#approach)
4. [Project journey: problems and solutions](#project-journey-problems-and-solutions)
5. [Repository structure](#repository-structure)
6. [Getting started](#getting-started)
7. [The demo](#the-demo)
8. [Limitations and future work](#limitations-and-future-work)
9. [Author and references](#author-and-references)

---

## Research questions and answers

The project started with two research questions (Milestone 1). Each later milestone raised new questions that had no answer at the start; they are listed here with what we found.

| # | Question | Raised in | Answer |
|---|---|---|---|
| **RQ1** | How accurately can a classifier detect toxic Arabic text across dialects and data sources? | M1 | **It depends strongly on the source.** With a source seen in training, F1 ranges from 0.55 (NUHA) to 0.88 (Saudi code-mixing). When a source is left out of training, F1 changes by anything from 0 (Moroccan Darija) to −0.26 (NUHA), and the loss is mostly recall. One overall test score does not predict performance on a new platform or dialect. *(M3, Experiment M3-4)* |
| **RQ2** | Does Arabic letter normalization improve classification? | M1, reworded in M3 | **No.** HAYAA contains no alef/hamza variants at all (0 rows with أ إ آ ٱ), so the original question could not be tested and was reworded to ى→ي and ة→ه. Neither helps: 7 of 8 changes are smaller than the variation between training samples. Character n-grams already share those substrings. *(M2 Exp. 5, M3 Experiment M3-5)* |
| Q3 | Which model is best for Arabic toxicity? | M2 | **Fine-tuned MARBERTv2**, about 0.07 F1 above the classical models in Milestone 2. Pre-training on Arabic and dialectal tweets matters more than any data-balancing choice. *(M2 Exp. 1)* |
| Q4 | How should the 21% Toxic imbalance be handled? | M2 | **Add real Toxic examples, not synthetic ones.** Duplicates, light edits and MARBERTv2 word replacement never beat the unbalanced baseline at the same size; class weights did not help. Adding unused real Toxic rows (set S4, 40% Toxic) improved every model: +0.013 to +0.018 test F1. *(M2 Exp. 2–4)* |
| Q5 | Which text representation works best? | M3 | **A hybrid of TF-IDF and frozen MARBERTv2 sentence vectors.** Character n-grams carry almost all the TF-IDF signal; AraVec is the weakest (averaging loses word order and negation). The hybrid adds about +0.033 F1 over tuned TF-IDF, positive in 100% of 2,000 bootstrap resamples. *(M3, Experiment M3-2)* |
| Q6 | How much does hyperparameter tuning help the classical models? | M3 | **A little:** +0.015 F1 (LR) and +0.007 (SVM). The representation matters more than tuning. *(M3, Experiment M3-1)* |
| Q7 | What does the best model still miss, and why? | After M3 | **Threats and indirect insults.** On a 140-case stress test MARBERTv2 caught only 16 of 58 toxic comments. Two causes: input it had never seen (HAYAA's text has no emojis, stretched letters or Latin letters), and labels: HAYAA marks many threats and indirect insults Safe, so the model learned that. In Milestone 2, 13 of 30 hand-checked errors were already labelling disagreements. *(Retraining phase)* |
| Q8 | Can cleaning the input fix part of it, without retraining? | After M3 | **Partly.** A demo-only input layer (cleaning, Franco-Arabic conversion, English translation) raised the stress-test catch rate from 16 to 26 of 58 with no false alarms. It cannot fix what the labels taught. *(Retraining phase)* |
| Q9 | Can a small targeted dataset fix the blind spot without hurting overall accuracy? | After M3 | **Partly.** 494 hand-written toxic/safe pairs raised held-out threats caught from 0% to 54% (all held-out Toxic 7% → 42%), with no Safe look-alike flagged and only −0.007 HAYAA F1. The goal of about 80% was not reached. *(Retraining phase)* |

---

## Results

**Test set** (99,759 comments, never used for any choice). All models trained on S4 (52,443 rows, 40% Toxic).

| Stage | Model | Representation | Toxic F1 | Precision | Recall | 95% CI |
|---|---|---|---|---|---|---|
| M2 | Logistic Regression | TF-IDF word 1–2 + char 2–5 | 0.695 | 0.671 | 0.720 | 0.690–0.700 |
| M2 | Linear SVM | TF-IDF word 1–2 + char 2–5 | 0.697 | 0.686 | 0.709 | 0.692–0.702 |
| M3 | Logistic Regression, tuned | TF-IDF word 1–3 + char_wb 1–6 | 0.703 | 0.690 | 0.717 | 0.699–0.708 |
| M3 | Linear SVM, tuned | TF-IDF word 1–3 + char_wb 1–6 | 0.703 | 0.678 | 0.730 | 0.698–0.708 |
| M3 | **Logistic Regression, tuned** | **Hybrid: TF-IDF + frozen MARBERTv2** | **0.736** | 0.717 | 0.757 | 0.732–0.741 |
| M3 | Linear SVM, tuned | Hybrid: TF-IDF + frozen MARBERTv2 | 0.734 | 0.711 | 0.760 | 0.730–0.739 |
| M2 | **MARBERTv2, fine-tuned** | — | **0.764** | 0.748 | 0.781 | 0.760–0.769 |
| After M3 | MARBERTv2, retrained on targeted data | — | 0.757 | 0.722 | 0.796 | — |

- Validation-to-test gaps are all 0.008 or less, so choices made on validation carried over to the test set.
- The retrained MARBERTv2 trades 0.007 F1 on HAYAA for catching six times more held-out threats and indirect insults (table below).

**Retraining, held-out test** (73 Toxic and 73 Safe sentences the model never saw):

> **Data-audit update (2026-12-22):** after these historical results, pair labels 460/461 were corrected and pair 96 was moved into the held-out split with cross-label near-duplicate pair 480. The saved J11 metrics and `j11_pairs_test.csv` predate the correction, so they are not validation results for the corrected pair split. See `reports/DATASET_LABEL_AUDIT.md`; retraining was not run during this audit.

| Model | Toxic caught | Threats | Indirect insults | Safe called Toxic | HAYAA test F1 |
|---|---|---|---|---|---|
| MARBERTv2, Milestone 3 | 7% | 0% | 11% | 0% | 0.764 |
| **MARBERTv2, retrained** | **42%** | **54%** | **36%** | **0%** | 0.757 |

**140-case stress test** (MARBERTv2, 100 cases with a clear answer, run once at the end): correct 58 → 64 (demo layer) → **80** (retrained); toxic caught 16 → 26 → **42** of 58; no new false alarm.

---

## Approach

```
HAYAA (997,589)
  └─ Cleaning: cross-split near-duplicates, conflicting labels, repeats removed
       └─ Splits: train 781,473 · validation 99,317 (halves A and B) · test 99,759
            └─ Training set S4: 52,443 rows, 40% Toxic, real rows only
                 ├─ Representations: word TF-IDF · char TF-IDF · AraVec · frozen MARBERTv2 · hybrid
                 └─ Models: Logistic Regression · Linear SVM · fine-tuned MARBERTv2
                      └─ Threshold per model: best Toxic F1 on validation half A
                           └─ Comparison on half B → one final test evaluation
                                └─ Stress test → demo input layer → targeted retraining
```

**Evaluation rules used throughout**
- Validation half A chooses settings and thresholds; half B compares setups; the test set is scored only for the final models.
- Toxic F1 is the main metric (the classes are imbalanced); precision, recall, macro F1, PR-AUC and accuracy are reported too.
- 95% confidence intervals and paired comparisons use a 2,000-resample bootstrap.
- Test data is never used for training, thresholds or rules. The 140-case stress test is used once, as a final check.

---

## Project journey: problems and solutions

| Problem | Why it mattered | Solution | Effect |
|---|---|---|---|
| Test comments also appeared in training (near-duplicates) | Inflated, dishonest scores | Strict normalization key; cross-split duplicates and conflicting labels removed (M2) | 16,598 training rows removed; clean, comparable splits |
| Only 21% Toxic | Models under-predict Toxic | Compared copies, synthetic variants, class weights and real rows (M2) | Real rows (S4) won for every model |
| Fine-tuning results vary between runs | A lucky seed could fake a gain | Three seeds for MARBERTv2 (M2) | Every S4 run beat every baseline run |
| No alef variants in HAYAA | RQ2 could not be tested as written | Counted every split; reworded RQ2 (M3) | RQ2 answered for ى→ي and ة→ه |
| 8 GB laptop ran out of memory; MARBERTv2 vectors would take ~9 h on CPU | Experiments could not finish | Freed memory, float32, resumable runs; vectors on a Colab GPU, checked by fingerprint (M3) | All M3 experiments completed |
| AraVec download kept failing on Colab | One required representation missing | Computed locally in a separate Python 3.12 environment (M3) | Four representations compared |
| An earlier version trained on the stress-test cases | Test leakage: perfect score, no learning | Removed; strict rule that test data is never used for training (after M3) | Honest evaluation |
| Best model missed most threats and indirect insults | The demo let harmful comments through | Demo input layer, then targeted retraining with 494 pairs and fixed goals (after M3) | Toxic caught 16 → 42 of 58 on the stress test |

Each milestone's README gives the full story.

---

## Repository structure

```
app.py                  Gradio demo (Kindify | لُطف)
kindify_predict.py      Kindify().predict(texts): LR, SVM and MARBERTv2 in one call
kindify_extras.py       Demo-only input layer: input checks, cleaning, English/Franco → Arabic, overall answer
requirements.txt        Pinned package versions
assets/                 Logo
milestone1/             Problem definition, dataset, exploration, preprocessing
milestone2/             Cleaning pipeline, three models, balancing experiments, error analysis
milestone3/             Tuning, representations, held-out sources, normalization, final test, saved models
retraining/             Stress test, demo layer results, MARBERTv2 retraining: data, scripts, results
reports/                Final report (all milestones and the retraining) and final presentation
```

---

## Getting started

**Requirements:** CPython 3.12. The compressed saved classical pickle contains scikit-learn 1.9.1 serialization metadata, so `requirements.txt` pins that version. The older Milestone 2 metadata records 1.6.1; that version belongs to the earlier experiment and does not identify the later hybrid bundle's serialization environment. A network connection is needed to install packages and download the base models.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py  # then open http://127.0.0.1:7860
```

On macOS/Linux, use `python3.12 -m venv .venv`, then `.venv/bin/python -m pip install -r requirements.txt` and `.venv/bin/python app.py`.

The clean-environment install and model inference have not been reproduced on every platform. If a dependency install fails, check the reported package and Python version rather than treating the app as validated.

```bash
python -m unittest discover -s tests -v
```

- **LR and SVM** require the included `kindify_hybrid.joblib` plus a first-run download of `UBC-NLP/MARBERTv2` (sentence vectors). English translation also downloads `Helsinki-NLP/opus-mt-en-ar` on first use. These are free model downloads; inference runs locally after the files are cached.
- **MARBERTv2 weights** (about 326 MB each) are too large for git. **The retrained model used by the demo is a release file: [download `marbert_j11.zip`](https://github.com/iceltamer/kindify/releases/download/v1.0/marbert_j11.zip)** (298 MB, [release v1.0](https://github.com/iceltamer/kindify/releases/tag/v1.0)) and unzip it into `retraining/j11_out/`:

  ```bash
  curl -L -o marbert_j11.zip https://github.com/iceltamer/kindify/releases/download/v1.0/marbert_j11.zip
  python -c "import zipfile; zipfile.ZipFile('marbert_j11.zip').extractall('retraining/j11_out')"
  ```

  The extracted audit copy now includes the older S4 checkpoint recovered from the supplied Kindify ZIP. The demo uses the first folder it finds:
  1. `retraining/j11_out/marbert_j11/`: the retrained model (the release file above, or recreate it with `retraining/J11_Colab.ipynb`; see `retraining/README.md`);
  2. `milestone3/kindify_m3/models/marbert_S4/`: the Milestone 3 model, created with `milestone3/Milestone3_Colab_MARBERT_finetune.ipynb`.

  The J11 checkpoint was not found locally during this audit, so the app selects S4 unless J11 is added. The recovered S4 folder carries its own threshold (0.7641004), which takes precedence over the fallback metadata value. The J11 threshold in historical results is 0.845305.
- **Notebooks** run from their own folder. `milestone3/Milestone3_Notebook.ipynb` downloads HAYAA and caches intermediate results in `~/kindify_cache`.

```python
from kindify_predict import Kindify
Kindify().predict(["انت انسان محترم", "انت غبي"])   # verdict, score and threshold per model
```

---

## The demo

Type a comment in Arabic (any dialect), English or Franco-Arabic. Each model shows its verdict, its score against its own threshold and a short explanation (for LR and SVM, the words that pushed the decision). The app then gives an overall answer:

| Answer | When |
|---|---|
| **Toxic / Safe** | All available models agree and, when MARBERTv2 is loaded, its score is not close to its threshold (close = within 30% of the gap from the threshold to 1 above it, or to 0 below it) |
| **Context-dependent** | Available models disagree or a loaded MARBERTv2 score is close to its threshold |
| **Unsupported** | No real words: only symbols, numbers, a link or one repeated letter |

Emoji-only input is also Unsupported because the classifier has no words to interpret.

**The demo layer (`kindify_extras.py`) is not part of the evaluated models.** It prepares the input (removes diacritics, tatweel, stretched letters and invisible characters, joins spaced-out letters, converts Franco-Arabic, translates English with OPUS-MT) and summarizes the verdicts. Every reported score comes from the models alone. Translation errors stop classification and are shown to the user. Successful runs are stored in the local SQLite database `data/kindify_history.sqlite3` and shown newest first in **Run History**. The database is created when the app starts; records are added only after a successful prediction.

Run the software checks with `python -m unittest discover -s tests -v`. These checks cover input routing and history persistence; they do not evaluate model accuracy. The 140-case stress suite is an existing research artifact, not a unit-test oracle.

---

## Limitations and future work

**Limitations**
- **Label noise:** HAYAA's 49 sources disagree on what is toxic (for example, "فاشل" is labelled Toxic in only 44% of rows). This caps what any model can reach.
- **Retraining goal not reached:** 42% of held-out threats and indirect insults are caught, against a goal of about 80%. Idiomatic threats and dialects with few examples (Iraqi, Moroccan) are still missed. The held-out set is small (73 Toxic sentences), so its percentages are approximate.
- **Unseen sources:** scores drop on platforms and dialects not seen in training, mostly through lower recall.
- **Test-set reuse:** the HAYAA test set was scored in Milestone 2 and again for the final models; no choice used it, and validation–test gaps are ≤ 0.008.
- **Translation** in the demo can change slang and tone; the app shows the converted text.

**Future work**
- A few thousand more toxic/safe pairs for idiomatic threats and under-covered dialects.
- Consistent relabelling of HAYAA's disputed sources, with a written definition agreed before labelling.
- Evaluation on a second, independent Arabic dataset.

---

## Author and references

**Author:** Icel Tamer Hassan | Jana Mohamed Abdelhafeez

**References**
- HAYAA dataset: `youssefreda9/HAYAA`, Hugging Face Hub. See the dataset card for its licence and the original sources.
- Abdul-Mageed, M., Elmadany, A., & Nagoudi, E. M. B. (2021). ARBERT & MARBERT: Deep Bidirectional Transformers for Arabic. *ACL 2021*. Model: `UBC-NLP/MARBERTv2`.
- Soliman, A. B., Eissa, K., & El-Beltagy, S. R. (2017). AraVec: A set of Arabic Word Embedding Models for use in Arabic NLP. *Procedia Computer Science*, 117.
- Mubarak, H., Al-Khalifa, H., & Al-Thubaity, A. (2022). Overview of OSACT5 Shared Task on Arabic Offensive Language and Hate Speech Detection. *OSACT 2022*.
- Tiedemann, J., & Thottingal, S. (2020). OPUS-MT: Building open translation services for the World. *EAMT 2020*. Model: `Helsinki-NLP/opus-mt-en-ar`.
- Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR*, 12.
- Wolf, T., et al. (2020). Transformers: State-of-the-Art Natural Language Processing. *EMNLP 2020: System Demonstrations*.
- Abid, A., et al. (2019). Gradio: Hassle-Free Sharing and Testing of ML Models in the Wild. arXiv:1906.02569.
# Runtime verification status (2026-12-22)

The app source and model paths are audited, and the S4 loader fix has passed local inference checks. PyPI failures from the earlier audit are resolved at the project level by the user installing dependencies; see current execution details at the top of this file and the latest reports.

The live application no longer displays historical test F1 values next to current model predictions. Historical research results remain documented separately and are not fresh evaluations. The current submission is packaged separately as Kindify.zip.

## Current pinned-revision experiment (2026-12-22)

The historical `clean_v1.parquet` snapshot was not recovered. The separate reproducible preparation uses `youssefreda9/HAYAA` at revision `0750d0d24c0b6a3fe9542a41e0ade38b3fb4d370`; see `retraining/CURRENT_REVISION_EXPERIMENT.md`. It leaves source files unchanged, removes 160 M2/M3 conflict keys (348 rows), retains all 117 prior conflict groups for human review, excludes all 65 matching unapproved historical decision rows, records 26 historical hashes missing from this revision, removes 192 HAYAA rows near inspected challenge/development inputs, and adds only 648 rows from 324 complete, leakage-checked corrected training pairs. Resulting split sizes are 781,893 / 99,303 / 99,744. No labels were automatically changed.

`retraining/Kindify_Final_Retraining_Colab.ipynb` is the single GPU retraining notebook. It compares continued S4 standard/weighted-loss runs with fresh MARBERTv2, selects checkpoints and thresholds on validation only, and reserves the pinned-revision test for final reporting. It also emits OOF suspicious examples for human review. Notebook code parses locally and the existing 11 unit tests pass; no GPU retraining or new model metrics have been claimed. The previous synthetic challenge remains diagnostic-only and is not included in fitting or threshold selection. Fresh independent evaluation needs newly collected and adjudicated examples; a blank 200-row schema is provided.

