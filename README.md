# Kindify: Arabic Toxic Content Detection


Kindify studies Arabic dialect toxicity detection. The research task labels comments **Safe (0)** or **Toxic (1)**. The Gradio demo compares Logistic Regression, Linear SVM, and fine-tuned MARBERTv2 side by side. The demo can show **Context-dependent** when a result is borderline.

## Dataset

- [HAYAA](https://huggingface.co/datasets/youssefreda9/HAYAA) combines several Arabic toxicity datasets. The original training split was 21.3% Toxic.
- Near-duplicate texts across train, validation, and test were removed. Conflicting labels and repeated normalized texts were removed from training.

| Split | Rows after cleaning |
| --- | ---: |
| Train | 781,473 |
| Validation | 99,317 |
| Test | 99,759 |

Models use **S4**, a 52,443-row training set with 40% Toxic examples. S4 was the best balancing setup in Milestone 2. Model selection used validation half A; validation half B confirmed the choices.

## Results

Test-set Toxic F1 and 95% confidence intervals:

| Milestone | Model | Representation | Toxic F1 | 95% CI |
| --- | --- | --- | ---: | --- |
| M2 | Logistic Regression | TF-IDF word 1–2 + character 2–5 | 0.695 | 0.690–0.700 |
| M2 | Linear SVM | TF-IDF word 1–2 + character 2–5 | 0.697 | 0.692–0.702 |
| M2 | MARBERTv2, fine-tuned | MARBERTv2 | **0.764** | 0.760–0.769 |
| M3 | Logistic Regression, tuned | TF-IDF word 1–3 + `char_wb` 1–6 | 0.703 | 0.699–0.708 |
| M3 | Linear SVM, tuned | TF-IDF word 1–3 + `char_wb` 1–6 | 0.703 | 0.698–0.708 |
| M3 | Logistic Regression, tuned | TF-IDF + frozen MARBERTv2 vectors | **0.736** | 0.732–0.741 |
| M3 | Linear SVM, tuned | TF-IDF + frozen MARBERTv2 vectors | 0.734 | 0.730–0.739 |

- The M3 hybrid models gained about **0.04 F1** over their M2 configurations. Paired bootstrap gains were 0.041 for Logistic Regression and 0.037 for SVM.
- Fine-tuned MARBERTv2 remained the strongest overall model.
- Validation-to-test gaps were at most 0.008.
- Full comparisons are in [`F4_final_comparison.csv`](kindify_m3/tables/F4_final_comparison.csv) and [`F2_paired_bootstrap.csv`](kindify_m3/tables/F2_paired_bootstrap.csv).

## Repository layout

| Path | Contents |
| --- | --- |
| `docs/combined_milestone_report.md` | Combined summary of the Milestone 1 and 2 reports |
| `notebooks/Milestone1_Kindify.ipynb` | Milestone 1 dataset exploration and preprocessing |
| `notebooks/Milestone2_Kindify.ipynb` | Milestone 2 cleaning, model comparison, augmentation, and balancing experiments. The public copy omits row-level manual review examples. |
| `notebooks/Milestone3_Notebook.ipynb` | Milestone 3 tuning, representations, held-out sources, and final comparison |
| `notebooks/Milestone3_Colab_MARBERT.ipynb` | Colab workflow for frozen MARBERTv2 sentence vectors |
| `notebooks/Milestone3_Colab_MARBERT_finetune.ipynb` | Colab workflow for fine-tuning MARBERTv2 |
| `Milestone3_AraVec_local.py` | AraVec vector extraction script |
| `app.py`, `kindify_predict.py`, `kindify_translation.py` | Gradio demo, model inference, and local text conversion |
| `kindify_m3/` | Milestone 3 tables, figures, and the saved hybrid Logistic Regression and SVM model |
| `kindify_results_m2/` | Milestone 2 aggregate tables and figures |
| `requirements.txt` | Pinned app and notebook dependencies |

## How to run

Use Python 3.14 and install the pinned packages:

```bash
python -m pip install -r requirements.txt
python app.py
```

Open the local link printed by Gradio.

- Logistic Regression and SVM use the saved hybrid model. The first run downloads `UBC-NLP/MARBERTv2` from Hugging Face to compute sentence vectors.
- The fine-tuned MARBERTv2 result needs a `marbert_S4` checkpoint in `kindify_m3/models/marbert_S4/` or the folder set by `KINDIFY_MARBERT_DIR`. The checkpoint is about 326 MB and is not in this repository. Recreate it with `notebooks/Milestone3_Colab_MARBERT_finetune.ipynb`. Without it, the demo shows the Logistic Regression and SVM results.
- English is translated to Arabic locally with OPUS-MT; its weights download on first use. Franco-Arabic uses the Qwen transliterator when its weights are already cached, otherwise the demo uses its offline fallback. Converted Arabic text is shown before the result.
- Run notebooks from the repository root. The Milestone 3 notebook downloads HAYAA and caches intermediate files under `~/kindify_cache`. Put frozen MARBERTv2 or AraVec vectors in `~/kindify_cache/embeddings/`.
- `Milestone3_AraVec_local.py` needs `gensim`; use Python 3.12 for that script because the listed Gensim version has no Python 3.14 wheel.

## Limitations

- HAYAA sources disagree on toxicity labels. In a manual review of 30 Milestone 2 errors, 13 appeared to be label disagreements.
- Results vary by source. Holding NUHA out of training reduced Toxic F1 by about 0.26, mostly through lower recall.
- Milestone 3 choices used validation data, but the test set had already been scored for Milestone 2, so it is not a fully fresh test for the combined project.
- The Milestone 2 MARBERTv2 model was re-trained with the same settings after its original weights were lost. Its current test F1 is 0.7645 versus 0.7641 in the Milestone 2 report.
- A **Safe** result is not a guarantee that a comment is harmless. Dialect, sarcasm, labeling differences, and missing conversation context can affect predictions.

The app stores run history, including original input, in a local SQLite file named `kindify_history.sqlite3`. Keep that file private. Dataset files and row-level review examples are not included in this public repository.

## Authors

- Jana Mohamed Abdelhafeez — 23-101097
- Icel Tamer Hassan — 23-101104

## References

- HAYAA dataset: [`youssefreda9/HAYAA`](https://huggingface.co/datasets/youssefreda9/HAYAA). See its dataset card for access, license, and original sources.
- Abdul-Mageed, M., Elmadany, A., and Nagoudi, E. M. B. (2021). “ARBERT & MARBERT: Deep Bidirectional Transformers for Arabic.” *ACL 2021*. Model: [`UBC-NLP/MARBERTv2`](https://huggingface.co/UBC-NLP/MARBERTv2).
- Soliman, A. B., Eissa, K., and El-Beltagy, S. R. (2017). “AraVec: A Set of Arabic Word Embedding Models for Use in Arabic NLP.” *Procedia Computer Science*, 117.
- Pedregosa, F., et al. (2011). “Scikit-learn: Machine Learning in Python.” *JMLR*, 12.
- Wolf, T., et al. (2020). “Transformers: State-of-the-Art Natural Language Processing.” *EMNLP 2020: System Demonstrations*.

