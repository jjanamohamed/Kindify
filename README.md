# Kindify

Kindify is an Arabic dialect toxicity detection project. It combines the milestone research notebooks with a local Gradio prototype that classifies supported Arabic text as **Safe** or **Toxic** and can transliterate Franco-Arabic input before classification.

## Repository contents

- `notebooks/`: Milestone 1, 2, and 3 research and training notebooks. Notebook outputs and personal notebook metadata have been cleared; run the cells to recreate results.
- `docs/combined_milestone_report.md`: Combined summary of the Milestone 1 and Milestone 2 reports.
- `app.py`, `kindify_predict.py`, `kindify_translation.py`: Local prototype and inference code.
- `kindify_m3/models/kindify_hybrid.joblib`: Saved hybrid baseline model for the Logistic Regression and Linear SVM comparisons.
- `requirements.txt`: Project dependencies used for the Milestone 3 app.

## Run the prototype

Use Python 3.14 and install the listed dependencies:

```bash
python -m pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:7860` in a browser. The app loads prediction models when the first classification is requested. The first Franco-Arabic request may download the transliteration model from Hugging Face.

### Fine-tuned MARBERTv2 checkpoint

The fine-tuned MARBERTv2 checkpoint is not stored in this repository because its weights exceed GitHub's standard file-size limit. Recreate it with [`notebooks/Milestone3_Colab_MARBERT_finetune.ipynb`](notebooks/Milestone3_Colab_MARBERT_finetune.ipynb), then place the resulting `marbert_S4` directory at `kindify_m3/models/marbert_S4/` or set `KINDIFY_MARBERT_DIR` to the checkpoint directory. The app can use the included hybrid model for its Logistic Regression and Linear SVM results without that checkpoint.

## Research data

The research notebooks use the HAYAA Arabic toxicity dataset. Obtain it from the [HAYAA dataset page](https://huggingface.co/datasets/youssefreda9/HAYAA) and follow the dataset card's access conditions, citations, and source dataset licenses. Dataset files and comment-level research examples are not included here.

## Model limitations

The classifier reflects the HAYAA labels and its source mix. The milestone evaluation found label disagreements, dialect variation, sarcasm, and missing conversational context among common error sources. A **Safe** result does not guarantee that a comment is harmless. Review the displayed transliteration and output, especially for slang, sarcasm, names, and code-switching. The per-model explanations describe threshold decisions; they do not identify causal words.

## Privacy and generated files

The app creates `kindify_history.sqlite3` beside `app.py` to store local runs. Do not publish this database. Model checkpoints, caches, and notebook outputs are also excluded by `.gitignore`.

