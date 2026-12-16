# Kindify: Arabic Dialect Toxicity Detection

Kindify is a Gradio app that classifies Arabic dialect comments as **Safe**, **Toxic**, or **Context-dependent**. It compares fine-tuned MARBERTv2 with Logistic Regression and Linear SVM.

## Run locally

Use Python 3.14, then run:

```bash
python -m pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:7860` in your browser. The models load when you first classify a comment.

## Arabic, English, and Franco-Arabic

- Arabic is classified directly.
- English is translated to Arabic locally with OPUS-MT. Its model downloads on first use.
- Franco-Arabic uses the Qwen transliterator when its model is already cached. Otherwise, Kindify uses its built-in offline fallback.

Kindify shows the Arabic text used for classification. User text is not sent to an inference API.

## Models

The repository includes the saved Logistic Regression and Linear SVM model. The fine-tuned MARBERTv2 checkpoint from the supplied ZIP is too large for a regular GitHub file, so it is not included here. Recreate it with [`notebooks/Milestone3_Colab_MARBERT_finetune.ipynb`](notebooks/Milestone3_Colab_MARBERT_finetune.ipynb), then place it in `kindify_m3/models/marbert_S4/` or set `KINDIFY_MARBERT_DIR` to its folder.

The supplied adapted checkpoint was trained with 84 labeled challenge examples. Results on those same examples are not an independent accuracy estimate.

## Data and limitations

The research uses the [HAYAA dataset](https://huggingface.co/datasets/youssefreda9/HAYAA). The dataset is not included; follow its dataset card for access, licensing, and citations. See the [combined milestone report](docs/combined_milestone_report.md) for the research summary.

Results reflect HAYAA's labels and source mix. Dialect, sarcasm, and missing context can affect predictions. A **Safe** result is not a guarantee that a comment is harmless. Review the converted Arabic text before relying on a result.

The app stores run history, including original input, in a local SQLite file named `kindify_history.sqlite3`. Keep that file private.

