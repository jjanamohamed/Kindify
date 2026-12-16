# Kindify: Arabic Dialect Toxicity Detection

Kindify classifies Arabic dialect comments as **Safe**, **Toxic**, or **Context-dependent** using the project's Logistic Regression, Linear SVM, and fine-tuned MARBERTv2 models. English is translated locally to Arabic, and Franco-Arabic is transliterated locally before classification. The resulting Arabic text is shown with the results.

## Run locally

1. Use the Python version and package versions listed in `requirements.txt` (the saved hybrid model requires a compatible scikit-learn version).
2. Install dependencies: "pip install -r requirements.txt"
3. Start the app: "python app.py"
4. Open `http://127.0.0.1:7860`.

The app opens before loading prediction models. The first click on **Classify** loads the prediction models; this can take a little while, but it no longer blocks the interface from opening. Arabic-only input bypasses translation models. English-to-Arabic uses the local OPUS-MT model, downloaded on first use. Franco-Arabic uses the local Qwen transliterator only when its weights are already cached; otherwise a fast offline transliteration fallback is used. No inference API receives the user's text. For CPU use, 16 GB RAM is recommended; a supported NVIDIA GPU can improve speed.

## Model files and MARBERTv2 fine-tuned results

The ZIP contains `kindify_m3/models/kindify_hybrid.joblib`, which supports the Logistic Regression and Linear SVM results, and a MARBERTv2 checkpoint adapted from the HAYAA-trained model using 84 Arabic-labeled examples in the supplied challenge suite. MARBERTv2 is the primary model in the interface; LR and SVM are comparison models only when its checkpoint is unavailable. The app searches these locations:

- `kindify_m3/models/marbert_S4_adapted/` (adapted checkpoint, if present)
- `kindify_m3/models/marbert_S4/`
- `models/marbert_S4/`
- `marbert_S4/`
- `~/kindify_cache/marbert_S4/`
- the directory set in the `KINDIFY_MARBERT_DIR` environment variable

The supplied challenge labels were used for adaptation, so results on those same examples are not an independent accuracy estimate. Validate against a separate labeled sample before using the model for decisions beyond the demo.

The included `marbert_S4` folder already contains the primary checkpoint. It must contain `config.json` and model weights (`model.safetensors` or `pytorch_model.bin`). If you replace or move the checkpoint, copy it into one of the locations above or set `KINDIFY_MARBERT_DIR` to its path. The app reports when these weights are missing instead of silently presenting LR/SVM as the primary result. The included Colab notebook recreates the original HAYAA-trained checkpoint and downloads a ready-to-extract `marbert_S4.zip` at the end.

## Updated app features

- Purple interface theme; no emojis.
- Arabic-dialect-first interface and input guidance.
- English-only input is translated locally and classified in Arabic; mixed Arabic/English input is processed segment by segment.
- Franco-Arabic transliteration with a fast offline fallback, with the resulting Arabic text displayed before results. Arabic-only input skips translation and goes directly to classification.
- Unicode, diacritic, tatweel, elongation, punctuation-obfuscation, and zero-width-character normalization before model inference.
- Borderline predictions are reported as Context-dependent; emoji-only input is handled without being rejected as unsupported.
- Prediction models load on the first Classify click instead of during app startup, so the Gradio interface remains responsive and the Classify action is registered before model loading begins.
- Per-model explanations showing the score, threshold, and why that model returned Safe or Toxic. These are threshold explanations, not token-level causal explanations.
- Local SQLite run history, including original input, transliterated text, scores, and results. The history database is created as `kindify_history.sqlite3` beside `app.py` and can be cleared from the History tab.
- Input handling for blank, very short, oversized, and unsupported inputs, plus clear messages when transliteration or model loading fails.
- Sample comments include both Safe and Toxic examples.

## Important interpretation note

The project models are trained on HAYAA labels, which contain source disagreements and dialect limitations. A Safe prediction is not a guarantee that a comment is harmless. Transliteration can also lose slang, sarcasm, or local context. The displayed explanations describe each model's threshold decision; they do not claim to identify the exact words that caused the classification.

## Project files

- `app.py`: Gradio interface and run history.
- `kindify_predict.py`: model loading and inference.
- `kindify_m3/models/kindify_hybrid.joblib`: saved hybrid LR/SVM model.
- `Milestone3_Colab_MARBERT_finetune.ipynb`: fine-tuned MARBERTv2 training workflow.
- `kindify_m3/tables/` and `kindify_m3/figures/`: experiment outputs.


## Free Franco-Arabic transliteration model

No paid API, API key, or user-dataset training is used.

- Franco/Arabizi: `medievalo/Qwen2.5-1.5B-Arabizi-MSA-Transliterator` (Apache-2.0).
If its weights are already cached, the app can use `medievalo/Qwen2.5-1.5B-Arabizi-MSA-Transliterator` locally. The model is optional because it is large; if absent, the app uses a fast offline word and character transliteration fallback for common Egyptian spellings. Review converted text before relying on the classification, especially for uncommon words, slang, sarcasm, names, and code-switching.

Franco-Arabic has no universal spelling standard. Some Latin words are ambiguous between English and Franco, so no model can guarantee every conversion. Review the Arabic text shown by Kindify before relying on the toxicity classification, especially for slang, sarcasm, names, and code-switching.
