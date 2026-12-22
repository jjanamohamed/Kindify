"""Kindify: score Arabic texts with the three project models.

- Logistic Regression and Linear SVM (Milestone 3): hybrid features = tuned word + char TF-IDF
  plus frozen MARBERTv2 sentence vectors (mean of the last layer), loaded from milestone3/kindify_m3/models/kindify_hybrid.joblib.
- MARBERTv2: the first fine-tuned checkpoint found under ``FT_DIRS``. This project candidate bundles the recovered
  ``marbert_S4`` baseline. A separately trained J11 checkpoint is optional and is not bundled. Each checkpoint can
  carry its own threshold in ``kindify_threshold.json``; checkpoint-specific fallback values are used only if absent.

Every model gets the same preprocessing as in training (prep()), and each uses the threshold chosen on
validation half A. LR and MARBERTv2 give a probability of Toxic; the SVM gives a margin (distance from its
decision boundary), so its score is compared with its own threshold.
"""
import json
import math
import os
import re
from pathlib import Path
import numpy as np
import joblib
import torch
from requests.exceptions import RequestException
from scipy import sparse

HERE = Path(__file__).resolve().parent
MODEL_ROOT = Path(os.environ.get("KINDIFY_MODEL_ROOT", HERE)).expanduser().resolve()
MODEL_FILE = MODEL_ROOT / "milestone3" / "kindify_m3" / "models" / "kindify_hybrid.joblib"
BASE_ENCODER_ID = "UBC-NLP/MARBERTv2"
# The conversion commit adds model.safetensors equivalent to the legacy pytorch_model.bin.
# Keep the tokenizer pinned to its parent commit, whose tokenizer files are unchanged by that conversion.
BASE_ENCODER_REVISION = "6f218da63c9249f14dedc87cde07fdb374bf7094"
BASE_TOKENIZER_REVISION = "fe88db9db8ccdb0c4e1627495f405c44a5f89066"
FT_DIRS = [MODEL_ROOT / "retraining" / "outputs" / "Kindify_MARBERT_Improved",  # validated experiment, when installed
           MODEL_ROOT / "retraining" / "j11_out" / "marbert_j11",  # Phase J (J11) model
           MODEL_ROOT / "milestone3" / "kindify_m3" / "models" / "marbert_S4"]
FT_THRESHOLDS = {
    "marbert_j11": 0.8453049659729004,  # held-out HAYAA validation threshold in j11_results.csv
    "marbert_S4": 0.7778909802436829,   # Milestone 2 metadata, MARBERTv2|S4|42
}


class ModelArtifactError(RuntimeError):
    """A required model bundle or checkpoint is absent or incompatible."""


def _positive_column(clf):
    """Return the probability column for label 1, and reject ambiguous class orders."""
    classes = list(getattr(clf, "classes_", ()))
    if classes.count(1) != 1:
        raise ModelArtifactError(f"Expected a binary classifier with positive label 1; found classes {classes!r}.")
    return classes.index(1)


def prep(x, ya=True, punct=True, alef=True, ta=False):
    # Same as the notebooks: unify alef forms, ى to ي, collapse whitespace. Punctuation is always kept:
    # `punct` is accepted only because the saved model's settings (bundle["prep"]) include it, and it has no effect.
    x = str(x)
    if alef: x = re.sub("[أإآٱ]", "ا", x)
    if ya: x = x.replace("ى", "ي")
    if ta: x = x.replace("ة", "ه")
    return re.sub(r"\s+", " ", x).strip()


class Kindify:
    def __init__(self):
        if not MODEL_FILE.is_file():
            raise ModelArtifactError(f"Hybrid model bundle not found: {MODEL_FILE}")
        from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer
        try:
            self.b = joblib.load(MODEL_FILE)
        except (OSError, ValueError, EOFError, KeyError, ImportError) as exc:
            raise ModelArtifactError(f"Could not load hybrid model bundle {MODEL_FILE}: {exc}") from exc
        required = {"marbert", "max_length", "prep", "word_vec", "char_vec", "marbert_scaler", "models"}
        missing = required.difference(self.b)
        if missing:
            raise ModelArtifactError(f"Hybrid model bundle is missing fields: {', '.join(sorted(missing))}.")
        if not {"LR", "SVM"}.issubset(self.b["models"]):
            raise ModelArtifactError("Hybrid model bundle must contain trained LR and SVM estimators.")
        if self.b["marbert"] != BASE_ENCODER_ID:
            raise ModelArtifactError(
                f"Hybrid bundle expects base encoder {BASE_ENCODER_ID!r}; found {self.b['marbert']!r}."
            )
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # Prefer complete, revision-addressed snapshots already in the standard HF cache. This
        # avoids needless Hub metadata requests and makes the model usable offline after first use.
        from huggingface_hub.constants import HF_HUB_CACHE
        hub_cache = Path(HF_HUB_CACHE)
        repo_cache = hub_cache / f"models--{BASE_ENCODER_ID.replace('/', '--')}" / "snapshots"
        enc_snapshot = repo_cache / BASE_ENCODER_REVISION
        tok_snapshot = repo_cache / BASE_TOKENIZER_REVISION
        cached_enc = enc_snapshot if all((enc_snapshot / name).is_file() for name in ("config.json", "model.safetensors")) else None
        cached_tok = tok_snapshot if all((tok_snapshot / name).is_file() for name in ("config.json", "tokenizer_config.json", "vocab.txt")) else None
        # The default branch has only a legacy pytorch_model.bin, which current torch refuses to
        # unpickle under weights_only=True. Pin the official Safetensors conversion so it cannot
        # fall back to that pickle. Transformers caches this revision under its normal HF cache,
        # allowing subsequent/offline inference once the files have been fetched.
        self.tok = AutoTokenizer.from_pretrained(
            str(cached_tok) if cached_tok else BASE_ENCODER_ID,
            **({"local_files_only": True} if cached_tok else {"revision": BASE_TOKENIZER_REVISION}),
        )
        self.enc = AutoModel.from_pretrained(
            str(cached_enc) if cached_enc else BASE_ENCODER_ID,
            **({"local_files_only": True} if cached_enc else {"revision": BASE_ENCODER_REVISION}),
            use_safetensors=True,
        ).to(self.device).float().eval()
        ft = next((d for d in FT_DIRS if (d / "config.json").exists()), None)
        self.ft_dir = ft
        self.ft = AutoModelForSequenceClassification.from_pretrained(ft).to(self.device).float().eval() if ft else None
        self.ft_tok = AutoTokenizer.from_pretrained(ft) if ft else None
        self.thresholds = {name: float(model["threshold"]) for name, model in self.b["models"].items()}
        # Prefer a checkpoint's explicit validation threshold. The bundled CSVs document
        # different thresholds for J11 and the older S4 checkpoint, so never share one default.
        info = ft / "kindify_threshold.json" if ft else None
        if info and info.exists():
            metadata = json.loads(info.read_text(encoding="utf-8"))
            self.ft_threshold = float(metadata["threshold"])
        else:
            self.ft_threshold = FT_THRESHOLDS[ft.name] if ft else None
        # Reproducible validation-only threshold overrides are separate from the saved
        # model bundle/checkpoint so original artifacts remain byte-for-byte preserved.
        override_path = MODEL_ROOT / "retraining" / "challenge" / "validation_thresholds.json"
        if override_path.is_file():
            overrides = json.loads(override_path.read_text(encoding="utf-8"))
            for name, threshold in overrides.get("thresholds", {}).items():
                threshold = float(threshold)
                if not math.isfinite(threshold):
                    raise ModelArtifactError(f"Non-finite threshold override for {name!r} in {override_path}.")
                if name == "MARBERTv2" and ft and ft.name == "marbert_S4":
                    if not 0.0 <= threshold <= 1.0:
                        raise ModelArtifactError("MARBERTv2 probability threshold must be between 0 and 1.")
                    self.ft_threshold = threshold
                elif name in self.thresholds:
                    if name == "LR" and not 0.0 <= threshold <= 1.0:
                        raise ModelArtifactError("LR probability threshold must be between 0 and 1.")
                    self.thresholds[name] = threshold

    def _batches(self, texts, size=32):
        for i in range(0, len(texts), size): yield texts[i:i + size]

    @torch.no_grad()      # per call: Gradio runs each request in its own thread, where a global setting does not apply
    def _embed(self, texts):
        # Frozen MARBERTv2: mean of last-layer token vectors, padding excluded (as in the Colab notebook).
        out = []
        for t in self._batches(texts):
            e = self.tok(t, return_tensors="pt", padding=True, truncation=True, max_length=self.b["max_length"])
            e = {key: value.to(self.device) for key, value in e.items()}
            h = self.enc(**e).last_hidden_state; m = e["attention_mask"].unsqueeze(-1).float()
            out.append(((h * m).sum(1) / m.sum(1).clamp(min=1)).cpu().numpy())
        return np.vstack(out).astype(np.float32)

    @torch.no_grad()
    def _finetuned(self, texts):
        out = []
        for t in self._batches(texts):
            e = self.ft_tok(t, return_tensors="pt", padding=True, truncation=True, max_length=self.b["max_length"])
            e = {key: value.to(self.device) for key, value in e.items()}
            out.append(torch.softmax(self.ft(**e).logits.float(), -1)[:, 1].cpu().numpy())
        return np.concatenate(out)

    def predict(self, texts, ft_texts=None):
        """texts: list of raw strings. Returns one dict per text: {model: {toxic, score, threshold, score_type}}.
        ft_texts: optional texts for the fine-tuned MARBERT only. The caller must match its preprocessing to the
        selected checkpoint; the hybrid LR/SVM path always receives ``texts``."""
        return self.predict_with_features(texts, ft_texts)[0]

    def predict_with_features(self, texts, ft_texts=None):
        """Share the frozen encoder output within a request, before hybrid scaling."""
        t = [prep(x, **self.b["prep"]) for x in texts]
        tf = sparse.hstack([self.b["word_vec"].transform(t), self.b["char_vec"].transform(t)]).tocsr()
        frozen = self._embed(t)
        emb = self.b["marbert_scaler"].transform(frozen.copy()) / np.sqrt(768)
        res = [dict() for _ in t]
        for name, mdl in self.b["models"].items():
            X = sparse.hstack([tf, sparse.csr_matrix(mdl["alpha"] * emb)]).tocsr()
            if name == "LR":
                if mdl.get("score") != "probability":
                    raise ModelArtifactError("LR artifact score metadata is not probability; refusing ambiguous score display.")
                clf = mdl["clf"]
                if not hasattr(clf, "predict_proba"):
                    raise ModelArtifactError("LR artifact does not provide probabilities; refusing to label decision scores as probabilities.")
                s = clf.predict_proba(X)[:, _positive_column(clf)]
            else:
                if name == "SVM" and mdl.get("score") != "margin":
                    raise ModelArtifactError("SVM artifact score metadata is not a decision margin.")
                if name == "SVM" and list(getattr(mdl["clf"], "classes_", ())) != [0, 1]:
                    raise ModelArtifactError("SVM class order is not [0, 1]; decision-margin orientation is ambiguous.")
                s = mdl["clf"].decision_function(X)
            for r, v in zip(res, s):
                threshold = self.thresholds[name]
                r[name] = {"toxic": bool(v >= threshold), "score": float(v), "threshold": threshold, "score_type": mdl["score"]}
        if self.ft is not None:
            ft_t = t if ft_texts is None else [prep(x, **self.b["prep"]) for x in ft_texts]
            for r, v in zip(res, self._finetuned(ft_t)):
                r["MARBERTv2"] = {"toxic": bool(v >= self.ft_threshold), "score": float(v), "threshold": self.ft_threshold, "score_type": "probability"}
        return res, frozen
