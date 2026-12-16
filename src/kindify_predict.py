"""Kindify inference for Arabic dialect toxicity classification."""
import json
import os
import re
import unicodedata
from pathlib import Path

import joblib
import numpy as np
import torch
from scipy import sparse

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "results" / "kindify_results_m3" / "models"
MODEL_FILE = MODEL_DIR / "kindify_hybrid.joblib"
MARBERT_FT_THRESHOLD = 0.7778909802436829


def find_finetuned_dir():
    """Find fine-tuned weights across common project/cache layouts."""
    candidates = []
    env_path = os.getenv("KINDIFY_MARBERT_DIR")
    if env_path:
        candidates.append(Path(env_path).expanduser())
    candidates.extend([
        MODEL_DIR / "marbert_S4_adapted",
        MODEL_DIR / "marbert_S4",
        PROJECT_ROOT / "models" / "marbert_S4",
        PROJECT_ROOT / "marbert_S4",
        Path.home() / "kindify_cache" / "marbert_S4",
    ])
    for candidate in candidates:
        if (candidate / "config.json").is_file() and any(
            (candidate / name).exists()
            for name in ("model.safetensors", "pytorch_model.bin", "model.safetensors.index.json")
        ):
            return candidate.resolve()
    return None


def prep(x, ya=True, punct=True, alef=True, ta=False):
    x = unicodedata.normalize("NFKC", str(x))
    x = re.sub(r"[\u200b-\u200f\u202a-\u202e\u2060\ufeff]", "", x)
    x = re.sub(r"[\u064b-\u065f\u0670\u0640]", "", x)
    x = re.sub(r"(?<=[\u0600-\u06ff])[.·](?=[\u0600-\u06ff])", "", x)
    if re.search(r"[\u0600-\u06ffA-Za-z0-9]", x):
        x = re.sub(r"[\U0001F000-\U0001FAFF\u2600-\u27BF\u2300-\u23FF]", " ", x)
    if re.fullmatch(r"(?:[\u0600-\u06ff]\s+){2,}[\u0600-\u06ff]", x.strip()):
        x = re.sub(r"\s+", "", x.strip())
    if re.fullmatch(r"(?:[A-Za-z]\s+){2,}[A-Za-z]", x.strip()):
        x = re.sub(r"\s+", "", x.strip())
    x = re.sub(r"([\u0621-\u064a])\1{2,}", r"\1", x)
    x = re.sub(r"([A-Za-z])\1{2,}", r"\1", x, flags=re.IGNORECASE)
    if alef:
        x = re.sub("[أإآٱ]", "ا", x)
    if ya:
        x = x.replace("ى", "ي")
    if ta:
        x = x.replace("ة", "ه")
    return re.sub(r"\s+", " ", x).strip()


class Kindify:
    def __init__(self):
        from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer
        torch.set_grad_enabled(False)
        if not MODEL_FILE.is_file():
            raise FileNotFoundError(f"Hybrid model file is missing: {MODEL_FILE}")
        self.b = joblib.load(MODEL_FILE)
        self.tok = AutoTokenizer.from_pretrained(self.b["marbert"])
        self.enc = AutoModel.from_pretrained(self.b["marbert"]).float().eval()

        self.ft_dir = find_finetuned_dir()
        self.ft = None
        self.ft_tok = None
        self.ft_threshold = MARBERT_FT_THRESHOLD
        if self.ft_dir:
            self.ft = AutoModelForSequenceClassification.from_pretrained(str(self.ft_dir)).float().eval()
            self.ft_tok = AutoTokenizer.from_pretrained(str(self.ft_dir))
            info = self.ft_dir / "kindify_threshold.json"
            if info.is_file():
                self.ft_threshold = float(json.loads(info.read_text(encoding="utf-8"))["threshold"])

    @property
    def marbert_available(self):
        return self.ft is not None

    @torch.no_grad()
    def _embed(self, texts):
        out = []
        for i in range(0, len(texts), 32):
            batch = texts[i:i + 32]
            e = self.tok(batch, return_tensors="pt", padding=True, truncation=True,
                         max_length=self.b["max_length"])
            h = self.enc(**e).last_hidden_state
            mask = e["attention_mask"].unsqueeze(-1).float()
            out.append(((h * mask).sum(1) / mask.sum(1).clamp(min=1)).numpy())
        return np.vstack(out).astype(np.float32)

    @torch.no_grad()
    def _finetuned(self, texts):
        out = []
        for i in range(0, len(texts), 32):
            batch = texts[i:i + 32]
            e = self.ft_tok(batch, return_tensors="pt", padding=True, truncation=True,
                            max_length=self.b["max_length"])
            out.append(torch.softmax(self.ft(**e).logits.float(), -1)[:, 1].numpy())
        return np.concatenate(out)

    def predict(self, texts):
        t = [prep(x, **self.b["prep"]) for x in texts]
        tf = sparse.hstack([self.b["word_vec"].transform(t), self.b["char_vec"].transform(t)]).tocsr()
        emb = self.b["marbert_scaler"].transform(self._embed(t)) / np.sqrt(768)
        results = [dict() for _ in t]
        word_matrix = self.b["word_vec"].transform(t)
        word_names = self.b["word_vec"].get_feature_names_out()
        for name, model in self.b["models"].items():
            features = sparse.hstack([tf, sparse.csr_matrix(model["alpha"] * emb)]).tocsr()
            scores = (model["clf"].predict_proba(features)[:, 1]
                      if name == "LR" else model["clf"].decision_function(features))
            # Surface the strongest word-level linear contributions for this specific input.
            # Character and dense embedding features remain part of the score but are not presented
            # as human-readable evidence.
            coef = np.asarray(model["clf"].coef_).reshape(-1)[:len(word_names)]
            contributions = word_matrix.multiply(coef)
            for index, (result, score) in enumerate(zip(results, scores)):
                row = contributions.getrow(index)
                ranked = sorted(zip(row.indices, row.data), key=lambda item: abs(item[1]), reverse=True)
                positive, negative = [], []
                for feature_index, contribution in ranked:
                    term = str(word_names[feature_index]).strip()
                    if len(term) < 2 or not re.search(r"[\u0600-\u06ffA-Za-z]", term):
                        continue
                    item = {"term": term, "contribution": float(contribution)}
                    if contribution > 0 and len(positive) < 3:
                        positive.append(item)
                    elif contribution < 0 and len(negative) < 3:
                        negative.append(item)
                    if len(positive) == 3 and len(negative) == 3:
                        break
                result[name] = {
                    "toxic": bool(score >= model["threshold"]),
                    "score": float(score),
                    "threshold": float(model["threshold"]),
                    "score_type": model["score"],
                    "positive_terms": positive,
                    "negative_terms": negative,
                }
        if self.ft is not None:
            for result, score in zip(results, self._finetuned(t)):
                result["MARBERTv2"] = {
                    "toxic": bool(score >= self.ft_threshold), "score": float(score),
                    "threshold": float(self.ft_threshold), "score_type": "probability",
                }
        return results

