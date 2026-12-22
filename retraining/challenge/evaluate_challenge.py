"""Evaluate the frozen project models on the held-out synthetic challenge set.

This script performs no training and no threshold selection. Translation is the same
local route as the app. Context-labeled items are listed but excluded from binary metrics.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
import kindify_extras as X
from kindify_predict import Kindify

HERE = Path(__file__).resolve().parent


def main() -> None:
    torch.set_num_threads(1)
    with (HERE / "heldout_200.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    routed, failures = [], []
    for row in rows:
        try:
            arabic, _ = X.to_arabic(X.normalize(row["text"]))
            routed.append(arabic)
        except X.TranslationError as exc:
            routed.append("")
            failures.append({"id": row["id"], "text": row["text"], "error": str(exc)})
    valid_idx = [i for i, text in enumerate(routed) if text]
    model = Kindify()
    predictions: dict[int, dict] = {}
    for start in range(0, len(valid_idx), 32):
        inds = valid_idx[start:start + 32]
        out = model.predict([routed[i] for i in inds])
        predictions.update(zip(inds, out))

    results = {"suite": "synthetic manually authored held-out Arabic toxicity challenge",
               "n_total": len(rows), "n_binary_clear": sum(r["gold_label"] in ("Toxic", "Safe") for r in rows),
               "n_context_excluded": sum(r["gold_label"] == "Context" for r in rows),
               "translation_failures": failures, "models": {}}
    output_rows = []
    for model_name in ("LR", "SVM", "MARBERTv2"):
        chosen = [(i, r) for i, r in enumerate(rows) if r["gold_label"] in ("Toxic", "Safe") and i in predictions]
        y = np.array([r["gold_label"] == "Toxic" for _, r in chosen], dtype=int)
        score = np.array([predictions[i][model_name]["score"] for i, _ in chosen])
        threshold = float(predictions[chosen[0][0]][model_name]["threshold"])
        yh = score >= threshold
        tn, fp, fn, tp = confusion_matrix(y, yh, labels=[0, 1]).ravel().tolist()
        results["models"][model_name] = {
            "threshold": threshold, "score_type": predictions[chosen[0][0]][model_name]["score_type"],
            "evaluated_n": len(y), "accuracy": float(accuracy_score(y, yh)),
            "precision_toxic": float(precision_score(y, yh, zero_division=0)),
            "recall_toxic": float(recall_score(y, yh, zero_division=0)),
            "f1_toxic": float(f1_score(y, yh, zero_division=0)),
            "macro_f1": float(f1_score(y, yh, average="macro")),
            "false_positives": fp, "false_negatives": fn,
            "confusion_tn_fp_fn_tp": [tn, fp, fn, tp],
        }
        for (i, row), score_value, label_pred in zip(chosen, score, yh):
            output_rows.append({"id": row["id"], "model": model_name, "gold": row["gold_label"],
                                "predicted": "Toxic" if label_pred else "Safe", "score": float(score_value),
                                "threshold": threshold, "text": row["text"],
                                "error": "false_positive" if label_pred and row["gold_label"] == "Safe" else
                                         "false_negative" if not label_pred and row["gold_label"] == "Toxic" else ""})
    results["unscored_rows"] = len(rows) - len(valid_idx)
    (HERE / "challenge_results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (HERE / "challenge_predictions.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(output_rows[0]))
        w.writeheader(); w.writerows(output_rows)
    print(json.dumps(results, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
