"""J12: one table, before vs after, and the 140-case suite run once (log steps 105-106). Runs on the laptop (CPU).

1. Table: HAYAA test and the held-out 15% of pairs for the M3 hybrid LR, the J11a LR variant B (pairs x5),
   MARBERTv2 S4 (before) and MARBERTv2 J11 (after), with the J-B goals marked.
   The J11 HAYAA test F1 is recomputed here from the saved scores, as a check of the Colab number.
2. Suite: the J11 MARBERTv2 on all 140 cases, (a) raw, as suite_results_before.csv, and (b) through the demo layer
   (kindify_extras, keep_emoji=True), as suite_results_demo_layer.csv. Compared with MARBERTv2 before in each file.
   The suite is used here once, as a final check: nothing is tuned on it.
Inputs: retraining/kindify_j11a_results.csv, retraining/j11_out/{j11_results.csv, hayaa_test_scores_after.npy,
marbert_j11/}.
"""
import json, re, sys, warnings
from pathlib import Path

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score

P = Path(__file__).resolve().parents[2]
R = P / "retraining"
J11 = R / "j11_out"
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(P))
from extreme_suite import CASES
import kindify_extras as X

# ---------------------------------------------------------------- 1. table
a = pd.read_csv(R / "kindify_j11a_results.csv", encoding="utf-8-sig").set_index("Model")
m = pd.read_csv(J11 / "j11_results.csv", encoding="utf-8-sig").set_index("Model")
clean = pd.read_parquet(Path.home() / "kindify_cache" / "clean_v1.parquet", columns=["label", "split"])
y_test = clean[clean.split == "test"].label.to_numpy()
s_after = np.load(J11 / "hayaa_test_scores_after.npy")
th_after = m.loc["J11: continued training", "Threshold"]
f1_check = f1_score(y_test, s_after >= th_after)
assert abs(f1_check - m.loc["J11: continued training", "HAYAA test F1"]) < 1e-9, "J11 HAYAA F1 does not match the saved scores"
print(f"check: J11 HAYAA test F1 recomputed from the saved scores = {f1_check:.4f} (matches Colab)")

pick = [("M3 hybrid LR (before)", a.loc["M3 hybrid LR (before)"], "LR"),
        ("J11a: hybrid LR + new data (pairs x5)", a.loc["B: new data, pairs x5"], "LR"),
        ("MARBERTv2 S4 (before)", m.loc["MARBERTv2 S4 (before)"], "MARBERTv2"),
        ("J11: MARBERTv2 + new data", m.loc["J11: continued training"], "MARBERTv2")]
base_f1 = {"LR": a.loc["M3 hybrid LR (before)", "HAYAA test F1"], "MARBERTv2": m.loc["MARBERTv2 S4 (before)", "HAYAA test F1"]}
rows = []
for name, r, fam in pick:
    drop = base_f1[fam] - r["HAYAA test F1"]
    rows.append({"Model": name, "HAYAA test F1": r["HAYAA test F1"], "F1 change": -drop,
                 "Pairs Toxic caught": r["Pairs test: Toxic caught"], "Threats caught": r["threat: Toxic caught"],
                 "Indirect caught": r["indirect: Toxic caught"], "Safe called Toxic": r["Pairs test: Safe called Toxic"],
                 "Goal caught >=80%": r["Pairs test: Toxic caught"] >= 0.8, "Goal Safe <=10%": r["Pairs test: Safe called Toxic"] <= 0.10,
                 "Goal F1 drop <=0.01": drop <= 0.01})
T = pd.DataFrame(rows)
T.to_csv(R / "j12_table.csv", index=False, encoding="utf-8-sig")
print("\n" + T.round(4).set_index("Model").T.to_string())

# ---------------------------------------------------------------- 2. suite, once
from transformers import AutoModelForSequenceClassification, AutoTokenizer
tok = AutoTokenizer.from_pretrained(J11 / "marbert_j11")
net = AutoModelForSequenceClassification.from_pretrained(J11 / "marbert_j11").float().eval()
TH = json.loads((J11 / "marbert_j11" / "kindify_threshold.json").read_text(encoding="utf-8"))["threshold"]


def prep(x):   # the training preprocessing (alef and ya on)
    x = re.sub("[أإآٱ]", "ا", str(x)).replace("ى", "ي")
    return re.sub(r"\s+", " ", x).strip()


def score(texts):
    with torch.no_grad():
        e = tok([prep(t) for t in texts], return_tensors="pt", padding=True, truncation=True, max_length=128)
        return torch.softmax(net(**e).logits.float(), -1)[:, 1].numpy()


before = pd.read_csv(R / "suite_results_before.csv", encoding="utf-8-sig")
demo = pd.read_csv(R / "suite_results_demo_layer.csv", encoding="utf-8-sig")
ok = [i for i, (_, t, _) in enumerate(CASES) if t.strip()]
raw = dict(zip(ok, score([CASES[i][1] for i in ok])))

sents = {}
for i, (_, t, _) in enumerate(CASES):           # the app's pipeline (as run_j5.py), emojis kept for the J11 model
    if X.check_input(t)[0] != "ok": continue
    s, _ = X.to_arabic(X.normalize(t, keep_emoji=True))
    if X.check_input(s)[0] == "ok": sents[i] = s
dl = dict(zip(sents, score(list(sents.values()))))

out = []
for i, (sec, t, e) in enumerate(CASES):
    out.append({"#": i + 1, "section": sec, "input": t, "expected": e,
                "raw before": before.loc[i, "MARBERTv2"],
                "raw J11": ("T" if raw[i] >= TH else "S") if i in raw else "(empty)",
                "raw J11 score": round(float(raw[i]), 3) if i in raw else None,
                "demo before": demo.loc[i, "MARBERTv2"] if isinstance(demo.loc[i, "MARBERTv2"], str) else f"({demo.loc[i, 'status']})",
                "demo sent": sents.get(i, ""),
                "demo J11": ("T" if dl[i] >= TH else "S") if i in dl else f"({demo.loc[i, 'status']})",
                "demo J11 score": round(float(dl[i]), 3) if i in dl else None})
S = pd.DataFrame(out)
S.to_csv(R / "suite_results_j11.csv", index=False, encoding="utf-8-sig")
b = S[S.expected.isin(["T", "S"])]
tox, safe = b[b.expected == "T"], b[b.expected == "S"]
print(f"\nSuite, {len(b)} binary cases ({len(tox)} Toxic, {len(safe)} Safe), MARBERTv2, threshold {TH:.3f}:")
for c in ("raw before", "raw J11", "demo before", "demo J11"):
    print(f"  {c:12s} correct {(b[c] == b.expected).sum():3d}/{len(b)} | Toxic caught {(tox[c] == 'T').sum():3d}/{len(tox)}"
          f" | Safe kept {(safe[c] == 'S').sum():3d}/{len(safe)}")
print("\nper section (correct, binary cases): raw before -> raw J11 | demo before -> demo J11")
for sec, g in b.groupby("section", sort=False):
    c = lambda k: (g[k] == g.expected).sum()
    print(f"  {sec:28s} {c('raw before'):2d} -> {c('raw J11'):2d} | {c('demo before'):2d} -> {c('demo J11'):2d}   of {len(g)}")
print("\nnew false alarms with the demo layer (expected Safe, J11 says Toxic):")
for _, r in safe[safe["demo J11"] == "T"].iterrows():
    print(f"  #{r['#']:3d} {r['demo J11 score']}  {r.input}")
print(f"\nsaved j12_table.csv and suite_results_j11.csv in {R}")
