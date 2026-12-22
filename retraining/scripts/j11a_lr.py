"""J11a: laptop test. Retrain the M3 hybrid LR (word + char TF-IDF + frozen MARBERTv2 vectors) with the new data,
and compare with the M3 model on HAYAA test, HAYAA validation B and our held-out 15% of the pairs.

Steps
1. Rebuild S4, validation A/B and test exactly as Milestone3_Notebook.ipynb (cells 11, 13, 15), and check that
   refitting the M3 model on it reproduces the saved M3 test scores (f_scores/LR_R1+R2+R4 hybrid.npy).
2. New training data (log steps 94-99):
   - J8 relabels applied to HAYAA training rows (60 Toxic, 29 Safe, 1 dropped); rows not in S4 are added;
   - the HAYAA row in hayaa_exclude_rows.csv is removed;
   - the pairs' train split (346 pairs, 692 texts after the 2026-12-22 pair-split audit), once (variant A) or x5 (variant B);
   - the 4,929 OSACT5 emoji tweets.
3. Threshold: the best-F1 threshold on validation A plus the pairs' validation split (the M3 model keeps its own).
4. Goals (fixed before training, plan J-B): pairs test Toxic caught >= ~80%; Safe look-alikes called Toxic <= 10%;
   HAYAA test F1 drops by no more than 0.01.
Embeddings of new texts are computed on CPU (float32) and cached; the M3 S4/val/test vectors come from the cache.
"""
import hashlib
import re
import warnings

warnings.filterwarnings("ignore")
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import clone
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score, precision_recall_curve, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import os
# Laptop: the project folder and ~/kindify_cache. Colab: both set by J11a_Colab.ipynb (log step 101).
ROOT = Path(os.environ.get("KINDIFY_ROOT", Path(__file__).resolve().parents[2]))
DATA = ROOT / "retraining" / "data"
CACHE = Path(os.environ.get("KINDIFY_CACHE", Path.home() / "kindify_cache"))
EMB = CACHE / "embeddings"
OUT = ROOT / "retraining" / "j11a_results.csv"
SEED, BASE_ROWS, TOXIC_SHARE, VAL_ROWS = 42, 40000, 0.40, 20000


def prep(x, ya=True, alef=True):
    # Same as kindify_predict.prep with the M3 settings (alef and ya on, ta off, punctuation kept).
    x = str(x)
    if alef: x = re.sub("[أإآٱ]", "ا", x)
    if ya: x = x.replace("ى", "ي")
    return re.sub(r"\s+", " ", x).strip()


def dup_key(x):
    x = re.sub(r"http\S+|@\w+", "", x); x = re.sub("[ً-ْٰـ]", "", x)
    x = re.sub("[أإآٱ]", "ا", x).replace("ى", "ي").replace("ة", "ه")
    x = re.sub(r"[^\w]|_", "", x); return re.sub(r"(.)\1+", r"\1", x)


def best_threshold(y, s):
    p, r, t = precision_recall_curve(y, s)
    f = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-12)
    return float(t[int(np.argmax(f))])


# ---------------------------------------------------------------- 1. HAYAA sets, as in the M3 notebook
clean = pd.read_parquet(CACHE / "clean_v1.parquet")
train, val, test = (clean[clean.split == s].drop(columns="split").reset_index(drop=True) for s in ("train", "validation", "test"))
del clean


def by_source(d, n, seed):
    c = d.source.value_counts().sort_index(); e = n * c / c.sum(); q = np.floor(e).astype(int)
    q[(e - q).sort_values(ascending=False, kind="stable").index[: n - int(q.sum())]] += 1
    s = d.sample(frac=1, random_state=seed)
    return s[s.groupby("source").cumcount() < s.source.map(q)]


COLS = ["text", "t", "key", "label", "source"]
n_toxic = int(round(BASE_ROWS * train.label.mean()))
safe = by_source(train[train.label == 0], BASE_ROWS - n_toxic, SEED)
toxic = by_source(train[train.label == 1], n_toxic, SEED)
pool = train[(train.label == 1) & ~train.index.isin(toxic.index)]
base = pd.concat([safe[COLS].assign(origin="real"), toxic[COLS].assign(origin="real")], ignore_index=True)
extra = by_source(pool, int(round(TOXIC_SHARE / (1 - TOXIC_SHARE) * len(safe))) - len(toxic), SEED)[COLS].assign(origin="real_extra")
S4 = pd.concat([base, extra], ignore_index=True).sample(frac=1, random_state=SEED).reset_index(drop=True)
assert ((S4.label == 0).sum(), S4.label.sum()) == (31466, 20977), "S4 does not match Milestone 2/3"
halfA, halfB = train_test_split(val, test_size=0.5, random_state=SEED, stratify=val.label)
ls = lambda d: train_test_split(d, train_size=VAL_ROWS, random_state=SEED, stratify=d.label)[0].reset_index(drop=True)
valA, valB = ls(halfA), ls(halfB)
E = {k: np.load(EMB / f"marbert_{k}.npy").astype(np.float32) for k in ("S4", "valA", "valB", "test")}
assert len(E["S4"]) == len(S4) and len(E["test"]) == len(test)
print(f"S4 {len(S4):,} rows rebuilt; valA {len(valA):,}, valB {len(valB):,}, test {len(test):,}")

# ---------------------------------------------------------------- 2. new data
pairs = pd.read_csv(DATA / "pairs_all.csv")
osact = pd.read_csv(DATA / "osact5_new.csv")
# HAYAA relabels and the excluded row, published as row positions without text (scripts/export_hayaa_rows.py)
j8 = pd.read_csv(DATA / "hayaa_relabel_rows.csv").rename(columns={"action": "proposed"})
xr = pd.read_csv(DATA / "hayaa_exclude_rows.csv")
for d in (j8, xr):
    d["key"] = train.key.iloc[d.train_row].to_numpy()
    assert (d.key.map(lambda k: hashlib.md5(k.encode("utf-8")).hexdigest()) == d.key_md5).all(), "HAYAA rows differ"
excl = set(xr.key)
for d in (pairs, osact): d["t"] = d.text.map(prep)


def embed(texts, name):
    """Frozen MARBERTv2, mean of the last layer, padding excluded (as kindify_predict / the Colab notebook). Cached."""
    p = CACHE / "retraining" / f"marbert_{name}.npy"; p.parent.mkdir(exist_ok=True)
    if p.exists():
        a = np.load(p)
        if len(a) == len(texts): return a
    import torch
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained("UBC-NLP/MARBERTv2"); enc = AutoModel.from_pretrained("UBC-NLP/MARBERTv2").float().eval()
    out, t0 = [], time.time()
    with torch.no_grad():
        for i in range(0, len(texts), 32):
            e = tok(list(texts[i:i + 32]), return_tensors="pt", padding=True, truncation=True, max_length=128)
            h = enc(**e).last_hidden_state; m = e["attention_mask"].unsqueeze(-1).float()
            out.append(((h * m).sum(1) / m.sum(1).clamp(min=1)).numpy())
    a = np.vstack(out).astype(np.float32); np.save(p, a)
    print(f"  embedded {len(texts):,} texts ({name}) in {time.time() - t0:.0f}s")
    return a


# J8: relabel rows that are in S4; add the rest (with embeddings); drop the dropped and the excluded
lab = dict(zip(j8.key, j8.new_label))
drop = set(j8.key[j8.proposed == "drop from training"]) | excl
S4n = S4.copy(); En = E["S4"]
inS4 = S4n.key.isin(lab) & ~S4n.key.isin(drop)
S4n.loc[inS4, "label"] = S4n.loc[inS4, "key"].map(lab).astype(int)
keep = ~S4n.key.isin(drop).to_numpy()
S4n, En = S4n[keep].reset_index(drop=True), En[keep]
add = train[train.key.isin(lab) & ~train.key.isin(drop) & ~train.key.isin(set(S4.key))].drop_duplicates("key").copy()
add["label"] = add.key.map(lab).astype(int)
print(f"J8: {int(inS4.sum())} relabelled inside S4, {len(add)} added, {int((~keep).sum())} removed from S4")

P = {s: pairs[pairs.split == s].reset_index(drop=True) for s in ("train", "validation", "test")}
Ead, Eo = embed(add.t.tolist(), "j8_added"), embed(osact.t.tolist(), "osact5")
Ep = {s: embed(P[s].t.tolist(), f"pairs_{s}") for s in P}


def train_set(pair_times):
    parts = [(S4n[["t", "label"]], En), (add[["t", "label"]], Ead), (osact[["t", "label"]], Eo)]
    parts += [(P["train"][["t", "label"]], Ep["train"])] * pair_times
    return pd.concat([p for p, _ in parts], ignore_index=True), np.vstack([e for _, e in parts])


# ---------------------------------------------------------------- 3. fit and score
B = joblib.load(ROOT / "milestone3" / "kindify_m3" / "models" / "kindify_hybrid.joblib")
lr0 = B["models"]["LR"]


def fit(d, e):
    vw, vc = clone(B["word_vec"]).fit(d.t), clone(B["char_vec"]).fit(d.t)
    sc = StandardScaler().fit(e)
    feats = lambda t, x: sparse.hstack([vw.transform(t), vc.transform(t),
                                        sparse.csr_matrix(lr0["alpha"] * sc.transform(x) / np.sqrt(768))]).tocsr()
    t0 = time.time(); clf = clone(lr0["clf"]).fit(feats(d.t, e), d.label)
    print(f"  fitted on {len(d):,} rows in {time.time() - t0:.0f}s")

    def score(t, x, chunk=10000):
        # In chunks: one 100k-row hybrid matrix needs several GB and made this 8 GB laptop swap (log step 101).
        t = list(t)
        return np.concatenate([clf.predict_proba(feats(t[i:i + chunk], x[i:i + chunk]))[:, 1] for i in range(0, len(t), chunk)])
    return score


def evaluate(name, score, th_mode):
    s = {"valA": score(valA.t, E["valA"]), "valB": score(valB.t, E["valB"]), "test": score(test.t, E["test"]),
         **{f"p_{k}": score(P[k].t, Ep[k]) for k in ("validation", "test")}}
    if th_mode == "valA":
        th = best_threshold(valA.label, s["valA"])
    else:   # validation A plus the pairs' validation split
        th = best_threshold(np.r_[valA.label, P["validation"].label], np.r_[s["valA"], s["p_validation"]])
    pt, ps = P["test"], s["p_test"] >= th
    row = {"Model": name, "Threshold": th,
           "HAYAA test F1": f1_score(test.label, s["test"] >= th), "HAYAA test precision": precision_score(test.label, s["test"] >= th),
           "HAYAA test recall": recall_score(test.label, s["test"] >= th), "HAYAA val B F1": f1_score(valB.label, s["valB"] >= th),
           "Pairs test: Toxic caught": ps[pt.label == 1].mean(), "Pairs test: Safe called Toxic": ps[pt.label == 0].mean()}
    for cat in ("threat", "indirect"):
        m = pt.category == cat
        row[f"{cat}: Toxic caught"] = ps[m & (pt.label == 1)].mean(); row[f"{cat}: Safe called Toxic"] = ps[m & (pt.label == 0)].mean()
    print("  " + ", ".join(f"{k} {v:.3f}" for k, v in row.items() if k != "Model"))
    return row, s["test"]


rows = []
print("\n[M3 model refit on rebuilt S4] (must reproduce the saved M3 test scores)")
r, st = evaluate("M3 hybrid LR (before)", fit(S4[["t", "label"]], E["S4"]), "valA")
saved = np.load(CACHE / "f_scores" / "LR_R1+R2+R4 hybrid.npy")
diff = float(np.abs(st - saved).max()); print(f"  max |score - saved M3 score| = {diff:.2e}")
r["Note"] = f"refit reproduces M3 test scores (max diff {diff:.1e})"; rows.append(r)
for name, k in (("A: new data, pairs x1", 1), ("B: new data, pairs x5", 5)):
    print(f"\n[{name}]")
    d, e = train_set(k); print(f"  training rows {len(d):,} ({d.label.mean():.1%} Toxic)")
    r, _ = evaluate(name, fit(d, e), "valA+pairs"); r["Note"] = f"{len(d):,} training rows"; rows.append(r)

res = pd.DataFrame(rows)
res.to_csv(OUT, index=False, encoding="utf-8-sig")
print(f"\nsaved {OUT}")
print(res.drop(columns="Note").round(3).T.to_string())
