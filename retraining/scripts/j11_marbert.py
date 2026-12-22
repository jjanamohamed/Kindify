"""J11: continue training the Milestone 3 MARBERTv2 model (marbert_S4) with the new data, on a Colab GPU.

Steps
1. Rebuild S4, validation A/B and HAYAA test exactly as Milestone 3 (same code as j11a_lr.py), and check them
   against the Milestone 3 fingerprints.
2. Training set (plan J11, log step 103):
   - 40,000 rows of S4 (stratified, seed 42), so the model keeps what it learned from HAYAA;
   - the J8 relabels (hayaa_relabel_rows.csv: 60 Toxic, 29 Safe, 1 dropped) applied; J8 rows not in S4 added, x5;
   - the HAYAA row in hayaa_exclude_rows.csv removed;
   - the corrected pairs' train split (692 texts), x5 (after the 2026-12-22 pair-split audit);
   - the 4,929 OSACT5 emoji tweets, once (already large; x5 would outweigh the HAYAA rows).
3. Start from marbert_S4 (not from plain MARBERTv2). Learning rate 1e-5 (half of Milestone 2's 2e-5, because the
   model is already trained), 2 epochs, 10% warmup, batch 32, max length 128, fp16, clipping 1.0, seed 42.
4. Selection, fixed before the run: after each epoch, score validation A plus the pairs' validation split; keep the
   epoch with the higher best-F1 on that combined set, and use its best-F1 threshold. The pairs' test split, valB and
   HAYAA test are only scored for the record. The 140-case suite is not used (kept for J12).
5. Goals (plan J-B): pairs test Toxic caught >= ~80%; Safe look-alikes called Toxic <= 10%; HAYAA test F1 drops by
   no more than 0.01 (marbert_S4: 0.7645).

Folders come from KINDIFY_ROOT, KINDIFY_CACHE and KINDIFY_OUT (set by J11_Colab.ipynb).
KINDIFY_TEST=1 runs a tiny CPU smoke test (64 rows per set, 1 epoch).
"""
import gc, hashlib, json, os, random, re, time, warnings
from pathlib import Path

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, precision_score, recall_score
from sklearn.model_selection import train_test_split

ROOT = Path(os.environ.get("KINDIFY_ROOT", Path(__file__).resolve().parents[2]))
CACHE = Path(os.environ.get("KINDIFY_CACHE", Path.home() / "kindify_cache"))
OUT = Path(os.environ.get("KINDIFY_OUT", ROOT / "retraining" / "j11_out"))
DATA = ROOT / "retraining" / "data"
START = CACHE / "marbert_S4"
MD = OUT / "marbert_j11"
TEST = os.environ.get("KINDIFY_TEST") == "1"
CFG = dict(seed=42, keep_rows=40000, pairs_times=5, j8_times=5, osact_times=1,
           lr=1e-5, weight_decay=0.01, batch=32, epochs=1 if TEST else 2, warmup=0.1, max_length=128)
SEED = CFG["seed"]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
HAS_GPU = DEVICE == "cuda"
if not HAS_GPU and not TEST:
    raise RuntimeError("No GPU. In Colab: Runtime > Change runtime type > T4 GPU, then Runtime > Run all.")
if os.environ.get("KINDIFY_HAYAA_AUDIT_APPROVED") != "1":
    raise RuntimeError("Retraining blocked: verify the exact HAYAA snapshot and all 90 saved row decisions against source text first; then set KINDIFY_HAYAA_AUDIT_APPROVED=1.")
OUT.mkdir(parents=True, exist_ok=True)


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if HAS_GPU: torch.cuda.manual_seed_all(s)


def prep(x, ya=True, alef=True):
    x = str(x)
    if alef: x = re.sub("[أإآٱ]", "ا", x)
    if ya: x = x.replace("ى", "ي")
    return re.sub(r"\s+", " ", x).strip()


def best_threshold(y, s):
    p, r, t = precision_recall_curve(y, s)
    f = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-12)
    i = int(np.argmax(f)); return float(t[i]), float(f[i])


# ---------------------------------------------------------------- 1. HAYAA sets, as in Milestone 3
t0 = time.time()
clean = pd.read_parquet(CACHE / "clean_v1.parquet")
train, val, test = (clean[clean.split == s].drop(columns="split").reset_index(drop=True) for s in ("train", "validation", "test"))
del clean


def by_source(d, n, seed):
    c = d.source.value_counts().sort_index(); e = n * c / c.sum(); q = np.floor(e).astype(int)
    q[(e - q).sort_values(ascending=False, kind="stable").index[: n - int(q.sum())]] += 1
    s = d.sample(frac=1, random_state=seed)
    return s[s.groupby("source").cumcount() < s.source.map(q)]


COLS = ["text", "t", "key", "label", "source"]
n_toxic = int(round(40000 * train.label.mean()))
safe = by_source(train[train.label == 0], 40000 - n_toxic, SEED)
toxic = by_source(train[train.label == 1], n_toxic, SEED)
pool = train[(train.label == 1) & ~train.index.isin(toxic.index)]
base = pd.concat([safe[COLS], toxic[COLS]], ignore_index=True)
extra = by_source(pool, int(round(0.4 / 0.6 * len(safe))) - len(toxic), SEED)[COLS]
S4 = pd.concat([base, extra], ignore_index=True).sample(frac=1, random_state=SEED).reset_index(drop=True)
halfA, halfB = train_test_split(val, test_size=0.5, random_state=SEED, stratify=val.label)
ls = lambda d: train_test_split(d, train_size=20000, random_state=SEED, stratify=d.label)[0].reset_index(drop=True)
valA, valB = ls(halfA), ls(halfB)
FP = {"S4": "dee880823c6f45b3b0c5bf1b10dce5dd", "valA": "9bf70c6a9e9cf7d618fd1033c1869c1c",
      "valB": "b251650ce0f5f5f75ef1b46d38373909", "test": "9d80f51153b34fa3b9e0653241200030"}
for k, d in {"S4": S4, "valA": valA, "valB": valB, "test": test}.items():
    assert hashlib.md5("\n".join(d.t).encode("utf-8")).hexdigest() == FP[k], f"{k} differs from Milestone 3"
print(f"HAYAA sets match Milestone 3: S4 {len(S4):,}, valA {len(valA):,}, valB {len(valB):,}, test {len(test):,}")

# ---------------------------------------------------------------- 2. training set
pairs, osact = pd.read_csv(DATA / "pairs_all.csv"), pd.read_csv(DATA / "osact5_new.csv")
assert len(pairs) == 988 and pairs.pair_id.nunique() == 494, "Expected audited 494-pair CSV"
pair_labels = pairs.groupby("pair_id").label.agg(["count", "sum"])
assert ((pair_labels["count"] == 2) & (pair_labels["sum"] == 1)).all(), "Every pair must contain one Toxic and one Safe row"
assert pairs.groupby("pair_id").split.nunique().max() == 1, "A pair crosses split boundaries"
assert pairs.groupby("pair_id").group.nunique().max() == 1, "A pair has inconsistent group IDs"
assert pairs.groupby("pair_id").split.first().value_counts().to_dict() == {"train": 346, "validation": 74, "test": 74}, "Unexpected audited split counts"
expected_corrections = {
    (460, 1): "الموظف ده حيوان ومش متربي", (460, 0): "الدليفري اتأخر والموظف رد بطريقة وحشة",
    (461, 1): "اللي بيبيعوا المنتج ده نصابين ولاد ستين كلب", (461, 0): "المنتج وصل مكسور ومحدش رد عليا",
}
for (pid, label), text in expected_corrections.items():
    rows = pairs[(pairs.pair_id == pid) & (pairs.label == label)]
    assert len(rows) == 1 and rows.iloc[0].text == text, f"Audited pair correction missing: {pid}/{label}"
near_pair = pairs[pairs.pair_id.isin([96, 480])]
assert set(near_pair.split) == {"test"} and near_pair.group.nunique() == 1, "Pairs 96 and 480 must remain grouped in test"
# HAYAA relabels and the excluded row, published as row positions without text (scripts/export_hayaa_rows.py)
j8 = pd.read_csv(DATA / "hayaa_relabel_rows.csv").rename(columns={"action": "proposed"})
xr = pd.read_csv(DATA / "hayaa_exclude_rows.csv")
for d in (j8, xr):
    d["key"] = train.key.iloc[d.train_row].to_numpy()
    assert (d.key.map(lambda k: hashlib.md5(k.encode("utf-8")).hexdigest()) == d.key_md5).all(), "HAYAA rows differ"
excl = set(xr.key)
for d in (pairs, osact): d["t"] = d.text.map(prep)
P = {s: pairs[pairs.split == s].reset_index(drop=True) for s in ("train", "validation", "test")}

lab = dict(zip(j8.key, j8.new_label))
drop = set(j8.key[j8.proposed == "drop from training"]) | excl
S4n = S4[~S4.key.isin(drop)].copy()
inS4 = S4n.key.isin(lab)
S4n.loc[inS4, "label"] = S4n.loc[inS4, "key"].map(lab).astype(int)
# Keep every J8 row that is in S4, plus a stratified sample of the rest, 40,000 in all.
rest = S4n[~inS4]
keep = pd.concat([S4n[inS4], train_test_split(rest, train_size=CFG["keep_rows"] - int(inS4.sum()), random_state=SEED,
                                              stratify=rest.label)[0]])
add = train[train.key.isin(lab) & ~train.key.isin(drop) & ~train.key.isin(set(S4.key))].drop_duplicates("key").copy()
add["label"] = add.key.map(lab).astype(int)
parts = [keep[["t", "label"]]] + [add[["t", "label"]]] * CFG["j8_times"] + [osact[["t", "label"]]] * CFG["osact_times"] \
        + [P["train"][["t", "label"]]] * CFG["pairs_times"]
TR = pd.concat(parts, ignore_index=True).sample(frac=1, random_state=SEED).reset_index(drop=True)
print(f"training set {len(TR):,} rows ({TR.label.mean():.1%} Toxic): HAYAA {len(keep):,} (J8 relabelled {int(inS4.sum())}), "
      f"J8 added {len(add)} x{CFG['j8_times']}, OSACT5 {len(osact):,} x{CFG['osact_times']}, pairs {len(P['train'])} x{CFG['pairs_times']}")
if TEST:
    TR, valA, valB, test = (d.head(64) for d in (TR, valA, valB, test))
    P = {k: v.head(16) for k, v in P.items()}
print(f"data ready ({time.time() - t0:.0f}s)")

# ---------------------------------------------------------------- 3. continue training
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup


def predict(net, tok, texts):
    texts = list(texts); order = np.argsort([len(t) for t in texts], kind="stable"); out = np.zeros(len(texts)); net.eval()
    for b in range(0, len(order), 128):
        idx = order[b:b + 128]
        enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True, truncation=True, max_length=CFG["max_length"]).to(DEVICE)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=HAS_GPU):
            lg = net(**enc).logits
        out[idx] = torch.softmax(lg.float(), -1)[:, 1].cpu().numpy()
    return out


def score_all(net, tok):
    return {"valA": predict(net, tok, valA.t), "valB": predict(net, tok, valB.t), "test": predict(net, tok, test.t),
            "p_validation": predict(net, tok, P["validation"].t), "p_test": predict(net, tok, P["test"].t)}


SEL_Y = np.r_[valA.label, P["validation"].label]
tok = AutoTokenizer.from_pretrained(START)
INFO = MD / "kindify_threshold.json"
if (MD / "config.json").exists() and INFO.exists():
    print("J11 model already saved; skipping training.")
else:
    t0 = time.time(); set_seed(SEED)
    net = AutoModelForSequenceClassification.from_pretrained(START).float().to(DEVICE)
    texts, labels = TR.t.tolist(), torch.tensor(TR.label.to_numpy())
    bs = CFG["batch"]; steps = CFG["epochs"] * int(np.ceil(len(texts) / bs))
    opt = torch.optim.AdamW(net.parameters(), lr=CFG["lr"], weight_decay=CFG["weight_decay"])
    sch = get_linear_schedule_with_warmup(opt, int(CFG["warmup"] * steps), steps)
    scaler = torch.amp.GradScaler("cuda", enabled=HAS_GPU); rng = np.random.default_rng(SEED); best = None; hist = []
    for ep in range(CFG["epochs"]):
        net.train(); perm = rng.permutation(len(texts)); tot = 0.0
        for n, b in enumerate(range(0, len(perm), bs)):
            idx = perm[b:b + bs]
            enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True, truncation=True, max_length=CFG["max_length"]).to(DEVICE)
            with torch.autocast("cuda", dtype=torch.float16, enabled=HAS_GPU):
                loss = net(**enc, labels=labels[idx].to(DEVICE)).loss
            if not torch.isfinite(loss): raise RuntimeError("loss is not finite")
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); scaler.step(opt); scaler.update(); sch.step()
            tot += loss.item() * len(idx)
            if n % 200 == 0: print(f"  epoch {ep + 1}: {min(b + bs, len(perm)):,}/{len(perm):,} rows, {(time.time() - t0) / 60:.1f} min")
        sel = np.r_[predict(net, tok, valA.t), predict(net, tok, P["validation"].t)]
        th, f = best_threshold(SEL_Y, sel)
        hist.append({"epoch": ep + 1, "train_loss": tot / len(texts), "sel_F1": f, "sel_threshold": th})
        print(f"epoch {ep + 1}: train loss {tot / len(texts):.4f}, best F1 on valA+pairs val {f:.4f} at {th:.4f}, {(time.time() - t0) / 60:.1f} min")
        if best is None or f > best[0]:
            best = (f, ep + 1, th, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()})
    net.load_state_dict(best[3]); MD.mkdir(parents=True, exist_ok=True)
    net.half().save_pretrained(MD); tok.save_pretrained(MD)
    import transformers
    INFO.write_text(json.dumps({"threshold": best[2], "best_epoch": best[1], "sel_F1": best[0], "history": hist,
                                "settings": CFG, "test_mode": TEST, "started_from": "marbert_S4",
                                "versions": {"torch": torch.__version__, "transformers": transformers.__version__}}, indent=1),
                    encoding="utf-8")
    print(f"saved {MD} ({(time.time() - t0) / 60:.1f} min)")
    del net, opt, best; gc.collect()
    if HAS_GPU: torch.cuda.empty_cache()

# ---------------------------------------------------------------- 4. before vs after
rows, PT = [], P["test"]
for name, folder, th_mode in (("MARBERTv2 S4 (before)", START, "own"), ("J11: continued training", MD, "own")):
    net = AutoModelForSequenceClassification.from_pretrained(folder).float().to(DEVICE)
    s = score_all(net, tok); del net; gc.collect()
    th = json.loads((folder / "kindify_threshold.json").read_text(encoding="utf-8"))["threshold"]
    ps = s["p_test"] >= th
    row = {"Model": name, "Threshold": th,
           "HAYAA test F1": f1_score(test.label, s["test"] >= th), "HAYAA test precision": precision_score(test.label, s["test"] >= th),
           "HAYAA test recall": recall_score(test.label, s["test"] >= th), "HAYAA test PR-AUC": average_precision_score(test.label, s["test"]),
           "HAYAA val B F1": f1_score(valB.label, s["valB"] >= th),
           "Pairs test: Toxic caught": ps[PT.label == 1].mean(), "Pairs test: Safe called Toxic": ps[PT.label == 0].mean()}
    for cat in ("threat", "indirect"):
        m = PT.category == cat
        row[f"{cat}: Toxic caught"] = ps[m & (PT.label == 1)].mean(); row[f"{cat}: Safe called Toxic"] = ps[m & (PT.label == 0)].mean()
    rows.append(row)
    tag = "before" if folder == START else "after"
    np.save(OUT / f"hayaa_test_scores_{tag}.npy", s["test"])
    PT[f"score_{tag}"] = s["p_test"]; PT[f"toxic_{tag}"] = ps.astype(int)
    print(f"[{name}] " + ", ".join(f"{k} {v:.3f}" for k, v in row.items() if k != "Model"))

res = pd.DataFrame(rows)
res.to_csv(OUT / "j11_results.csv", index=False, encoding="utf-8-sig")
PT[["pair_id", "category", "dialect", "label", "text", "score_before", "toxic_before", "score_after", "toxic_after"]] \
    .to_csv(OUT / "j11_pairs_test.csv", index=False, encoding="utf-8-sig")
print(f"\nsaved to {OUT}")
print(res.round(3).set_index("Model").T.to_string())
