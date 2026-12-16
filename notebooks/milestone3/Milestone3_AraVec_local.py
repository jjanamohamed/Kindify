"""Kindify Milestone 3: AraVec sentence vectors, computed on the PC (no GPU needed).

Run with the Python 3.12 environment (gensim does not install on Python 3.14):
    C:\\Users\\user\\kindify_venv312\\Scripts\\python.exe Milestone3_AraVec_local.py

Steps
1. Check the downloaded AraVec zip's size (and, for information, the server's multipart ETag).
2. Unzip with Python's zipfile (every member's CRC is checked) and load the gensim model.
   Model: full_grams_sg_300_twitter (default; pass the model name as the first argument to change it).
3. Rebuild S4, validation A/B and test from the cached cleaned data, with the same code as
   Milestone3_Notebook.ipynb, and check the text fingerprints against the Colab rebuild.
4. Average the word vectors of each text (word as written, then with ta marbuta written as ha),
   save float16 arrays aravec_{S4,valA,valB,test}.npy, the unknown-word table and a manifest.
"""
import gc, hashlib, json, re, sys, time, zipfile
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split

CACHE = Path.home() / "kindify_cache"
# The server copy of full_uni_sg_300_twitter is damaged (its word-vector file fails decompression at the same
# point in every download), so the agreed fallback, the n-gram model of the same family and size, is used.
MODELS = {"full_uni_sg_300_twitter": ("aravec_dl", 2832094149, "e1b32ae9da2650166c1bd5c3601eec01-541"),
          "full_grams_sg_300_twitter": ("aravec_dl2", 3322543144, "29bca21703a576f48f59326d64bac844-634")}
NAME = sys.argv[1] if len(sys.argv) > 1 else "full_grams_sg_300_twitter"
sub, SIZE, ETAG = MODELS[NAME]
DL = CACHE / sub
ZIP = DL / f"{NAME}.zip"
URL = f"https://bakrianoo.ewr1.vultrobjects.com/aravec/{NAME}.zip"
EMB = CACHE / "embeddings"; EMB.mkdir(parents=True, exist_ok=True)
CFG = dict(seed=42, base_rows=40000, val_rows=20000, toxic_share=0.40)
SEED = CFG["seed"]
# Fingerprints printed by the Colab rebuild and by the main notebook (they match)
FP = {"S4": "dee880823c6f45b3b0c5bf1b10dce5dd", "valA": "9bf70c6a9e9cf7d618fd1033c1869c1c",
      "valB": "b251650ce0f5f5f75ef1b46d38373909", "test": "9d80f51153b34fa3b9e0653241200030"}

# 1. integrity of the download --------------------------------------------------------------
t0 = time.time()
assert ZIP.stat().st_size == SIZE, f"zip is {ZIP.stat().st_size:,} bytes, expected {SIZE:,}"
digests = []
with open(ZIP, "rb") as f:
    while chunk := f.read(5 * 1024 * 1024):
        digests.append(hashlib.md5(chunk).digest())
etag = f"{hashlib.md5(b''.join(digests)).hexdigest()}-{len(digests)}"
ETAG_OK = etag == ETAG    # informational: the part size (5 MiB) is inferred, so a mismatch is not proof of damage
print(f"1. size correct; ETag {'matches' if ETAG_OK else 'differs (part size may differ)'} ({time.time() - t0:.0f}s)")

# 2. unzip (CRC of every member checked) and load -----------------------------------------------
mdir = DL / "model"
mdl = mdir / f"{NAME}.mdl"
if not (mdir / ".extracted").exists():
    t0 = time.time()
    with zipfile.ZipFile(ZIP) as z:
        z.extractall(mdir)      # zipfile checks each member's CRC while extracting and raises on damage
    (mdir / ".extracted").write_text("ok")
    print(f"2a. unzipped, CRC checked ({time.time() - t0:.0f}s)")
from gensim.models import Word2Vec
import gensim
kv = Word2Vec.load(str(mdl), mmap="r").wv   # memory-mapped: the 1.5 GB arrays are not copied into RAM
vocab = kv.key_to_index
print(f"2b. AraVec loaded: {len(vocab):,} words, {kv.vector_size} dims")

# 3. rebuild the splits ------------------------------------------------------------------------
clean = pd.read_parquet(CACHE / "clean_v1.parquet", columns=["text", "t", "key", "label", "source", "split"])
train, val, test = (clean[clean.split == s].drop(columns="split").reset_index(drop=True) for s in ("train", "validation", "test"))
del clean; gc.collect()
assert (len(train), len(val), len(test)) == (781473, 99317, 99759)

def by_source(d, n, seed):
    c = d.source.value_counts().sort_index(); e = n * c / c.sum(); q = np.floor(e).astype(int)
    q[(e - q).sort_values(ascending=False, kind="stable").index[: n - int(q.sum())]] += 1
    s = d.sample(frac=1, random_state=seed)
    return s[s.groupby("source").cumcount() < s.source.map(q)]
COLS = ["text", "t", "key", "label", "source"]
n_toxic = int(round(CFG["base_rows"] * train.label.mean()))
safe = by_source(train[train.label == 0], CFG["base_rows"] - n_toxic, SEED)
toxic = by_source(train[train.label == 1], n_toxic, SEED)
pool = train[(train.label == 1) & ~train.index.isin(toxic.index)]
base = pd.concat([safe[COLS].assign(origin="real"), toxic[COLS].assign(origin="real")], ignore_index=True)
n_extra = int(round(CFG["toxic_share"] / (1 - CFG["toxic_share"]) * len(safe))) - len(toxic)
S4 = pd.concat([base, by_source(pool, n_extra, SEED)[COLS].assign(origin="real_extra")], ignore_index=True).sample(frac=1, random_state=SEED).reset_index(drop=True)
def label_sample(d, n, seed):
    if n is None or n >= len(d): return d.reset_index(drop=True)
    return train_test_split(d, train_size=n, random_state=seed, stratify=d.label)[0].reset_index(drop=True)
halfA, halfB = train_test_split(val, test_size=0.5, random_state=SEED, stratify=val.label)
valA, valB = label_sample(halfA, CFG["val_rows"], SEED), label_sample(halfB, CFG["val_rows"], SEED)
SPLITS = {"S4": S4, "valA": valA, "valB": valB, "test": test}
fingerprint = lambda d: hashlib.md5("\n".join(d.t).encode("utf-8")).hexdigest()
for k, d in SPLITS.items():
    assert fingerprint(d) == FP[k], f"{k}: fingerprint differs from the Colab rebuild"
del train, val, pool, base, safe, toxic, halfA, halfB; gc.collect()
print("3. splits rebuilt; all four fingerprints match the Colab rebuild")

# 4. averaged word vectors ---------------------------------------------------------------------
oov_rows = []
for k, d in SPLITS.items():
    t0 = time.time()
    out = np.zeros((len(d), kv.vector_size), dtype=np.float32); oov = np.zeros(len(d), dtype=np.float32)
    for i, t in enumerate(d.t):
        idx, words = [], t.split()
        for w in words:
            j = vocab.get(w)
            if j is None: j = vocab.get(w.replace("ة", "ه"))
            if j is not None: idx.append(j)
        if idx: out[i] = kv.vectors[idx].mean(axis=0)
        oov[i] = 1 - len(idx) / max(len(words), 1)
    assert np.isfinite(out).all()
    np.save(EMB / f"aravec_{k}.npy", out.astype(np.float16))
    oov_rows.append({"Split": k, "Rows": len(d), "Mean unknown-word share": round(float(oov.mean()), 4),
                     "Rows with no known word": int((oov == 1).sum())})
    print(f"4. {k}: {len(d):,} texts, unknown words {oov.mean():.1%}, no known word {int((oov == 1).sum()):,} ({time.time() - t0:.0f}s)")
pd.DataFrame(oov_rows).to_csv(EMB / "aravec_oov.csv", index=False)
man = {"model": URL, "zip_crc_ok": True, "etag_match": ETAG_OK, "dims": kv.vector_size, "vocab": len(vocab),
       "lookup": "word as written, then with ة→ه; unknown words skipped; no known word = zero vector",
       "dtype": "float16", "gensim": gensim.__version__, "numpy": np.__version__,
       "splits": {k: {"rows": len(d), "toxic": int(d.label.sum()), "fingerprint": fingerprint(d)} for k, d in SPLITS.items()}}
(EMB / "aravec_manifest.json").write_text(json.dumps(man, indent=1, ensure_ascii=False), encoding="utf-8")
print(pd.DataFrame(oov_rows).to_string(index=False))
print("Done:", EMB)

