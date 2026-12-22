"""J9/J10 groundwork: how much of each candidate dataset is already in HAYAA (M2 near-duplicate key)."""
import re, os
import pandas as pd
from huggingface_hub import hf_hub_download

def dup_key(x):                      # copied from Milestone3_Notebook.ipynb
    x = re.sub(r"http\S+|@\w+", "", x)
    x = re.sub("[ً-ْٰـ]", "", x)
    x = re.sub("[أإآٱ]", "ا", x).replace("ى", "ي").replace("ة", "ه")
    x = re.sub(r"[^\w]|_", "", x)
    return re.sub(r"(.)\1+", r"\1", x)

h = pd.read_parquet(os.path.expanduser("~/kindify_cache/clean_v1.parquet"), columns=["key", "split", "source"])
keys = {s: set(h.key[h.split == s]) - {""} for s in ("train", "validation", "test")}
allk = set().union(*keys.values())
print("HAYAA sources containing 'YouTube'/'OSACT'/'Mubarak':",
      sorted(s for s in h.source.unique() if re.search("you|osact|mubarak|alakrot|emoji", s, re.I)))

EMO = "[\U0001F000-\U0001FAFF☀-➿]"
cands = {}
a = pd.read_parquet(hf_hub_download("arbml/offensive_language_arabic", "data/train-00000-of-00001.parquet", repo_type="dataset"))
cands["Alakrot YouTube"] = pd.DataFrame({"text": a.commentText.astype(str), "label": (a.Label == "P").astype(int)})
o = pd.concat([pd.read_parquet(hf_hub_download("arbml/osact5_hatespeech", f"data/{f}-00000-of-00001.parquet", repo_type="dataset"))
               for f in ("train", "validation")])
cands["OSACT5 (Mubarak 2022)"] = pd.DataFrame({"text": o.tweet.astype(str), "label": (o.off == "OFF").astype(int),
                                               "vio": (o.vio == "VIO").astype(int)})
for name, d in cands.items():
    d = d[d.text.str.strip().ne("") & d.text.ne("nan")].copy()
    d["key"] = d.text.map(dup_key)
    d = d[d.key.ne("")]
    print(f"\n== {name}: {len(d):,} rows, {d.label.mean():.0%} offensive, emoji in {d.text.str.contains(EMO).mean():.0%}")
    for s, k in keys.items():
        print(f"   in HAYAA {s:10s}: {d.key.isin(k).mean():.1%}")
    new = d[~d.key.isin(allk)]
    print(f"   NOT in HAYAA at all: {len(new):,} rows ({len(new)/len(d):.0%}), {new.label.mean():.0%} offensive")
    if "vio" in d: print(f"   violence-labelled rows: {d.vio.sum()} (new: {new.vio.sum()})")
    if (d.key.isin(allk)).any():
        emo_in = d[d.key.isin(allk)].text.str.contains(EMO).mean()
        print(f"   of the overlapping rows, {emo_in:.0%} have emojis in the original (stripped in HAYAA)")
