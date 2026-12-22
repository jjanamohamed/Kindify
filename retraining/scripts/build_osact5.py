"""J9/J10: OSACT5 emoji tweets (Mubarak et al. 2022) that HAYAA does not already contain, emojis kept.

- Rows whose M2 near-duplicate key matches ANY HAYAA split are removed (HAYAA has them with emojis stripped;
  keeping them could leak validation/test texts into training).
- Rows close to an Extreme Testing Suite sentence are removed.
- Label: OFF -> 1 (Toxic), NOT_OFF -> 0.
- Format matched to HAYAA: <LF>, RT, @USER and URL placeholders and the truncation "…" are removed; emojis kept.
Output: retraining/data/osact5_new.csv
"""
import os
import re
import sys
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from build_pairs import grams, jac  # noqa: E402  (same normalization as the pairs)
from extreme_suite import CASES      # noqa: E402


def dup_key(x):                       # copied from milestone3/Milestone3_Notebook.ipynb
    x = re.sub(r"http\S+|@\w+", "", x)
    x = re.sub("[ً-ْٰـ]", "", x)
    x = re.sub("[أإآٱ]", "ا", x).replace("ى", "ي").replace("ة", "ه")
    x = re.sub(r"[^\w]|_", "", x)
    return re.sub(r"(.)\1+", r"\1", x)


o = pd.concat([pd.read_parquet(hf_hub_download("arbml/osact5_hatespeech", f"data/{s}-00000-of-00001.parquet",
                                               repo_type="dataset")) for s in ("train", "validation")])
d = pd.DataFrame({"text": o.tweet.astype(str), "label": (o.off == "OFF").astype(int),
                  "violence": (o.vio == "VIO").astype(int)})
d["key"] = d.text.map(dup_key)
d = d[d.key.ne("")].drop_duplicates("key")
print(f"OSACT5 rows: {len(d):,}")

h = pd.read_parquet(os.path.expanduser("~/kindify_cache/clean_v1.parquet"), columns=["key"])
hk = set(h.key) - {""}
d = d[~d.key.isin(hk)]
print(f"not in any HAYAA split: {len(d):,} ({d.label.mean():.0%} offensive)")

sg = [grams(t) for _, t, _ in CASES if str(t).strip()]
sim = d.text.map(lambda t: max(jac(grams(t), g) for g in sg))
d = d[sim < 0.35]
print(f"after removing rows close to the suite: {len(d):,}")

# Match HAYAA's format (no mentions, links, RT markers or line breaks); emojis are kept (J10b).
# Without this, tokens like URL/<LF> (absent from HAYAA) could become shortcuts for the 39%-offensive OSACT5 rows.
d["text"] = (d.text.str.replace("<LF>", " ", regex=False)
             .str.replace(r"^\s*RT\b", " ", regex=True)
             .str.replace(r"@?\bUSER\b:?|URL", " ", regex=True)
             .str.replace(r"…\s*$", " ", regex=True)
             .str.replace(r"\s+", " ", regex=True).str.strip())
d = d[d.text.str.contains(r"[\u0600-\u06FF]")].drop_duplicates("text")   # needs some Arabic text left
print(f"after format cleaning: {len(d):,}")
d[["text", "label", "violence"]].to_csv(HERE.parent / "data" / "osact5_new.csv", index=False, encoding="utf-8-sig")
print(f"saved: {len(d):,} rows, {d.label.mean():.0%} offensive, {d.violence.sum()} violence-labelled")
