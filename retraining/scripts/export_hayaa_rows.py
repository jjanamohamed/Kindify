"""Publish the HAYAA relabels and the excluded row without their text.

j8_relabel.csv and hayaa_exclude.csv hold HAYAA sentences, so they stay local. This script writes text-free copies
that the training scripts read instead:
- data/hayaa_relabel_rows.csv: train_row, key_md5, action, new_label, reason
- data/hayaa_exclude_rows.csv: train_row, key_md5, reason
train_row is the row's position in the train split of clean_v1.parquet (built by the Milestone 2 notebook from the
public HAYAA dataset), counted from 0 after `clean[clean.split == "train"].reset_index(drop=True)`.
key_md5 is the MD5 of the row's near-duplicate key, so the training scripts can check that they found the same row.
Single Arabic words quoted in a reason are removed, so no HAYAA text is published.
"""
import hashlib, re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "retraining" / "data"
clean = pd.read_parquet(Path.home() / "kindify_cache" / "clean_v1.parquet", columns=["key", "split"])
train = clean[clean.split == "train"].reset_index(drop=True)
pos = {k: i for i, k in reversed(list(enumerate(train.key)))}   # first position of each key
md5 = lambda k: hashlib.md5(k.encode("utf-8")).hexdigest()
no_ar = lambda r: re.sub(r"\s*\([^)]*[ء-ي][^)]*\)", "", str(r)).strip()

j8 = pd.read_csv(DATA / "j8_relabel.csv")
ex = pd.read_csv(DATA / "hayaa_exclude.csv")
for name, d in (("j8_relabel", j8), ("hayaa_exclude", ex)):
    n = d.key.map(lambda k: int((train.key == k).sum()))
    assert (n == 1).all(), f"{name}: every key must match exactly one HAYAA train row"

out = pd.DataFrame({"train_row": j8.key.map(pos), "key_md5": j8.key.map(md5), "action": j8.proposed,
                    "new_label": j8.new_label.astype("Int64"), "reason": j8.reason.map(no_ar)})
out.to_csv(DATA / "hayaa_relabel_rows.csv", index=False)
exo = pd.DataFrame({"train_row": ex.key.map(pos), "key_md5": ex.key.map(md5),
                    "reason": "same text as a Toxic sentence in the pairs test split (pair 157); "
                              "excluded so the held-out test has no opposite-label copy in training"})
exo.to_csv(DATA / "hayaa_exclude_rows.csv", index=False)
assert not any(re.search("[ء-ي]", s) for f in (out, exo) for s in f.to_numpy().ravel().astype(str)), "Arabic text left"
print(f"wrote {len(out)} relabel rows ({out.action.value_counts().to_dict()}) and {len(exo)} excluded row")
