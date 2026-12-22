"""Is HAYAA already free of tatweel/diacritics/zero-width/presentation forms/elongation?
If yes, removing them at demo time only makes demo input look like training input."""
import re, sys, unicodedata
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # project root

d = pd.read_parquet(Path.home() / "kindify_cache" / "clean_v1.parquet", columns=["text", "split"])
t = d[d.split == "train"].text
pats = {"tatweel ـ": "\u0640", "diacritics": "[\u064b-\u065f\u0670]", "zero-width": "[\u200b-\u200f\u202a-\u202e\u2060\ufeff]",
        "presentation forms": "[\ufb50-\ufdff\ufe70-\ufeff]", "full-width Latin": "[\uff01-\uff5e]",
        "Arabic letter x3+ (not ه)": r"([\u0621-\u0647\u0648-\u064a])\1\1", "ه x3+ (laughter)": "ههه",
        "Latin letters": "[A-Za-z]", "emoji": "[\U0001F000-\U0001FAFF\u2600-\u27BF]"}
print(f"train rows: {len(t):,}")
for k, p in pats.items():
    print(f"  {k:28s} {t.str.contains(p, regex=True).mean():7.3%}")
