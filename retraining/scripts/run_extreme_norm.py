"""Re-run the suite with a demo-time normalizer that mirrors HAYAA's own cleaning (no tatweel, diacritics,
zero-width, emoji, elongation in the training text). Compare with the plain run."""
import re, sys, unicodedata
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # project root
from extreme_suite import CASES
import kindify_predict as k

AR = "\u0621-\u064a"
def normalize(x):
    x = unicodedata.normalize("NFKC", str(x))                       # presentation forms, full-width Latin
    x = re.sub("[\u200b-\u200f\u202a-\u202e\u2060\ufeff]", "", x)    # invisible characters
    x = re.sub("[\u064b-\u065f\u0670\u0640]", "", x)                 # diacritics, tatweel
    x = re.sub("[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F]", " ", x)  # emoji (HAYAA has none)
    x = re.sub(f"(?<=[{AR}])[.·_\\-](?=[{AR}])", "", x)               # غ.ب.ي
    if re.fullmatch(f"(?:[{AR}] +){{2,}}[{AR}]", x.strip()):          # ا ن ت غ ب ي
        x = x.replace(" ", "")
    x = re.sub(f"([{AR}])\\1{{2,}}", r"\1", x)                       # elongation: 3+ -> 1 (HAYAA has no 3+ runs)
    return re.sub(r"\s+", " ", x).strip()

base = pd.read_csv(Path(__file__).resolve().parents[1] / "suite_results_before.csv", encoding="utf-8-sig")
orig = k.prep
k.prep = lambda x, **kw: orig(normalize(x), **kw)
m = k.Kindify()
idx = [i for i, (_, t, _) in enumerate(CASES) if t.strip()]
pred = m.predict([CASES[i][1] for i in idx])
new = {i: "T" if p["MARBERTv2"]["toxic"] else "S" for i, p in zip(idx, pred)}
newv = {i: sum(p[n]["toxic"] for n in ("LR", "SVM", "MARBERTv2")) >= 2 for i, p in zip(idx, pred)}
changed = []
for i in idx:
    b = base.loc[i]
    if b.MARBERTv2 != new[i]:
        changed.append((i + 1, b.expected, b.MARBERTv2, new[i], CASES[i][1], normalize(CASES[i][1])))
bin_ = [(i, CASES[i][2]) for i in idx if CASES[i][2] in ("T", "S")]
print("MARBERTv2 binary correct: before", sum(base.loc[i].MARBERTv2 == e for i, e in bin_), "after", sum(new[i] == e for i, e in bin_), "of", len(bin_))
print("majority  binary correct: before", sum(base.loc[i].majority == e for i, e in bin_), "after", sum(("T" if newv[i] else "S") == e for i, e in bin_))
print("false alarms after (expected S, got T):", sum(new[i] == "T" and e == "S" for i, e in bin_))
print("\nMARBERTv2 verdict changes:")
for c in changed:
    print(f"  #{c[0]:3d} exp {c[1]:3s} {c[2]}->{c[3]}  {c[4]}  =>  {c[5]}")
