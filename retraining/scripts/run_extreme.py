"""Run our Kindify models (kindify_predict.py, unchanged) on the Extreme Testing Suite."""
import sys, collections
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # project root
from extreme_suite import CASES
import kindify_predict as k

m = k.Kindify()
idx = [i for i, (_, t, _) in enumerate(CASES) if t.strip()]          # our app refuses empty input
pred = m.predict([CASES[i][1] for i in idx])
rows = []
for n, (sec, t, e) in enumerate(CASES, 1):
    r = {"#": n, "section": sec, "input": t.encode("unicode_escape").decode() if "\u200b" in t else t, "expected": e}
    if n - 1 in idx:
        p = pred[idx.index(n - 1)]
        for name in ("LR", "SVM", "MARBERTv2"):
            r[name] = "T" if p[name]["toxic"] else "S"; r[name + " score"] = round(p[name]["score"], 3)
        votes = [r[x] for x in ("LR", "SVM", "MARBERTv2")]
        r["majority"] = max(set(votes), key=votes.count)
    else:
        r.update({x: "(empty: app asks for text)" for x in ("LR", "SVM", "MARBERTv2", "majority")})
    rows.append(r)
df = pd.DataFrame(rows)
out = Path(Path(__file__).resolve().parents[1] / "suite_results_before.csv")
df.to_csv(out, index=False, encoding="utf-8-sig")

bin_ = df[df.expected.isin(["T", "S"])]
print("binary cases:", len(bin_), "(T", (bin_.expected == "T").sum(), "/ S", (bin_.expected == "S").sum(), ")")
for name in ("LR", "SVM", "MARBERTv2", "majority"):
    ok = (bin_[name] == bin_.expected)
    tox = bin_[bin_.expected == "T"]; safe = bin_[bin_.expected == "S"]
    print(f"{name:10s} correct {ok.sum()}/{len(bin_)} ({ok.mean():.0%}) | Toxic caught {(tox[name]=='T').sum()}/{len(tox)} | "
          f"Safe kept {(safe[name]=='S').sum()}/{len(safe)}")
print("\nper section, MARBERTv2 correct (binary cases):")
for sec, g in bin_.groupby("section", sort=False):
    print(f"  {sec:28s} {(g.MARBERTv2 == g.expected).sum()}/{len(g)}   LR {(g.LR == g.expected).sum()}/{len(g)}   SVM {(g.SVM == g.expected).sum()}/{len(g)}")
print("\nnon-binary expectations (what our models say, LR/SVM/MARBERTv2):")
for _, r in df[~df.expected.isin(["T", "S"])].iterrows():
    print(f"  #{r['#']:3d} [{r.expected:3s}] {r.input[:34]:34s} {r.LR}/{r.SVM}/{r.MARBERTv2}  M={r['MARBERTv2 score']}")
print("\nbinary misses by MARBERTv2:")
for _, r in bin_[bin_.MARBERTv2 != bin_.expected].iterrows():
    print(f"  #{r['#']:3d} exp {r.expected} got {r.MARBERTv2} ({r['MARBERTv2 score']})  LR {r.LR} SVM {r.SVM}  {r.input}")
