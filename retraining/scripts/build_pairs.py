"""J9/J10: combine the drafted toxic/safe pairs, reject any close to an Extreme Testing Suite sentence,
group dialect versions of the same idea, and split by group (70% train / 15% validation / 15% test).

Output: retraining/data/pairs_all.csv (one row per text) and a printed summary.
"""
import importlib.util
import random
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
sys.path.insert(0, str(HERE))
from extreme_suite import CASES  # noqa: E402

SUITE_SIM = 0.35     # reject a pair if either text is this similar to any suite sentence (tightened from 0.50, step 93)
GROUP_SIM = 0.35     # pairs this similar are versions of one idea and must stay in one split


def norm(x):
    x = re.sub("[ً-ْٰـ]", "", str(x))
    x = re.sub("[أإآٱ]", "ا", x).replace("ى", "ي").replace("ة", "ه")
    x = re.sub(r"[^\w\s]", " ", x)
    return re.sub(r"\s+", " ", x).strip()


def grams(x, n=3):
    x = " " + norm(x) + " "
    return {x[i:i + n] for i in range(len(x) - n + 1)}


def jac(a, b):
    return len(a & b) / len(a | b) if a and b else 0.0


rows = []
for f in sorted(DATA.glob("pairs_b*.py")):
    spec = importlib.util.spec_from_file_location(f.stem, f)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    for p in m.PAIRS:
        tox, safe = p[0], p[1]
        cat = p[2] if len(p) > 2 else m.CATEGORY
        dia = p[3] if len(p) > 3 else m.DIALECT
        rows.append(dict(batch=f.stem, toxic=tox, safe=safe, category=cat, dialect=dia))
pairs = pd.DataFrame(rows)
print(f"drafted pairs: {len(pairs)}")

# 1. exact duplicates
before = len(pairs)
pairs["k"] = pairs.toxic.map(norm) + "||" + pairs.safe.map(norm)
pairs = pairs.drop_duplicates("k").drop(columns="k").reset_index(drop=True)
print(f"exact duplicate pairs removed: {before - len(pairs)}")

# 2. similarity to the suite
suite = [(i + 1, t) for i, (_, t, _) in enumerate(CASES) if str(t).strip()]
sg = [(n, grams(t)) for n, t in suite]
best = []
for _, r in pairs.iterrows():
    s = max(((max(jac(grams(r.toxic), g), jac(grams(r.safe), g)), n) for n, g in sg))
    best.append(s)
pairs["suite_sim"], pairs["suite_case"] = [b[0] for b in best], [b[1] for b in best]
rej = pairs[pairs.suite_sim >= SUITE_SIM]
print(f"rejected as too close to a suite sentence (>= {SUITE_SIM}): {len(rej)}")
for _, r in rej.iterrows():
    print(f"   sim {r.suite_sim:.2f} vs suite #{r.suite_case}: {r.toxic}")
pairs = pairs[pairs.suite_sim < SUITE_SIM].reset_index(drop=True)
print("closest remaining to the suite:", pairs.suite_sim.max().round(2))

# 3. group versions of the same idea (union-find on toxic or safe similarity)
G = [(grams(a), grams(b)) for a, b in zip(pairs.toxic, pairs.safe)]
parent = list(range(len(pairs)))
def find(i):
    while parent[i] != i:
        parent[i] = parent[parent[i]]; i = parent[i]
    return i
for i in range(len(pairs)):
    for j in range(i + 1, len(pairs)):
        if max(jac(G[i][0], G[j][0]), jac(G[i][1], G[j][1])) >= GROUP_SIM:
            parent[find(i)] = find(j)
pairs["group"] = [find(i) for i in range(len(pairs))]
sizes = Counter(pairs.group)
print(f"idea groups: {len(sizes)} (largest {max(sizes.values())} pairs; {sum(1 for s in sizes.values() if s > 1)} groups with >1 pair)")

# 4. split by group, stratified by category: 70 / 15 / 15
random.seed(42)
split = {}
for cat in ("threat", "indirect"):
    gs = sorted({g for g, c in zip(pairs.group, pairs.category) if c == cat and g not in split})
    random.shuffle(gs)
    n = sum(sizes[g] for g in gs); acc = 0
    for g in gs:
        frac = acc / n
        split[g] = "train" if frac < 0.70 else ("validation" if frac < 0.85 else "test")
        acc += sizes[g]
pairs["split"] = pairs.group.map(split)

# A toxic/safe pair may share its wording across the label boundary. Compare all
# four orientations, not only Toxic-to-Toxic and Safe-to-Safe. If similar ideas
# started in different splits, keep the whole component in the most held-out split
# (test > validation > train) so no test phrase can be learned from its near twin.
parent = list(range(len(pairs)))
def pair_find(i):
    while parent[i] != i:
        parent[i] = parent[parent[i]]; i = parent[i]
    return i

for i in range(len(pairs)):
    for j in range(i + 1, len(pairs)):
        similarity = max(jac(G[i][0], G[j][0]), jac(G[i][0], G[j][1]),
                         jac(G[i][1], G[j][0]), jac(G[i][1], G[j][1]))
        if similarity >= GROUP_SIM:
            parent[pair_find(i)] = pair_find(j)

pairs["group"] = [pair_find(i) for i in range(len(pairs))]
split_priority = {"train": 0, "validation": 1, "test": 2}
for group_id, members in pairs.groupby("group").groups.items():
    target = max((pairs.loc[i, "split"] for i in members), key=split_priority.get)
    pairs.loc[list(members), "split"] = target

pairs["pair_id"] = range(len(pairs))

long = pd.concat([pairs.assign(text=pairs.toxic, label=1), pairs.assign(text=pairs.safe, label=0)])
long = long[["pair_id", "group", "split", "category", "dialect", "label", "text", "batch", "suite_sim"]].sort_values(["pair_id", "label"], ascending=[True, False])
long.to_csv(DATA / "pairs_all.csv", index=False, encoding="utf-8-sig")

print(f"\nfinal pairs: {len(pairs)} -> {len(long)} texts")
print(pd.crosstab(pairs.dialect, pairs.category, margins=True))
print(pd.crosstab(pairs.split, pairs.category, margins=True))
print(pairs.dialect.value_counts(normalize=True).round(2).to_dict())
