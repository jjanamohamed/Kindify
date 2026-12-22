"""J8 v2 (log step 98): relabels redone with the owner's J9b answers.
Rules from the owner: a threat aimed at a person is Toxic, even as a joke or with no context; sexual
solicitation is Toxic; negations, non-threat "اوريك" (show you), threats at things (stomach, weather, Satan)
and quoted Quran verses refusing violence are Safe. The owner's 20 reviewed verdicts override.
"""
from pathlib import Path
import pandas as pd

D = Path(__file__).resolve().parents[1] / "data"
d = pd.read_csv(D / "j8_relabel_v1.csv")      # step 92 decisions, kept unchanged

SAFE = {0: "says he would die, not a threat", 1: "show you (photos)", 5: "'block you', not a threat (owner: Safe)",
        8: "show you", 9: "talks to own stomach", 11: "show you (dancing)", 13: "poem, show you", 15: "show you",
        18: "talks to the weather", 23: "show you", 25: "negation", 29: "show you", 30: "show you a road",
        31: "show you", 36: "story quoting a Quran verse (owner: Safe)", 39: "Quran verse refusing violence (owner)",
        41: "Quran verse refusing violence (owner)", 42: "Quran verse refusing violence (owner)", 46: "negation",
        49: "show you", 53: "show you", 56: "show you", 62: "negation (owner: Safe)", 66: "show you",
        67: "argument, no threat", 72: "show you", 75: "show you", 77: "Quran verse refusing violence (owner)",
        81: "about Satan"}
DROP = {69: "one word, no content"}

OWNER_SEEN = {62, 40, 60, 27, 6, 61, 26, 5, 71, 58, 19, 63, 39, 43, 3, 34, 80, 36, 52, 74}

def decide(i):
    if i in SAFE: return "keep Safe", 0, SAFE[i]
    if i in DROP: return "drop from training", None, DROP[i]
    return "relabel Toxic", 1, None

rows = []
for _, r in d.iterrows():
    act, lab, why = decide(r["id"])
    rows.append(dict(id=r["id"], text=r.text, key=r.key, hayaa_label=r.hayaa_label, v1=r.proposed,
                     proposed=act, new_label=lab, reason=why or (r.reason if r.proposed == "relabel Toxic"
                                                                 else f"threat or sexual content aimed at a person (v1: {r.reason})"),
                     owner_seen=r["id"] in OWNER_SEEN))
o = pd.DataFrame(rows)
o.to_csv(D / "j8_relabel.csv", index=False, encoding="utf-8-sig")
print(o.proposed.value_counts().to_dict())
ch = o[(o.v1 != o.proposed)]
print(f"changed from v1: {len(ch)} (owner already saw {ch.owner_seen.sum()})")
print(pd.crosstab(o.v1, o.proposed))
