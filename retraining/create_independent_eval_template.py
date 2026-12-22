"""Create a blank, balanced reviewer template; it contains no model-generated labels."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DIALECTS = ["Egyptian", "Gulf", "Levantine", "Maghrebi", "MSA"]
CATEGORIES = ["direct_insult", "indirect_insult", "threat", "harassment_bullying",
              "disguised_profanity", "constructive_criticism", "negated_or_quoted",
              "sarcasm_context", "positive_neutral", "mixed_language"]
path = ROOT / "challenge" / "independent_eval_template.csv"
path.parent.mkdir(parents=True, exist_ok=True)
with path.open("w", encoding="utf-8-sig", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["id", "dialect", "category", "text", "label", "origin", "source_provenance",
                     "annotator_1_label", "annotator_1_confidence", "annotator_1_rationale",
                     "annotator_2_label", "annotator_2_confidence", "annotator_2_rationale",
                     "adjudicated_label", "adjudicator_rationale"])
    for i in range(200):
        writer.writerow([i + 1, DIALECTS[i // 40], CATEGORIES[i % len(CATEGORIES)], "", "", "real", "",
                         "", "", "", "", "", "", "", ""])
print(path)
