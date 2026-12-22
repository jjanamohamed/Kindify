# Milestone 1: Problem Definition, Dataset and Exploration

Milestone 1 (submitted 6 November 2026) defined the problem, chose the dataset, explored it and fixed the preprocessing plan. Everything later in the project builds on these decisions. The full write-up is in the final report (`reports/Kindify_Final_Report.docx`).

---

## The problem

Toxic language (insults, threats, hate speech and harassment) is common on Arabic social media, and most moderation tools are built for English. Arabic is especially hard for them:

- **Many varieties:** Modern Standard Arabic plus Egyptian, Gulf, Levantine, Maghrebi and other dialects, each with its own insults and idioms.
- **Informal writing:** free spelling, stretched letters (غبيييي), Arabizi or Franco-Arabic (enta 8aby), and English mixed into Arabic sentences.
- **Context:** sarcasm and indirect insults carry toxicity without any insulting word.

**Task:** binary text classification. Each comment is **Safe (0)** or **Toxic (1)**. A binary label is the common ground that every source dataset can be mapped to.

## Objectives

1. Analyze a large, multi-source Arabic toxicity dataset.
2. Build a preprocessing pipeline suited to informal, dialectal Arabic.
3. Compare a classical baseline with an Arabic transformer.
4. Evaluate with metrics suited to imbalanced data, and test how well the models generalize across sources.

## Research questions

| # | Question | Answered in | Short answer |
|---|---|---|---|
| **RQ1** | How accurately can a classifier detect toxic Arabic text across dialects and data sources? | Milestone 3 (M3-4) | It depends strongly on the source: from no loss to −0.26 F1 when a source is unseen |
| **RQ2** | Does Arabic-specific normalization improve classification? | Milestones 2 and 3 (M3-5) | No; the alef part could not even be tested (see below) |

---

## Dataset: HAYAA

[`youssefreda9/HAYAA`](https://huggingface.co/datasets/youssefreda9/HAYAA) on Hugging Face merges **49 published Arabic toxicity datasets** (for example Arabic_Superset, NUHA, HateDay, AraTox, OSACT4, Moroccan_Darija_v2, SaudiCodeMixing). Each source collected social-media posts and labelled them under its own guidelines; HAYAA maps every label to Safe or Toxic and keeps the source name.

| Property | Value |
|---|---|
| Size | 997,589 comments |
| Official splits | 798,071 train · 99,759 validation · 99,759 test |
| Fields | `text`, `label` (0/1), `source` (original dataset; pipe-joined when a text appears in several), `dialect` (empty for every row) |
| Why this dataset | Large, multi-dialect, public, with official splits, so results are reproducible and comparable. A self-collected dataset would have been small and biased. |

## Exploratory analysis (training split)

| Analysis | Finding | Consequence |
|---|---|---|
| Data quality | No missing, empty or exactly duplicated texts. No links, mentions, emojis, diacritics or tatweel in a 10k sample. The dialect field is empty. | Little cleaning needed for the models; dialect cannot be studied through a label, so RQ1 uses the source instead |
| Class distribution | 78.7% Safe, 21.3% Toxic (about 3.7 : 1) | Accuracy is misleading; F1, precision and recall are the main metrics, and imbalance handling became Milestone 2's research question |
| Sources | Arabic_Superset is 39% of the data; the Toxic share ranges from 2.3% to 74.2% by source | Source effects must be controlled: samples are drawn in proportion to each source |
| Text length | Toxic texts are longer on average (94 vs 70 characters); median 58 characters | Comments are short, so a 128-token limit was used for MARBERTv2 |
| Arabic traits | Mixed dialects (Gulf, Levantine, Moroccan, Saudi code-mixing), informal spelling, Arabizi already transliterated into Arabic script | Character-level features are likely to help; confirmed in Milestone 3 |

## Preprocessing plan

| Applied | Why |
|---|---|
| Whitespace normalization | Collapses spaces, tabs and new lines |
| Alef normalization (أ إ آ → ا) | Unifies spelling variants (but see "What we learned later") |
| Alef maqsura normalization (ى → ي) | Common spelling variation |
| Label mapping to readable names | For reporting (later replaced in the count by real text operations; see Milestone 3) |

| Not applied | Why |
|---|---|
| Removing diacritics and tatweel | None are present |
| Removing punctuation | It carries tone (!!!, ؟؟) |
| Removing stop words | Pronouns and negations matter in insults ("انت", "مش") |
| Stemming | Standard Arabic stemmers handle dialects poorly |

---

## Challenges and how they were handled

| Challenge | How it was handled |
|---|---|
| The `dialect` field is empty, so per-dialect accuracy cannot be measured directly | RQ1 was framed around **data sources**, which are tied to regions and platforms |
| 49 sources with different labelling guidelines | Kept the source name with every row, so later milestones could sample in proportion and test unseen sources |
| Strong class imbalance (21% Toxic) | Chose imbalance-aware metrics; the imbalance became the main experiment of Milestone 2 |

## What we learned later

- **The alef question could not be tested.** Milestone 3 counted every split and found **0 rows** with أ, إ, آ, ٱ, ؤ or ئ: HAYAA had already been normalized. RQ2 was reworded to the two rules that do occur, ى→ي and ة→ه, and the answer is that neither helps.
- **"Label mapping" is not a text operation.** Milestone 3 replaced it in the preprocessing count with the operations the code really applies (8 in total, see `milestone3/`).
- **HAYAA's clean text has a cost.** Because it has no emojis, stretched letters or Latin letters, the models later struggled with real, messy input (see `retraining/`).
