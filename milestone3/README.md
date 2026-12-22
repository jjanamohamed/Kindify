# Milestone 3: Tuning, Representations, Generalization and the Final Test

Milestone 3 tuned the classical models, compared four text representations, answered both research questions, scored the test set for the final models, and turned the project into a working demo.

| File | Contents |
|---|---|
| `Milestone3_Notebook.ipynb` | Main notebook. Run it from this folder; it caches data in `~/kindify_cache` |
| `Milestone3_Colab_MARBERT.ipynb` | Colab GPU: frozen MARBERTv2 sentence vectors |
| `Milestone3_Colab_MARBERT_finetune.ipynb` | Colab GPU: retrains the fine-tuned MARBERTv2 and saves its threshold |
| `Milestone3_AraVec_local.py` | Averaged AraVec vectors (needs `gensim`, Python 3.12) |
| `Milestone3_Report.docx` | Milestone 3 report |
| `kindify_m3/tables/`, `kindify_m3/figures/` | Every result table and chart |
| `kindify_m3/models/kindify_hybrid.joblib` | Saved hybrid LR and SVM (3 MB) |

The fine-tuned MARBERTv2 weights (about 326 MB) are not in git. Create them with the fine-tune notebook and place them in `kindify_m3/models/marbert_S4/`.

---

## Research questions of this milestone

| # | Question |
|---|---|
| **RQ1** | How well do the models work on data sources (platforms and dialects) they never saw in training? |
| **RQ2** (reworded) | Does Arabic letter normalization (ى→ي, ة→ه) improve classification? |
| Q5 | Which text representation works best: word or character TF-IDF, static word embeddings (AraVec) or transformer sentence vectors? |
| Q6 | How much does careful tuning improve the classical models from Milestone 2? |

---

## What we did

### 1. Reproducing Milestone 2 exactly
Same cleaning, splits and training set (S4). Before tuning anything, the Milestone 2 models were refit: row counts were identical and scores matched within **0.0006 F1**. This makes every Milestone 3 gain directly comparable.

### 2. Staged tuning
All choices are made on validation half A (PR-AUC), confirmed on half B, with each model's threshold set for the best Toxic F1 on half A.
1. TF-IDF feature settings (n-gram ranges, vocabulary size, analyzer);
2. classifier settings (C, penalty, class weights);
3. stability across three training samples;
4. embeddings and the hybrid representation.

**Final settings:** word TF-IDF 1–3-grams (up to 150k features) + character TF-IDF within word boundaries, 1–6-grams (50k features), sublinear term frequency. The hybrid appends frozen MARBERTv2 sentence vectors (mean of the last layer), each standardized and divided by √768 so its scale matches the sparse TF-IDF part.

### 3. Representations

| # | Representation | Type |
|---|---|---|
| R1 | Word TF-IDF | Traditional |
| R2 | Character TF-IDF | Traditional |
| R3 | AraVec (averaged word vectors, 300 dimensions) | Embedding |
| R4 | Frozen MARBERTv2 sentence vectors (768 dimensions) | Embedding |
| Hybrid | R1 + R2 + R4 | Combined |

---

## Experiments and answers

| # | Question | Result (validation half B unless stated) |
|---|---|---|
| **M3-1** | How much does tuning help? (Q6) | TF-IDF tuning adds **+0.015 F1 for LR** and **+0.007 for SVM**. Tuned LR is stable across samples (0.704 ± 0.005). |
| **M3-2** | Which representation is best? (Q5) | LR Toxic F1: word 0.648 · **char 0.710** · word+char 0.709 · AraVec 0.581 · MARBERTv2 vectors 0.693 · **hybrid 0.743**. Character n-grams carry almost all the TF-IDF signal, because dialects share parts of words even when spelling differs. AraVec is weakest: averaging loses word order and negation. On the test set the hybrid beats tuned TF-IDF by +0.033 (LR) and +0.031 (SVM), positive in every bootstrap resample. |
| **M3-4** | Unseen sources (RQ1) | See the table below. |
| **M3-5** | Letter normalization (RQ2) | **No effect.** 7 of 8 configurations change F1 by less than the seed-to-seed variation; the eighth (LR with ى→ي off, ة→ه on) is 0.007 worse. The default (ى→ي on, ة→ه off) is kept. |

M3-3 (a training-size learning curve) was cancelled to keep to the required scope.

### RQ1: performance on unseen sources (LR, test rows of each source)

| Held-out source | Toxic % | F1, source seen | F1, source unseen | Change |
|---|---|---|---|---|
| Algerian Offensive | 59.3 | 0.703 | 0.661 | −0.042 |
| Fraiwan | 48.6 | 0.761 | 0.648 | −0.113 |
| Moroccan Darija | 30.7 | 0.700 | 0.699 | −0.001 |
| NUHA | 22.1 | 0.571 | 0.313 | **−0.258** |
| Saudi code-mixing | 61.8 | 0.876 | 0.846 | −0.030 |

**Answer:** accuracy depends strongly on the source. Some sources lose nothing when unseen; NUHA loses 0.26 F1, mostly through recall (toxic comments the model does not recognize). A single overall test score does not predict performance on a new platform or dialect.

### RQ2: why the question was reworded
Milestone 1 asked about alef/hamza normalization. Counting every split showed **0 rows** with أ, إ, آ, ٱ, ؤ or ئ: HAYAA was already normalized, so that rule changes nothing and cannot be tested. The question was reworded to the two letter rules that do occur in the data (ى in about 25% of rows).

---

## Final test results (99,759 comments)

| Model | Representation | Toxic F1 | 95% CI | Gain over Milestone 2 |
|---|---|---|---|---|
| **Logistic Regression** | **Hybrid** | **0.736** | 0.732–0.741 | **+0.041** [0.037, 0.045] |
| Linear SVM | Hybrid | 0.734 | 0.730–0.739 | +0.037 [0.033, 0.040] |
| Logistic Regression | Tuned TF-IDF | 0.703 | 0.699–0.708 | +0.008 |
| Linear SVM | Tuned TF-IDF | 0.703 | 0.698–0.708 | +0.005 |
| **MARBERTv2, fine-tuned** | — | **0.7645** | 0.760–0.769 | best overall |

- All validation-to-test gaps are 0.008 or less, so choices made on validation held on the test set.
- Without a GPU, the hybrid LR comes within 0.03 F1 of MARBERTv2 at a fraction of the cost.

### Preprocessing operations (8 in total)
Strict normalization key · cross-split near-duplicate removal · conflicting-label removal · repeat removal · alef unification · ى→ي · whitespace normalization · tokenization (word and character n-grams, WordPiece for MARBERTv2). Punctuation and stop words are kept on purpose.

---

## Demo check
The demo (`app.py`) reproduces the notebook's verdicts on 20 fixed test texts: LR 20/20, SVM 20/20 (`kindify_m3/tables/H4_demo_check.csv`).
