# Kindify: Arabic Toxicity Detection

## Combined Milestone 1 and Milestone 2 Report

### Executive summary

Kindify investigates binary toxicity detection for Arabic social media text across Modern Standard Arabic and regional dialects. Milestone 1 examined the HAYAA dataset and built an Arabic-aware preprocessing pipeline. Milestone 2 compared classical text classifiers with MARBERTv2 and evaluated data balancing and preprocessing choices. On the held-out test set, MARBERTv2 trained with additional real Toxic examples achieved a Toxic-class F1 score of **0.764**.

### Problem and objectives

Arabic online comments include dialectal vocabulary, informal spelling, and context-dependent expressions. Toxicity moderation tools are often built primarily for English, while manual review does not scale to high-volume platforms. The project asks how well a classifier can identify Toxic Arabic text across sources and whether Arabic-specific text normalization improves performance.

The project objectives were to:

- characterize dataset quality, class balance, sources, and Arabic text patterns;
- develop a preprocessing pipeline that preserves the original text;
- compare a TF-IDF baseline with an Arabic transformer model;
- evaluate minority-class performance with precision, recall, F1, and PR-AUC; and
- examine generalization and likely causes of model errors.

### Dataset and Milestone 1 analysis

The work used the HAYAA dataset, an aggregation of Arabic toxicity sources. The reported dataset contains **997,589 records** split into 798,071 training, 99,759 validation, and 99,759 test examples. The training set contains four columns: text, binary label, source, and dialect. The dialect field is empty for all training records, so dialect cannot be analyzed from metadata.

The training split is imbalanced: **78.7% Safe** and **21.3% Toxic**. The Toxic share varies widely across source datasets, from 2.3% to 74.2%, which creates a risk that a model may learn source-specific patterns. In the 10,000-record sample described in Milestone 1, no empty texts, duplicate texts, URLs, emojis, diacritics, or tatweel were found. Arabic punctuation was present in 13.98% of training texts. Toxic texts averaged 94.1 characters compared with 69.7 for Safe texts.

The preprocessing pipeline preserves the raw text and applies whitespace normalization, Alef normalization (`أ`, `إ`, and `آ` to `ا`), Alef maqsura normalization (`ى` to `ي`), and readable label names. Punctuation removal, stop-word removal, stemming, and lemmatization were not applied because they could remove tone, negation, or dialect information.

### Milestone 2 experimental design

Three classifiers were compared:

1. TF-IDF with Logistic Regression;
2. TF-IDF with Linear SVM; and
3. fine-tuned MARBERTv2.

Experiments compared six training sets. S0 was the 40,000-row baseline with the original 21.3% Toxic share. S1 added exact Toxic duplicates; S2 added lightly edited synthetic variants; S3 used MARBERTv2 word-replacement variants; S4 added new real Toxic rows to reach 40% Toxic; and S5 mixed real rows with synthetic variants. The synthetic variants were filtered for overlap with held-out data and checked for retained toxicity.

Choices were made on validation data. The test set was used once for final comparison after near-duplicate text was removed across splits. Toxic-class F1 was the primary metric, with precision, recall, macro F1, PR-AUC, and accuracy reported as complementary measures.

### Main results

- **Best test configuration:** MARBERTv2 with S4, Toxic F1 **0.764**, precision **0.748**, recall **0.781**, and PR-AUC **0.842**. The reported 95% confidence interval for Toxic F1 is 0.760–0.769.
- **Best classical configuration:** Linear SVM with S4, Toxic F1 **0.697**.
- **Real additional Toxic examples helped every model**, improving F1 by 0.013–0.018 over its S0 baseline.
- Exact duplication, light edits, and MARBERTv2-generated word replacements did not outperform the unaugmented baseline. The report suggests these variants contributed limited new vocabulary or style.
- Class weighting did not improve the tested models. A mixed real-and-synthetic training set performed worse than S4.
- The tested preprocessing variations produced nearly identical Logistic Regression F1 scores (0.6785–0.6793); the difference was treated as negligible.
- Across three MARBERTv2 seeds, S4 averaged 0.769 F1 compared with 0.759 for S0, supporting the observed benefit of adding real Toxic rows.

### Error analysis and limitations

The final MARBERTv2 + S4 model made 10,245 errors on the 99,759-record test set (10.3%): 5,589 false alarms and 4,656 missed Toxic examples. A manual review of 30 errors identified likely dataset label problems in 13 cases. Other recurring causes included borderline wording, sarcasm and indirect insults, dialect variation, missing conversation context, negation, political or war-related vocabulary, and unseen words. This small review is qualitative and is not a full audit of the test set.

The results have several limits. The evaluation uses a single aggregated dataset with overlapping source characteristics; only 40,000 of the 781,000 training records were used in the core model comparison; Logistic Regression and SVM were run with one seed; and only 30 errors and 12 synthetic variants were manually reviewed. The empty dialect field limits dialect-specific conclusions. Reported test performance should not be read as a guarantee of safe moderation in a new platform or community.

### Conclusion and next steps

MARBERTv2 was the strongest evaluated model, and adding new real Toxic training examples improved all three model families. The tested synthetic augmentation and preprocessing options did not provide a comparable gain. Future work should review disputed labels under shared annotation rules, tune the decision threshold for the moderation use case, and test on genuinely new sources and dialect distributions.

The Milestone 3 prototype extends this research with Arabic and Franco-Arabic input handling, a Gradio interface, an optional transliteration step, per-model threshold explanations, and local run history. It is a research prototype; moderation decisions should retain human review and context.

### References

- HAYAA dataset: [Hugging Face dataset card](https://huggingface.co/datasets/youssefreda9/HAYAA). Follow the dataset card and individual source dataset licenses and citations.
- M. Abdul-Mageed, A. Elmadany, and E. M. B. Nagoudi. “ARBERT & MARBERT: Deep Bidirectional Transformers for Arabic.” ACL-IJCNLP 2021. [MARBERTv2 model page](https://huggingface.co/UBC-NLP/MARBERTv2).
- F. Pedregosa et al. “Scikit-learn: Machine Learning in Python.” *Journal of Machine Learning Research*, 12, 2011.
- T. Wolf et al. “Transformers: State-of-the-Art Natural Language Processing.” EMNLP 2020.
- J. Wei and K. Zou. “EDA: Easy Data Augmentation Techniques for Text Classification.” EMNLP-IJCNLP 2019.

