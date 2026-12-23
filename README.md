## 📑 Project Presentation

[View Kindify Presentation: ](https://canva.link/qw8gx5qsjsxnxlq)

## 🎥 Project Demo

[Watch Kindify Demo](https://drive.google.com/file/d/11uIBRLWF5_oYHfK45oXORmdryv3BqS4j/view?usp=drive_link)

# Kindify | لُطف

Kindify is an Arabic toxicity detection application that helps identify harmful comments on social media.

We built this project as part of our Natural Language Processing course to explore how machine learning can understand Arabic dialects, informal writing, and the context behind everyday conversations.

## Why Kindify?

Detecting toxicity in Arabic can be challenging because the same word can have completely different meanings depending on how it's used.

| Comment | Meaning |
|---|---|
| المشروع ده فاشل | Criticism of a project |
| إنت إنسان فاشل | Personal insult |
| أنا ما قولتش عليك فاشل | Negated insult |

Kindify explores different approaches to distinguishing these situations.

## Features

- Arabic dialect and Modern Standard Arabic support
- English and Franco-Arabic conversion
- Five selectable classification models
- Side-by-side model comparison
- Prediction explanations and scores
- Local run history
- Dark-themed Gradio interface

## Models

| Model | Approach |
|---|---|
| Logistic Regression | TF-IDF and MARBERTv2 embeddings |
| Linear SVM | Hybrid text features |
| MARBERTv2 | Fine-tuned Arabic transformer |
| Weighted Ensemble | Combines three calibrated model scores |
| Contextual Ensemble | Combines additional classifiers to improve contextual detection |

## Results

We evaluated the models on different datasets to understand how well they generalize.

| Model | HAYAA Sample | Contextual Examples |
|---|---:|---:|
| Logistic Regression | 88.6% | 53.5% |
| Linear SVM | 82.6% | 56.3% |
| MARBERTv2 | 86.2% | 55.6% |
| Weighted Ensemble | 87.6% | 53.5% |
| Contextual Ensemble | 85.6% | 79.9% |

These results represent accuracy on 500 HAYAA comments and 144 held-out contextual examples.

The Contextual Ensemble performed better on indirect insults and threats, although it sometimes flagged harmless comments.

## Getting Started

Install Python 3.12, Git and Git LFS, then run:

git lfs install
git clone https://github.com/jjanamohamed/Kindify.git
cd Kindify
git lfs pull
pip install -r requirements.txt
python app.py

Open http://127.0.0.1:7860 in your browser.

The first launch may take longer while the required models download.

## Dataset

We used the HAYAA dataset (https://huggingface.co/datasets/youssefreda9/HAYAA), along with additional contextual examples covering different Arabic dialects.

## Limitations

Arabic sarcasm, indirect insults, spelling variations and missing conversational context remain challenging. Predictions should be treated as guidance for human moderation.

## Authors

- Jana Mohamed Abdelhafeez
- Icel Tamer Hassan

Course: Natural Language Processing (C-AI424)
Instructor: Dr. Mona AbdelAzim
