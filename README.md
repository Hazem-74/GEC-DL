# Grammar Error Correction (GEC) Using Deep Learning

A comparative study of four deep learning architectures for automatic grammar
error correction, trained on 5 million sentences sampled from the C4-200M corpus.



## Project Overview

This project was completed as part of **CIE 555: Neural Networks and Deep Learning**
at the University of Science and Technology (Spring 2026). It compares four
architectures of increasing complexity for the Grammar Error Correction task:

| Model | Type | BLEU | Token F1 | Exact Match |
|-------|------|------|----------|-------------|
| BoW + Logistic Regression | Detection only | — | — | 0.7026 (Acc.) |
| LSTM Encoder-Decoder | Seq2Seq | 11.30 | 0.3579 | 0.0000 |
| LSTM + Bahdanau Attention | Seq2Seq + Attention | 89.80 | 0.9493 | 0.0000 |
| T5-small (fine-tuned) | Transformer | 98.22 | 0.9929 | 0.9090 |


## Dataset

- **Source:** [allenai/c4](https://huggingface.co/datasets/allenai/c4) (English)
- **Subset:** 5,000,000 sentences (8–40 words), streamed without full download
- **Split:** 80% train / 10% validation / 10% test
- **Errors injected:** Subject-verb agreement, article swap, preposition swap,
  misspelling, duplicate word, missing punctuation

> The full 200M dataset was not used. Training was performed on the 5M subset
> in compliance with project constraints.



## Repository Structure
gec-deep-learning/
│
├── notebooks/
│   ├── gec-project-5m-transf.ipynb      # BoW baseline + T5-small fine-tuning
│   └── gec-project-5m-lstm.ipynb        # LSTM without and with attention
│
├── report/
│   ├── report.tex                        # Full LaTeX report
│   └── figures/                          # Exported plots from notebooks
│       ├── bow_confusion_matrix.png
│       ├── lstm_noatt_loss.png
│       ├── lstm_noatt_acc.png
│       ├── lstm_att_loss.png
│       ├── lstm_att_acc.png
│       ├── lstm_comparison.png
│       ├── t5_loss.png
│       ├── bleu_bar.png
│       ├── lstm_bleu_tf1.png
│       └── noise_bar.png
│
└── README.md



## Models

### 1. Bag-of-Words + Logistic Regression
TF-IDF vectorisation (50K features, unigrams + bigrams) with Logistic Regression.
Detection-only baseline — classifies sentences as correct or erroneous but cannot
generate a corrected output. Accuracy: 70.26%.

### 2. LSTM Encoder-Decoder (No Attention)
Seq2seq architecture with a 128-unit LSTM encoder and decoder. The entire input
sentence is compressed into a fixed 128-dimensional context vector, causing severe
information loss for longer sentences. BLEU: 11.30.

### 3. LSTM Encoder-Decoder + Bahdanau Attention
Same architecture with an additive attention layer that computes a dynamic context
vector at each decoding step, allowing the decoder to attend directly to the
erroneous source position. BLEU: 89.80 — a 694% improvement over the no-attention
model.

### 4. T5-small (Fine-tuned)
Pre-trained text-to-text Transformer (60M parameters) fine-tuned for one epoch
with the task prefix `"grammar: "`. Achieves BLEU 98.22 and 90.9% exact match,
demonstrating the decisive advantage of pre-training on 750GB of text. Evaluated
with 4-beam search decoding.



## Key Findings

- **Word order matters:** BoW cannot detect positional errors (SVA, sentence-initial
  preposition swaps) because it discards all sequence information.
- **Attention is transformative:** The bottleneck of plain seq2seq is the dominant
  failure mode; Bahdanau attention eliminates it almost entirely.
- **Pre-training dominates:** T5 converges in a single epoch to near-perfect
  correction, a result unreachable by any from-scratch architecture on this
  dataset size.
- **C4 itself contains noise:** 329 broken-apostrophe instances were found in the
  test split's own reference sentences. The attention LSTM reproduced these errors
  in every examined case — demonstrating that better-fitting models are more
  vulnerable to label noise in the training corpus.



## Setup

```bash
pip install datasets transformers==4.38.2 sentencepiece sacrebleu tensorflow
```

Both notebooks are self-contained and designed to run on **Google Colab** or
**Kaggle** with a GPU (tested on Tesla P100).



## Evaluation Metrics

| Metric | Description |
|--------|-------------|
| BLEU | N-gram precision against reference with brevity penalty |
| Token F1 | Token-level precision/recall harmonic mean |
| Exact Match | Fraction of outputs identical to the reference sentence |
| Accuracy / F1 | Binary classification metrics (BoW model only) |
