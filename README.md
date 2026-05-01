# LLM-Assisted Thematic Analysis of Gamified Apps for Autistic Children

**Capstone Project** · MS Computer Science · Temple University · Spring 2026  
**Student:** Zuzanna Bąk · **Supervisor:** Prof. Slobodan Vucetic (CIS, Temple University)

---

## Overview

This repository contains the full pipeline for a qualitative thematic analysis of 6,001 app store reviews across four autism and speech development apps: **SpeechBlubs**, **Proloquo2Go**, **ABCKids Tracing & Phonics**, and **AutiSpark**.

The pipeline combines:
1. **Automated informativeness classification** — DistilBERT fine-tuned with active learning to filter design-relevant reviews from noise
2. **Manual thematic coding** — 11-theme codebook (Codebook v2) developed with two-round inter-rater reliability assessment (κ = 0.480 macro-average)
3. **LLM-assisted coding** — systematic prompting of Claude to validate codebook themes; 91% convergence with manual coding
4. **Embedding-based clustering** — `all-MiniLM-L6-v2` + k-means (k=11) + UMAP for independent validation

**Key finding:** LLM-assisted inductive theme discovery (no codebook shown) independently recovered 10 of 11 manually developed codebook themes (91% convergence). The single exception — T8 (Content Appropriateness) — requires clinical domain knowledge not recoverable from surface-level review text.

---

## Repository Structure

```
autism-app-review-analysis/
├── 1_data_collection/
│   └── add_apple_store_reviews.py      # Merge Apple App Store reviews (Proloquo2Go)
│
├── 2_classifier/                        # DistilBERT informativeness classifier
│   ├── train_bert.py                   # Fine-tune DistilBERT
│   ├── retrain_with_active_learning.py # Active learning retraining loop
│   ├── train_baselines.py              # TF-IDF + LogReg/SVM baselines
│   ├── predict.py                      # Run predictions on new reviews
│   ├── check_precision.py              # Precision spot-check at threshold
│   ├── filter_high_confidence.py       # Export high-confidence predictions
│   ├── inspect_coding_corpus.py        # Corpus diagnostics
│   ├── src/
│   │   ├── bert_model.py               # DistilBERT model class
│   │   ├── data_loader.py              # Dataset loading & splitting
│   │   ├── preprocessing.py            # Text cleaning
│   │   ├── baselines.py                # Baseline classifiers
│   │   └── utils.py                    # Shared utilities
│   └── model_outputs/
│       ├── metrics.json                # Final model performance (PR-AUC, F1)
│       ├── training_config.json        # Training hyperparameters
│       ├── training_log.txt            # Full training history
│       └── baselines_metrics.json      # Baseline comparison
│
├── 3_thematic_coding/
│   ├── llm_thematic_coder.py          # Claude API deductive coding pipeline
│   ├── sample_inter_rater_reliability.py  # IRR sample generation & κ calculation
│   ├── export_pilot_sample.py         # Export stratified pilot sample
│   └── inter_rater_sample_50.csv      # 50-review IRR sample with codes
│
├── 4_clustering/
│   ├── run_clustering.py              # Sentence embeddings + k-means + UMAP
│   ├── cluster_report.txt             # Labeled cluster → codebook mapping
│   └── umap_plot.png                  # UMAP 2D visualisation (k=11)
│
├── data/
│   └── .gitkeep                       # Raw data not committed (see note below)
│
├── report/
│   ├── report.pdf                     # Final capstone report
│   └── report.tex                     # LaTeX source
│
├── requirements.txt
└── .gitignore
```

---

## Setup

```bash
git clone https://github.com/<your-username>/autism-app-review-analysis.git
cd autism-app-review-analysis
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

---

## Usage

### Important: running the classifier scripts

Classifier scripts use relative imports (`from src.xxx`). Run them **from the `2_classifier/` directory**:

```bash
cd 2_classifier
python train_bert.py --data ../data/human_labels.csv --output ../outputs/model_bert
```

### 1. Train the informativeness classifier

```bash
cd 2_classifier
# Initial training
python train_bert.py --data data/human_labels.csv --output outputs/model_bert

# Active learning retraining
python 2_classifier/retrain_with_active_learning.py \
    --labeled data/labeled_reviews_merged.csv \
    --unlabeled data/all_reviews.csv \
    --model_dir outputs/model_bert
```

### 2. Run predictions

```bash
python 2_classifier/predict.py \
    --model outputs/model_bert \
    --input data/all_reviews.csv \
    --output outputs/predictions/scored_all.csv
```

### 3. LLM-assisted thematic coding (requires Anthropic API key)

```bash
export ANTHROPIC_API_KEY=your_key_here
python 3_thematic_coding/llm_thematic_coder.py \
    --input outputs/predictions/coding_corpus.csv \
    --output outputs/coded_results.csv
```

### 4. Embedding-based clustering

```bash
python 4_clustering/run_clustering.py \
    --input outputs/predictions/coding_corpus.csv \
    --k 11
```

---

## Data

Raw review data is **not committed** to this repository (file size + potential user privacy considerations). The pipeline expects:

| File | Description |
|------|-------------|
| `data/all_reviews.csv` | Raw scraped reviews (6,001 rows) |
| `data/human_labels.csv` | Human-annotated informativeness labels |
| `data/labeled_reviews_merged.csv` | Merged labels across AL rounds |

Reviews were collected from Google Play (`google-play-scraper` v1.2.7) and the Apple App Store in January–February 2026.

---

## Results

| Metric | Value |
|--------|-------|
| Raw reviews collected | 6,001 |
| Informative reviews (p ≥ 0.5) | 2,160 |
| Coding corpus | 970 reviews |
| Codebook themes | 11 (T1–T9, T7a–T7d) |
| IRR macro-average κ | 0.480 |
| IRR pooled κ | 0.517 |
| LLM inductive convergence | 91% (10/11 themes) |
| Embedding clusters (k) | 11 |

See [`report/report.pdf`](report/report.pdf) for the full write-up.

---

## Codebook v2 — Theme Summary

| Code | Theme |
|------|-------|
| T1 | Model Pronunciation & Audio Quality |
| T2 | Visual Representation & Contextual Demonstration |
| T3 | Repetitive Practice & Feedback Loops |
| T4 | Vocabulary Breadth & Functional Language |
| T5 | AAC, Nonverbal & Multimodal Communication Support |
| T7a | Crashes / Loading |
| T7b | Navigation / UI |
| T7c | Cross-Platform |
| T7d | Data Persistence |
| T8 | Content Appropriateness |
| T9 | Age & Ability Calibration |

---

## Citation

If you use this pipeline or codebook, please cite:

```
Bąk, Z. (2026). LLM-Assisted Thematic Analysis of Gamified Apps for Autistic Children:
A Hybrid Pipeline. Capstone Project Report, MS Computer Science,
Temple University. Supervisor: Prof. Slobodan Vucetic.
```

---

## License

MIT License — see [LICENSE](LICENSE) for details.  
Model weights and raw review data are not included; the code is freely reusable.
