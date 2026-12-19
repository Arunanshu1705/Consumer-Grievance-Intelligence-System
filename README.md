# Consumer Grievance Intelligence System
**Odisha Energy Innovation Hackathon 2027 – Problem 6**

Modular, leakage-safe machine learning pipeline for electricity consumer complaint classification, office routing, resolution-time estimation, deadline-breach prediction, and urgency/safety detection using strictly intake-time fields.

## Phase 1 Scope
- Preserves the original `dataset/read_dataset.py` untouched.
- Downloads and caches `train`, `val`, `test`, and `response_time_rules` Parquet files locally inside `dataset/` (git-ignored per hackathon data-use terms).
- Enforces strict leakage guardrails (`ALLOWED_INTAKE_FEATURES` vs `FORBIDDEN_FEATURE_COLUMNS`).
- Runs data quality checks across splits (schema check only on `test`).
- Generates EDA summary JSON, CSV tables, and plots on `train`/`val`.
- Establishes reproducible baseline models (majority `DummyClassifier` and class-weighted `LogisticRegression`) for complaint classification (7 classes) and office routing (3 classes), evaluated on the official chronological validation set (`Dec 2025 – Jan 2026`).

## Setup & Usage

```bash
pip install -r requirements.txt

# 1) Download and inspect local Parquet caches
python -m src.data_loader --download

# 2) Run full Phase 1 pipeline (quality checks + EDA + baseline models)
python main.py
```

## Project Structure
```
Consumer-Grievance-Intelligence-System/
├── dataset/
│   ├── read_dataset.py               # Original download script (untouched)
│   ├── train_complaints.parquet      # Local cache (git-ignored)
│   ├── val_complaints.parquet        # Local cache (git-ignored)
│   ├── test_complaints.parquet       # Local cache (git-ignored)
│   └── response_time_rules.parquet   # Local cache (git-ignored)
├── src/
│   ├── config.py                     # Paths & leakage guardrails
│   ├── data_loader.py                # Manifest sync & local Parquet loaders
│   ├── preprocessing.py              # Validation, timestamp parsing, quality checks
│   ├── feature_engineering.py        # Intake-only temporal/geo features & transformers
│   ├── eda.py                        # EDA summaries & visualizations
│   ├── evaluation.py                 # Metrics, confusion matrices, report writers
│   ├── complaint_classifier.py       # Phase 1 baseline complaint classifiers
│   └── office_router.py              # Phase 1 baseline office routers
├── models/                           # Saved baseline pipelines (git-ignored)
├── reports/                          # Quality report, EDA summaries, baseline metrics & plots
├── notebooks/                        # Exploration notebooks
├── app/                              # Future Streamlit dashboard
├── main.py                           # Phase 1 pipeline runner
└── requirements.txt
```

## Data-Use Terms
Raw dataset files are masked utility data shared exclusively for the Odisha Energy Innovation Hackathon 2027. `.gitignore` excludes all `.parquet`, `.csv`, and model artifact files in `dataset/` and `models/` to prevent accidental commits.
