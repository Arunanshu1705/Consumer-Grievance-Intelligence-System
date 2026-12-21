# GRIDINTEL — Consumer Grievance Intelligence System
**Odisha Energy Innovation Hackathon 2027 – Problem 6**

Modular, leakage-safe machine learning pipeline for electricity consumer complaint classification, office routing, emergency-risk detection, resolution-time prediction, SLA monitoring, duplicate/outage-cluster detection, and a control-room dashboard — using strictly intake-time fields.

## Phase status
- **Phase 1** — data caching, quality checks, EDA, baseline classifiers (`main.py`).
- **Phase 2** — 51-experiment benchmark: feature ablation, 7-class complaint model, 3-strategy office routing, binary emergency detection (`run_phase2.py`).
- **Phase 3** — resolution-time regression, response-time-rule SLA engine, duplicate & outage-cluster detection, Streamlit dashboard (`run_phase3.py`, `app/streamlit_app.py`).
- **Phase 4** — final technical validation, datetime-unit bug fix (`timestamps_to_unix_seconds` in `src/preprocessing.py`), causal feature regeneration, retraining & promotion of complaint classifier (`XGBoost`, val Macro-F1 `0.4525`, Acc `0.6896`), office router (`LightGBM Cal`, val Macro-F1 `0.7445`, Acc `0.9849`), and emergency detector (`CatBoost`, val PR-AUC `0.1877`, ROC-AUC `0.9360`), 36/36 regression tests passing, `models/model_manifest.json`, and `reports/phase4/FINAL_TECHNICAL_VALIDATION_REPORT.md`.

## GRIDINTEL application

The Streamlit application now uses a light enterprise operations theme, a persistent session-state sidebar and six workspaces:

1. **Overview** — complaint trends, category and source mix, office workload and recent records.
2. **Complaint Management** — intake-only single prediction and validated CSV batch scoring with downloadable predictions.
3. **AI Intelligence** — active manifest metadata, validation metrics, confusion matrices and emergency human-review guidance.
4. **Outage & Emergency Monitoring** — on-demand emergency scoring and outage-cluster candidate review.
5. **SLA & Resolution Tracking** — rule-engine statuses and explicit ambiguous mapping review.
6. **Analytics & Reports** — filtered historical analysis and CSV export.

The UI calls the existing `src.inference`, SLA and outage modules. Predictions, candidates and confirmed SLA outcomes are labeled by evidence type; unavailable source values display as N/A or an explanatory empty state. No geographic points are inferred where coordinates are absent. The app uses Inter typography, navy/blue utility styling, responsive Streamlit columns and Plotly charts.

Install and launch:

```powershell
pip install -r requirements.txt streamlit plotly
python -m streamlit run app/streamlit_app.py
```

Use `python -m pytest -v` to run the existing regression suite. Batch CSVs must include intake columns: `source`, `complaint_date`, `complaint_time`, `circle_name`, `division_name`, `sub_division_name`, `section_name`, `segment_rural_urban`, and `category`. The export contains available predictions (`pred_complaint_type`, `pred_office`, optional `pred_resolution_hours`) and preserves `complaint_id` when supplied.

## Environment note (Windows Application Control)
This machine's Application Control policy blocks several scikit-learn native binaries (`_cython_blas`, `_quad_tree`, `_cd_fast`, ...). Consequently `sklearn.metrics`, `sklearn.ensemble`, `sklearn.tree`, `sklearn.linear_model` and `sklearn.model_selection` cannot be imported. The project works around this:
- `src/metrics_lite.py` — pure NumPy/Pandas re-implementations of every sklearn metric used (identical semantics, verified against published Phase-2 results).
- `src/__init__.py` — injects a minimal `sklearn.model_selection.StratifiedKFold` stub so `import xgboost` succeeds.
- `src/feature_engineering.py` — sklearn compose/impute imports deferred to `build_linear_preprocessor()` (Phase-1 logistic baseline only; not needed for Phase 2/3 tree models).
- sklearn RandomForest/ExtraTrees/LogisticRegression are therefore **unavailable**; LightGBM, XGBoost and CatBoost cover the model comparisons.

## Setup & Usage

```powershell
pip install -r requirements.txt streamlit

# 1) Download dataset Parquet caches (train/val/test/rules/docs)
python -m src.data_loader --download

# 2) Phase 1 (quality + EDA + baselines)
python main.py

# 3) Phase 2 (only if re-running experiments; artifacts are git-ignored)
python run_phase2.py --step all

# 3b) Restore the Phase-2 best bundles without re-running the sweep
python restore_models.py --only office emergency   # fast
python restore_models.py --only complaint          # ~40+ min (CatBoost; may OOM on low-RAM machines)
python restore_models.py --only complaint_xgb      # fallback: xgboost__tempered_sqrt (val Macro-F1=0.4493, verified)

# 4) Phase 3 modules
python run_phase3.py --step sla          # Module B: rules parser + SLA monitor
python run_phase3.py --step duplicates   # Module C1: probable duplicates
python run_phase3.py --step outage       # Module C2: outage clusters
python run_phase3.py --step resolution   # Module A: resolution regression (~45 min)
python run_phase3.py --step all          # everything

# 5) Dashboard  (NOTE: `streamlit.exe` is blocked by Application Control on this
#    machine — always launch via `python -m streamlit`)
python -m streamlit run app/streamlit_app.py
```

## Phase 3 modules

| Module | File | Output |
|---|---|---|
| A. Resolution-time regression | `src/resolution_regressor.py` | `models/best_resolution_regressor.joblib`, `reports/p3_resolution_*` |
| B. SLA rules & monitoring | `src/sla_monitor.py` | `reports/parsed_response_time_rules.csv`, `reports/sla_mapping_audit.json`, `reports/p3_sla_module_report.json` |
| C1. Probable duplicates | `src/duplicate_detection.py` | cluster tables + `reports/cluster_detection_evaluation.json` |
| C2. Outage clusters | `src/outage_detection.py` | candidate alerts + `reports/cluster_detection_evaluation.json` |
| D. Dashboard | `app/streamlit_app.py` | control-room UI |
| Inference layer | `src/inference.py` | leakage-safe v3 features + cached `models/inference_assets.joblib`, `models/past_volume_index.joblib` |

## Leakage safeguards (enforced)
- Inference features = intake fields only + strictly-past rolling complaint volumes (`searchsorted side='left'` — a record never sees itself or later complaints).
- No completion timestamps, status, actual type/sub-type, or resolving office as model inputs.
- No hidden-test labels for training, tuning, or threshold selection.
- Ambiguous SLA mappings are recorded in `reports/sla_mapping_audit.json`, never invented.

## Tests
```powershell
python -m pytest -v
```
All 36 automated tests (datetime conversion, causal past-volume features, inference consistency, SLA engine, duplicate detection, outage detection, resolution-time target construction, and Phase 3 suite) pass.

## Model Manifest & Phase 4 Validation
- Active model manifest: `models/model_manifest.json`
- Archived Phase 2/3 artifacts: `models/archive_phase2_3/`
- Final technical validation report: `reports/phase4/FINAL_TECHNICAL_VALIDATION_REPORT.md`
- Machine-readable validation summary: `reports/phase4/final_validation_summary.json`

## Team Contributions
- *[Placeholder — add team member roles and contributions before final hackathon submission]*

## Data-use terms
Raw dataset files are masked utility data shared exclusively for the Odisha Energy Innovation Hackathon 2027. `.gitignore` excludes all `.parquet`, `.csv`, and model artifact files in `dataset/` and `models/` to prevent accidental commits.
