# Final Technical Validation Report — Phase 4

**Project:** Consumer Grievance Intelligence System (Odisha Energy Innovation Hackathon 2027 — Problem Statement 06)  
**Baseline Git Branch / Commit:** `main` @ `12fdf9847a0437f9100012e13b05ef5355775f14`  
**Validation Date:** 2026-12-21  

---

## 1. Executive Summary

Phase 4 audited the Phase 1–3 Consumer Grievance Intelligence System, identified and fixed a critical datetime-unit conversion bug in causal past-volume feature engineering, regenerated all historical features, retrained all three affected Phase 2 models (complaint classification, office routing, emergency detection), audited the resolution-time regression model, validated the SLA, duplicate-detection, and outage-detection engines, executed a 36-test automated regression suite, verified the Streamlit control-room dashboard with real inference, and promoted the corrected models with full archival of prior artifacts.

Key findings:
- **Datetime bug root cause:** `combine_date_time` returned `datetime64[us]` (microseconds), so `.astype("int64") // 10**9` produced **kiloseconds** (1 unit = 1,000 seconds) instead of Unix seconds. Consequently, `w = 3600` spanned **1,000 hours (41.67 days)** instead of 1 hour, and `time_since_prev_section_min` was **1,000× smaller** than actual minutes.
- **Correction:** Added `timestamps_to_unix_seconds()` in [`src/preprocessing.py`](file:///d:/Consumer-Grievance-Intelligence-System/src/preprocessing.py) using resolution-independent `(s_naive - pd.Timestamp("1970-01-01")).dt.total_seconds()`, handling `s`/`ms`/`us`/`ns`, `NaT`, missing/invalid strings, and timezone-aware inputs.
- **Retraining & Promotion:** All three affected models were retrained on corrected causal features, validated against the chronological validation split, and promoted to `models/best_*.joblib` with Phase 2/3 artifacts archived in `models/archive_phase2_3/`.
- **Regression Suite:** All **36/36** tests across 7 test files pass (`pytest`).

---

## 2. Project Architecture

```text
Data Ingestion (src/data_loader.py)
  └─> Data Validation & Leakage Guardrails (src/preprocessing.py)
        └─> Feature Engineering v2 + Causal Past-Volume v3 (src/feature_engineering.py)
              ├─> 7-Class Complaint Classifier (models/best_complaint_classifier.joblib)
              ├─> 3-Class Office Router (models/best_office_router.joblib)
              ├─> Binary Emergency Detector (models/best_emergency_detector.joblib)
              └─> Resolution-Time Regressor (models/best_resolution_regressor.joblib)
        └─> Rule-Based & Heuristic Modules
              ├─> SLA Engine (src/sla_monitor.py)
              ├─> Probable Duplicate Detector (src/duplicate_detection.py)
              └─> Outage-Cluster Detector (src/outage_detection.py)
        └─> Unified Inference Layer (src/inference.py) ──> 5-Tab Control-Room Dashboard (app/streamlit_app.py)
```

---

## 3. Dataset Summary

| Split | Date Range | Rows | Purpose |
|---|---|---:|---|
| Train (`train_complaints.parquet`) | 2025-04-01 to 2025-11-30 | 656,940 | Model training & train-tail threshold/multiplier tuning |
| Validation (`val_complaints.parquet`) | 2025-12-01 to 2026-01-31 | 91,685 | Chronological model evaluation & Phase 4 audit |
| Hidden Test (`test_complaints.parquet`) | 2026-02-01 to 2026-03-31 | 207,658 | Untouched for training, tuning, or model selection |
| Response-Time Rules (`response_time_rules.parquet`) | — | 14 parsed rules | Deterministic SLA deadline mapping |

- **Permitted intake features:** `source`, `complaint_date`, `complaint_time`, `circle_name`, `division_name`, `sub_division_name`, `section_name`, `segment_rural_urban`, `category`.
- **Targets:** `complaint_type` (7 classes; Emergency validation base rate = `225 / 91,685 = 0.2454%`), `office_that_resolved_it` (3 classes: `Section Office`, `Meter Management Group`, `Billing Group`), `resolution_hours` (derived from `completion_by_date` + `completion_time` for training/evaluation only).
- **Data-quality notes:** Zero `NaT` registration timestamps in train/val; negative resolution durations (completion before registration) and missing completion timestamps are excluded from regression targets (`derive_resolution_frame`).

---

## 4. Datetime Bug Investigation

- **Affected files:** [`src/feature_engineering.py`](file:///d:/Consumer-Grievance-Intelligence-System/src/feature_engineering.py) (`add_causal_past_volume_features`) and [`src/inference.py`](file:///d:/Consumer-Grievance-Intelligence-System/src/inference.py) (`PastVolumeIndex.build`, `_ts_seconds`). [`src/duplicate_detection.py`](file:///d:/Consumer-Grievance-Intelligence-System/src/duplicate_detection.py) already used `.dt.total_seconds()` and was unified onto `timestamps_to_unix_seconds()`.
- **Root cause:** `combine_date_time` returns `datetime64[us]`. Calling `.astype("int64") // 10**9` divided microseconds by `10^9`, yielding **kiloseconds** (`1 unit = 1,000 s`). Thus, `w = 3600` searched `[t - 3,600,000 s, t)` (**1,000 hours = 41.67 days**), while `time_since_prev_section_min` divided kiloseconds by `60`, yielding `1/1000` of true minutes.
- **Correction:** `timestamps_to_unix_seconds()` converts tz-aware inputs to UTC, preserves naive local wall-clock timestamps relative to `1970-01-01`, and uses `(s_naive - pd.Timestamp("1970-01-01")).dt.total_seconds()` into `float64` (with `np.nan` for `NaT`).
- **Before vs. After Impact** (see [`old_vs_corrected_feature_comparison.csv`](file:///d:/Consumer-Grievance-Intelligence-System/reports/phase4/old_vs_corrected_feature_comparison.csv)):

| Feature | % Rows Changed | Old Mean | Corrected Mean | Old Max | Corrected Max |
|---|---:|---:|---:|---:|---:|
| `prev_15m_section` | 99.97% | 210.35 | 0.88 | 1,526.0 | 80.0 |
| `prev_1h_section` | 99.96% | 773.03 | 2.57 | 5,078.0 | 192.0 |
| `prev_6h_section` | 99.91% | 2,602.94 | 8.68 | 16,376.0 | 293.0 |
| `prev_24h_section` | 99.81% | 2,657.05 | 24.69 | 17,787.0 | 478.0 |
| `prev_1h_subdiv` | 99.99% | 2,870.69 | 6.21 | 11,788.0 | 219.0 |
| `prev_1h_division` | 99.99% | 7,868.01 | 14.29 | 25,778.0 | 243.0 |
| `time_since_prev_section_min` | 99.86% | 0.15 min | 129.79 min | 19.03 min | 10,080.00 min |

All causal validation checks passed (`reports/phase4/causal_feature_validation.json`): 0 negative counts, strict monotonicity (`15m <= 1h <= 6h <= 24h`), and `prev_1h_section_same_source <= prev_1h_section`.

---

## 5. Leakage Prevention

- `select_intake_features()` and `assert_no_leakage()` block all `FORBIDDEN_FEATURE_COLUMNS` (`complaint_id`, `complaint_type`, `complaint_sub_type`, `complaint_status`, `completion_by_date`, `completion_time`, `office_that_resolved_it`).
- Causal past-volume features use `np.searchsorted(..., side="left")` so neither the current complaint nor same-second/future complaints are included.
- Train/validation separation is strictly chronological; calibration multipliers and emergency thresholds are tuned on an internal train-tail split (`cutoff_date="2025-10-15"`), never on `val` or `test`.
- Hidden `test_complaints.parquet` is never used for training, tuning, or model selection.

---

## 6. Model Performance (Chronological Validation Split, n = 91,685)

| Task | Previous Phase 2/3 Model | Corrected Phase 4 Model | Main Metric | Change |
|---|---|---|---|---|
| Complaint Classification | CatBoost (`v3`, P2) / XGBoost (`v3`, P3) | **XGBoost** (`tempered_sqrt`, `v3_fixed_ts`) | Macro-F1: **0.4525** (Acc: **0.6896**) | **+0.0032** vs P3 XGB (`0.4493`); **-0.0086** vs P2 CatBoost (`0.4611`); Acc **+0.0119** vs P2 |
| Office Routing | LightGBM Cal (`v3`, P2) | **LightGBM Cal** (`direct_tail_cal`, `v3_fixed_ts`) | Macro-F1: **0.7445** (Acc: **0.9849**) | **-0.0100** vs P2 (`0.7545`); *(Phase 4 XGBoost comparison achieved Macro-F1 **0.7533**, Acc **0.9871**)* |
| Emergency Detection | CatBoost Unweighted (`th=0.19`, P2) | **CatBoost Unweighted** (`th=0.200`, `v3_fixed_ts`) | PR-AUC: **0.1877** (ROC-AUC: **0.9360**) | **-0.0214** PR-AUC vs P2 (`0.2091`); F1: **0.3371** vs `0.3547` |
| Resolution-Time Regression | CatBoost `log1p` (`v3`, P3) | **CatBoost `log1p`** (audited on `v3_fixed_ts`) | MAE: **117.64h** (MdAE: **35.35h**, R²: **0.2169**) | **+7.78h** MAE vs P3 (`109.86h`); **+0.0174** R² vs `0.1995` |

### Notes on Model Selection & Honest Trade-offs
- **Complaint Classification:** 7-class CatBoost timed out / exceeded practical memory budget on the 7.4 GB RAM machine (39 min in Phase 2, stalled >9.5 min in Phase 4); XGBoost (`tempered_sqrt`) completed in `658.1s` and improved both Macro-F1 (`0.4493 -> 0.4525`) and Accuracy (`0.6761 -> 0.6896`) over Phase 3 XGBoost. Emergency per-class F1 in the 7-class model is `0.2320` (P=`0.2109`, R=`0.2578`).
- **Office Routing:** `office_direct_lightgbm_cal` achieved `Billing Group` F1=`0.3339` (P=`0.3374`, R=`0.3305`, support=835), `Meter Management Group` F1=`0.9033` (P=`0.8967`, R=`0.9100`, support=5,225), and `Section Office` F1=`0.9962` (support=85,625). In Phase 4 comparison, `office_direct_xgboost` achieved Macro-F1=`0.7533` and Accuracy=`0.9871`.
- **Emergency Detection:** With true 1h/24h windows (instead of accidental 41.67-day section volume), PR-AUC shifted from `0.2091` to `0.1877` (ROC-AUC `0.9360`). At train-tail threshold `0.200`: TP=`60`, FP=`71`, FN=`165`, TN=`91,389` (P=`0.4580`, R=`0.2667`, F1=`0.3371`). **Not safe for autonomous emergency triage**; intended only for human-in-the-loop prioritization.

---

## 7. SLA Monitoring Results

- **Rules parsed:** 14 rules across `hours`, `calendar_days`, and `working_days` (header/section rows excluded).
- **Ambiguity:** In the 91,685-row validation split (`reports/p3_sla_module_report.json`), `81,953` rows (`89.39%`) have `ambiguous` match status (`90,724` rows flagged with multiple candidate rules) and `225` rows (`0.25%`) are `unmatched` (all 225 `Emergency` complaints). Ambiguous rules are explicitly preserved rather than arbitrarily collapsed.
- **Validation outcomes:** `67,382` resolved within SLA, `24,006` resolved after SLA, `72` overdue, `225` no applicable rule.
- **Limitation:** Working days are modeled as Monday–Saturday (`Mon=0..Sat=5`); no utility/state public-holiday calendar is present in the source dataset.

---

## 8. Duplicate & Outage Detection Results

- **Duplicate Detection (`reports/phase4/duplicate_validation.json`):**
  - Synthetic tests: 10-min pair clustered (`1` cluster, reproducible confidence); 75-min pair not clustered (`0`); cross-section pair not clustered (`0`); 10×10-min chaining test split into bounded clusters with `max_span = 60.0 min <= 60.0 min`.
  - Validation data: `10,332` probable duplicate clusters (`26,565` complaints, `28.97%` of val). Outputs are heuristic candidates, never confirmed duplicates.
- **Outage Detection (`reports/phase4/outage_validation.json`):**
  - Synthetic tests: sudden 20-event burst flagged by trailing z/MAD (`True`); naturally high-volume 20-event/week baseline NOT flagged by z/MAD (`False`).
  - Validation data: `156` section-level candidate outage alerts in the validation window (`143` multi-method, `13` rule-only).

---

## 9. Inference Validation

Verified in [`tests/test_inference_consistency.py`](file:///d:/Consumer-Grievance-Intelligence-System/tests/test_inference_consistency.py) on a 6-row edge batch (normal, emergency-like, missing optional fields, identical timestamps, cross-section, pre-history `2020-01-01`):
- Training and inference feature columns, order, and dtypes match `models/inference_assets.joblib`.
- Zero forbidden columns present.
- All probabilities finite, in `[0, 1]`, and sum to `1.0`; resolution hours finite and `>= 0`.

---

## 10. Automated Testing

Executed `python -m pytest -v` after final edits and model promotion:
- **Collected:** 36 tests across 7 files (`test_datetime_conversion.py`, `test_causal_features.py`, `test_inference_consistency.py`, `test_sla_monitor.py`, `test_duplicate_detection.py`, `test_outage_detection.py`, `test_resolution_regressor.py`, `test_phase3.py`).
- **Passed:** **36 / 36** (`0` failed, `0` skipped).
- **Warnings:** 216 pandas deprecation warnings (`Series.dt.dayofweek` / `Timestamp.dayofweek` and `Categorical` unseen category casting).

---

## 11. Performance & Resource Usage (`reports/phase4/performance_audit.json`)

- **Model & index load time:** `1.199 s`
- **Single-row end-to-end latency:** `1,030.23 ms`
- **100-row batch end-to-end latency:** `1,148.49 ms`
- **Artifact sizes:** `best_complaint_classifier.joblib` (`11.61 MB`), `best_office_router.joblib` (`3.36 MB`), `best_emergency_detector.joblib` (`2.21 MB`), `best_resolution_regressor.joblib` (`6.66 MB`), `inference_assets.joblib` (`0.02 MB`), `past_volume_index.joblib` (`43.99 MB`).

---

## 12. Known Limitations

1. **Windows Application Control:** Blocks `sklearn.metrics._middle_term_computer` and `sklearn.ensemble` native binaries; `src/metrics_lite.py` provides pure NumPy/Pandas metrics.
2. **Low-RAM CatBoost 7-Class Constraint:** 7-class CatBoost exceeds practical runtime/memory limits on 7.4 GB RAM; XGBoost (`tempered_sqrt`) is used for complaint classification.
3. **Resolution Regressor Artifact:** `best_resolution_regressor.joblib` was retained from Phase 3 and audited on corrected features (`MAE=117.64h`, `R²=0.2169`); retraining it on corrected features is recommended if full feature-artifact alignment is desired for Phase 5.
4. **Emergency Recall:** At `th=0.200`, recall is `26.67%` (`PR-AUC=0.1877`) due to `0.25%` base rate and absence of free-text complaint descriptions.
5. **SLA Working Days:** No public-holiday calendar is available; Mondays–Saturdays are treated as working days.

---

## 13. Final Readiness Assessment

| Module | Status |
|---|---|
| Datetime Conversion & Causal Features | **PASS** |
| Inference Pipeline & Schema Consistency | **PASS** |
| Complaint Classification (7-class) | **PASS WITH LIMITATIONS** |
| Office Routing (3-class) | **PASS WITH LIMITATIONS** |
| Emergency Detection (Binary) | **PASS WITH LIMITATIONS** |
| Resolution-Time Regression | **PASS WITH LIMITATIONS** |
| SLA Monitoring Engine | **PASS WITH LIMITATIONS** |
| Duplicate Detection | **PASS WITH LIMITATIONS** |
| Outage-Cluster Detection | **PASS WITH LIMITATIONS** |
| Streamlit Control-Room Dashboard | **PASS WITH LIMITATIONS** |

---

## 14. Reproducibility (PowerShell)

```powershell
# 1. Install dependencies
pip install -r requirements.txt streamlit

# 2. Load / verify dataset caches
python -m src.data_loader --download

# 3. Run full Phase 4 regression test suite
python -m pytest -v

# 4. Run Phase 3/4 modules
python run_phase3.py --step all

# 5. Launch Control-Room Dashboard (must use python -m streamlit)
python -m streamlit run app/streamlit_app.py
```
