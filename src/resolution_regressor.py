"""Phase 3 Module A — Resolution-time (hours) regression pipeline.

Predicts complaint resolution duration in hours using STRICTLY intake-time features
(the same leakage-safe v3_past_volume feature set used by the Phase-2 classifiers).

Leakage safeguards
------------------
* Features come only from `build_intake_features_v2` + `add_causal_past_volume_features`
  (registration timestamp, channel, geo hierarchy, tariff category, segment, and
  strictly-past rolling complaint volumes).
* `completion_by_date`, `completion_time`, `complaint_status`, `complaint_type`,
  `complaint_sub_type`, and `office_that_resolved_it` are NEVER used as features.
* The target (resolution hours) is derived from completion timestamps for TRAINING
  AND EVALUATION ONLY.
* Model selection uses the official chronological validation split (Dec 2025–Jan 2026);
  the hidden test split is never touched.

Data-cleaning decisions (documented in reports/p3_resolution_data_quality.json)
------------------------------------------------------------------------------
* Rows with missing/invalid registration or completion timestamps are dropped.
* Negative durations (completion before registration — clock/data errors) are
  dropped; their count is reported per split.
* The target is heavily right-skewed (median ~25h, p99 ~2457h, max ~12175h), so all
  models are trained on `log1p(hours)` and predictions are inverse-transformed with
  `expm1`, clipped at 0. Metrics are reported on the original hour scale.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any, Optional

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostRegressor, Pool

from src.config import (
    MODELS_DIR,
    RANDOM_STATE,
    REPORTS_DIR,
    TARGET_COMPLAINT_TYPE,
)
from src.data_loader import load_train, load_val
from src.feature_engineering import (
    add_causal_past_volume_features,
    build_category_frame_for_boosting,
    build_intake_features_v2,
    get_feature_columns,
)
from src.metrics_lite import (
    mean_absolute_error,
    median_absolute_error,
    r2_score,
    root_mean_squared_error,
)
from src.preprocessing import combine_date_time, compute_resolution_hours

logger = logging.getLogger(__name__)

RESOLUTION_COMPARISON_CSV = REPORTS_DIR / "p3_resolution_model_comparison.csv"
MAX_TRAIN_HOURS_CAP = None  # no cap: log1p target handles the long tail; documented


def derive_resolution_frame(df: pd.DataFrame, split_name: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Attach `resolution_hours` and a cleaning audit to a raw split DataFrame."""
    out = df.copy()
    out["registered_at"] = combine_date_time(out["complaint_date"], out["complaint_time"])
    out["completed_at"] = combine_date_time(out["completion_by_date"], out["completion_time"])
    out["resolution_hours"] = compute_resolution_hours(out)

    n_total = len(out)
    n_missing_ts = int((out["registered_at"].isna() | out["completed_at"].isna()).sum())
    n_missing_target = int(out["resolution_hours"].isna().sum())
    n_negative = int((out["resolution_hours"] < 0).sum())
    valid = out["resolution_hours"].notna() & (out["resolution_hours"] >= 0)

    audit = {
        "split": split_name,
        "rows_total": int(n_total),
        "missing_registration_or_completion_ts": n_missing_ts,
        "missing_resolution_hours": n_missing_target,
        "negative_resolution_hours_dropped": n_negative,
        "zero_resolution_hours": int((out["resolution_hours"] == 0).sum()),
        "rows_used": int(valid.sum()),
        "duration_hours": {
            "min": round(float(out.loc[valid, "resolution_hours"].min()), 4),
            "p50": round(float(out.loc[valid, "resolution_hours"].median()), 4),
            "p90": round(float(out.loc[valid, "resolution_hours"].quantile(0.90)), 4),
            "p95": round(float(out.loc[valid, "resolution_hours"].quantile(0.95)), 4),
            "p99": round(float(out.loc[valid, "resolution_hours"].quantile(0.99)), 4),
            "max": round(float(out.loc[valid, "resolution_hours"].max()), 4),
        },
        "cleaning_decisions": [
            "Dropped rows with missing/invalid registration or completion timestamps.",
            "Dropped rows with negative resolution durations (completion before registration).",
            "Kept zero-duration rows (same-minute resolution).",
            "No upper cap applied: target is modelled as log1p(hours) to absorb the heavy right tail.",
        ],
    }
    return out.loc[valid].reset_index(drop=True), audit


def _reg_metrics(y_true_h: np.ndarray, y_pred_h: np.ndarray) -> dict[str, float]:
    return {
        "mae_hours": round(mean_absolute_error(y_true_h, y_pred_h), 4),
        "median_ae_hours": round(median_absolute_error(y_true_h, y_pred_h), 4),
        "rmse_hours": round(root_mean_squared_error(y_true_h, y_pred_h), 4),
        "r2": round(r2_score(y_true_h, y_pred_h), 4),
    }


def _per_type_metrics(
    df_val: pd.DataFrame, y_true_h: np.ndarray, y_pred_h: np.ndarray
) -> dict[str, dict[str, float]]:
    """Error metrics grouped by the TRUE complaint type (evaluation only)."""
    work = pd.DataFrame(
        {
            "type": df_val[TARGET_COMPLAINT_TYPE].to_numpy(),
            "abs_err": np.abs(y_true_h - y_pred_h),
            "sq_err": (y_true_h - y_pred_h) ** 2,
        }
    )
    out: dict[str, dict[str, float]] = {}
    for t, g in work.groupby("type"):
        n = len(g)
        out[str(t)] = {
            "n": int(n),
            "mae_hours": round(float(g["abs_err"].mean()), 4),
            "median_ae_hours": round(float(g["abs_err"].median()), 4),
            "rmse_hours": round(float(np.sqrt(g["sq_err"].mean())), 4),
        }
    return out


def _catboost_reg_frame(X_raw: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    df = X_raw.copy()
    num_cols, cat_cols = get_feature_columns(df)
    for c in cat_cols:
        df[c] = df[c].fillna("MISSING").astype(str)
    for c in num_cols:
        med = float(df[c].median()) if df[c].notna().any() else 0.0
        df[c] = df[c].fillna(med).astype("float32")
    return df, cat_cols


def run_resolution_regression(
    train_df: Optional[pd.DataFrame] = None,
    val_df: Optional[pd.DataFrame] = None,
) -> dict[str, Any]:
    """Train & compare regressors; persist the best bundle + reports."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    train_df = load_train() if train_df is None else train_df
    val_df = load_val() if val_df is None else val_df

    # ---- Target derivation + cleaning audit ---------------------------------
    tr, audit_tr = derive_resolution_frame(train_df, "train")
    va, audit_va = derive_resolution_frame(val_df, "val")
    quality_path = REPORTS_DIR / "p3_resolution_data_quality.json"
    with open(quality_path, "w", encoding="utf-8") as fh:
        json.dump({"train": audit_tr, "val": audit_va}, fh, indent=2)
    logger.info("Resolution data-quality audit -> %s", quality_path)

    y_tr_h = tr["resolution_hours"].to_numpy(dtype=np.float64)
    y_va_h = va["resolution_hours"].to_numpy(dtype=np.float64)
    y_tr_log = np.log1p(y_tr_h)

    # ---- Leakage-safe intake features (v3, identical to Phase-2 winners) ----
    logger.info("Building v2/v3 intake features for resolution regression...")
    X_tr_v2 = build_intake_features_v2(tr, include_raw_month=False)
    X_va_v2 = build_intake_features_v2(va, include_raw_month=False)
    X_tr_raw, X_va_raw = add_causal_past_volume_features(X_tr_v2, tr, X_va_v2, va)

    X_tr_cat, X_va_cat, cat_cols = build_category_frame_for_boosting(X_tr_raw, X_va_raw)
    cb_tr, cb_cats = _catboost_reg_frame(X_tr_raw)
    cb_va, _ = _catboost_reg_frame(X_va_raw)

    results: list[dict[str, Any]] = []
    best: dict[str, Any] = {"mae_hours": float("inf"), "model_name": None}

    def _eval_and_track(
        name: str,
        model_kind: str,
        artifact: Any,
        extra: dict[str, Any],
        predict_fn,
        fit_s: float,
        pred_s: float,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        pred_log = predict_fn()
        pred_s = time.perf_counter() - t0
        pred_h = np.clip(np.expm1(np.asarray(pred_log, dtype=np.float64)), 0.0, None)
        metrics = _reg_metrics(y_va_h, pred_h)
        row = {
            "task": "resolution_hours",
            "model": name,
            "feature_config": "v3_past_volume",
            "target_transform": "log1p",
            **metrics,
            "fit_seconds": round(fit_s, 2),
            "predict_seconds": round(pred_s, 2),
        }
        results.append(row)
        logger.info(
            "[resolution | %s] MAE=%.2f h | MdAE=%.2f h | RMSE=%.2f h | R2=%.4f (fit %.0fs)",
            name, metrics["mae_hours"], metrics["median_ae_hours"],
            metrics["rmse_hours"], metrics["r2"], fit_s,
        )
        if metrics["mae_hours"] < best["mae_hours"]:
            best.update(
                {
                    "mae_hours": metrics["mae_hours"],
                    "model_name": name,
                    "artifact": artifact,
                    "extra": extra,
                    "val_metrics": metrics,
                    "predict_fn": predict_fn,
                }
            )
        return row

    # ---- 1. Dummy baseline (median of log-target) ----------------------------
    median_log = float(np.median(y_tr_log))
    t0 = time.perf_counter()
    fit_s = time.perf_counter() - t0
    _eval_and_track(
        "dummy_median_log", "dummy", {"median_log": median_log}, {"type": "dummy"},
        lambda: np.full(len(y_va_h), median_log), fit_s, 0.0,
    )

    # ---- 2. LightGBM ----------------------------------------------------------
    logger.info("Training LightGBM regressor (log1p target)...")
    t0 = time.perf_counter()
    lgb_reg = lgb.LGBMRegressor(
        objective="regression",
        n_estimators=500,
        learning_rate=0.05,
        num_leaves=63,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        min_child_samples=40,
        reg_alpha=0.5,
        reg_lambda=1.0,
        n_jobs=-1,
        random_state=RANDOM_STATE,
        verbose=-1,
    )
    lgb_reg.fit(X_tr_cat, y_tr_log)
    fit_s = time.perf_counter() - t0
    _eval_and_track(
        "lightgbm", "lgbm", lgb_reg, {"type": "lgbm", "cats": cat_cols},
        lambda: lgb_reg.predict(X_va_cat), fit_s, 0.0,
    )

    # ---- 3. XGBoost -----------------------------------------------------------
    logger.info("Training XGBoost regressor (log1p target)...")
    t0 = time.perf_counter()
    xgb_reg = xgb.XGBRegressor(
        tree_method="hist",
        enable_categorical=True,
        max_cat_to_onehot=4,
        n_estimators=400,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=5,
        reg_alpha=0.5,
        reg_lambda=1.5,
        n_jobs=-1,
        random_state=RANDOM_STATE,
        eval_metric="rmse",
    )
    xgb_reg.fit(X_tr_cat, y_tr_log)
    fit_s = time.perf_counter() - t0
    _eval_and_track(
        "xgboost", "xgb", xgb_reg, {"type": "xgb"},
        lambda: xgb_reg.predict(X_va_cat), fit_s, 0.0,
    )

    # ---- 4. CatBoost ----------------------------------------------------------
    logger.info("Training CatBoost regressor (log1p target, native categoricals)...")
    t0 = time.perf_counter()
    try:
        cb_reg = CatBoostRegressor(
            loss_function="RMSE",
            iterations=400,
            learning_rate=0.08,
            depth=6,
            l2_leaf_reg=5.0,
            random_seed=RANDOM_STATE,
            thread_count=-1,
            verbose=False,
        )
        cb_reg.fit(Pool(cb_tr, label=y_tr_log, cat_features=cb_cats))
        fit_s = time.perf_counter() - t0
        _eval_and_track(
            "catboost", "catboost", cb_reg, {"type": "catboost", "cats": cb_cats},
            lambda: cb_reg.predict(Pool(cb_va, cat_features=cb_cats)), fit_s, 0.0,
        )
    except Exception as exc:  # noqa: BLE001 - e.g. OOM under memory pressure
        logger.warning("CatBoost regressor failed (%s); continuing without it", exc)

    # ---- Reports ----------------------------------------------------------------
    cmp_df = pd.DataFrame(results).sort_values("mae_hours")
    cmp_df.to_csv(RESOLUTION_COMPARISON_CSV, index=False)
    logger.info("Saved resolution comparison -> %s", RESOLUTION_COMPARISON_CSV)

    # Per-type errors for the best model
    best_pred_log = best["predict_fn"]()
    best_pred_h = np.clip(np.expm1(np.asarray(best_pred_log, dtype=np.float64)), 0.0, None)
    per_type = _per_type_metrics(va, y_va_h, best_pred_h)

    # Prediction-vs-actual diagnostic deciles on log scale
    diag = pd.DataFrame(
        {
            "actual_hours": y_va_h,
            "pred_hours": best_pred_h,
            "abs_err_hours": np.abs(y_va_h - best_pred_h),
            "complaint_type": va[TARGET_COMPLAINT_TYPE].to_numpy(),
        }
    )
    diag["actual_decile"] = pd.qcut(diag["actual_hours"], 10, labels=False, duplicates="drop")
    decile_tbl = (
        diag.groupby("actual_decile")
        .agg(
            n=("actual_hours", "size"),
            actual_median_h=("actual_hours", "median"),
            pred_median_h=("pred_hours", "median"),
            mae_h=("abs_err_hours", "mean"),
        )
        .reset_index()
    )

    report = {
        "best_model": best["model_name"],
        "feature_config": "v3_past_volume",
        "target_transform": "log1p_hours",
        "val_metrics_overall": best["val_metrics"],
        "val_metrics_by_complaint_type": per_type,
        "decile_diagnostics": decile_tbl.round(4).to_dict(orient="records"),
        "all_model_results": results,
        "leakage_notes": [
            "No completion timestamps, status, type, sub-type, or resolving office used as features.",
            "Past-volume features are strictly causal (searchsorted side='left').",
            "Validation = official chronological val split; test split untouched.",
        ],
        "limitations": [
            "sklearn RandomForest/ExtraTrees unavailable: Application Control blocks sklearn native binaries; GBDT trio + dummy baseline compared instead.",
            "Resolution time is only partially predictable from intake fields; long administrative tails dominate RMSE.",
        ],
    }
    report_path = REPORTS_DIR / "p3_resolution_regression_report.json"
    with open(report_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    logger.info("Saved resolution report -> %s", report_path)

    bundle = {
        "model_name": best["model_name"],
        "feature_config": "v3_past_volume",
        "target_transform": "log1p",
        "model": best["artifact"],
        "extra": best["extra"],
        "val_metrics": best["val_metrics"],
    }
    best_path = MODELS_DIR / "best_resolution_regressor.joblib"
    joblib.dump(bundle, best_path)
    logger.info("Saved best resolution regressor (%s) -> %s", best["model_name"], best_path)

    return {"best_model": best["model_name"], "val_metrics": best["val_metrics"], "best_path": str(best_path)}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    run_resolution_regression()
