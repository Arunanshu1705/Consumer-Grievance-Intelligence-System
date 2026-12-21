"""Restore the Phase-2 "best" model bundles that Phase 2 would have saved.

The `models/` artifacts are git-ignored and were absent from this checkout, while
`reports/phase2_model_comparison.csv` preserves the verified experiment results.
This script re-trains ONLY the winning configurations (no re-run of the 51-experiment
sweep) and writes the same bundle format consumed downstream:

  - models/best_complaint_classifier.joblib  (catboost__tempered_sqrt, v3_past_volume)
  - models/best_office_router.joblib         (office_direct_lightgbm_cal, direct_tail_cal)
  - models/best_emergency_detector.joblib    (emergency_catboost__unweighted)

Selection follows the Phase-2 logic recorded in reports/phase2_model_comparison.csv
(macro_f1 for the two multiclass tasks, pr_auc for the binary emergency task).
Training uses train only; val is used solely to report the same published metrics.

Usage:
    python restore_models.py --only office emergency   # fast
    python restore_models.py --only complaint          # slow (~40 min CatBoost)
    python restore_models.py                           # all three
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool

from src.config import (
    EMERGENCY_CLASS,
    MODELS_DIR,
    RANDOM_STATE,
    REPORTS_DIR,
    TARGET_COMPLAINT_TYPE,
    TARGET_OFFICE,
)
from src.data_loader import load_train, load_val
from src.evaluation import evaluate_multiclass
from src.metrics_lite import f1_score
from src.feature_engineering import (
    add_causal_past_volume_features,
    build_category_frame_for_boosting,
    build_intake_features_v2,
    get_feature_columns,
)
from src.phase2_utils import (
    evaluate_binary_detector,
    get_class_weight_dict,
    make_internal_temporal_split,
    optimize_class_multipliers,
)

logger = logging.getLogger(__name__)

FEATURE_CONFIG = "v3_past_volume"


def _best_f1_threshold(y_true: np.ndarray, probs: np.ndarray) -> tuple[float, float]:
    """Identical to src.phase2_emergency._best_f1_threshold."""
    grid = np.linspace(0.01, 0.90, 90)
    best_th, best_f1 = 0.5, -1.0
    for th in grid:
        score = f1_score(y_true, (probs >= th).astype(int), zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_th = float(th)
    return round(best_th, 3), float(best_f1)


def _build_v3_features(train_df: pd.DataFrame, val_df: pd.DataFrame):
    logger.info("Building v2_cyclical + v3_past_volume features (train+val)...")
    X_tr_v2 = build_intake_features_v2(train_df, include_raw_month=False)
    X_va_v2 = build_intake_features_v2(val_df, include_raw_month=False)
    return add_causal_past_volume_features(X_tr_v2, train_df, X_va_v2, val_df)


def _catboost_frame(X_raw: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Prepare a CatBoost-ready frame (cats -> str, nums -> float32 imputed)."""
    df = X_raw.copy()
    num_cols, cat_cols = get_feature_columns(df)
    for c in cat_cols:
        df[c] = df[c].fillna("MISSING").astype(str)
    for c in num_cols:
        med = float(df[c].median()) if df[c].notna().any() else 0.0
        df[c] = df[c].fillna(med).astype("float32")
    return df, cat_cols


def restore_complaint_classifier(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    X_tr_raw: pd.DataFrame,
    X_va_raw: pd.DataFrame,
) -> dict[str, Any]:
    """Re-train catboost__tempered_sqrt (macro_f1=0.4611, Phase-2 winner)."""
    labels = sorted(train_df[TARGET_COMPLAINT_TYPE].dropna().unique().tolist())
    t_to_i = {l: i for i, l in enumerate(labels)}
    y_tr = train_df[TARGET_COMPLAINT_TYPE].map(t_to_i).to_numpy(dtype=np.int32)
    y_va = val_df[TARGET_COMPLAINT_TYPE].map(t_to_i).to_numpy(dtype=np.int32)

    cb_tr, cb_cats = _catboost_frame(X_tr_raw)
    cb_va, _ = _catboost_frame(X_va_raw)

    cw_dict = get_class_weight_dict(y_tr, "tempered", 0.5)
    clf = CatBoostClassifier(
        loss_function="MultiClass",
        iterations=400,
        learning_rate=0.08,
        depth=6,
        l2_leaf_reg=5.0,
        class_weights=[cw_dict[i] for i in range(len(labels))],
        random_seed=RANDOM_STATE,
        thread_count=-1,
        verbose=False,
    )
    t0 = time.perf_counter()
    clf.fit(Pool(cb_tr, label=y_tr, cat_features=cb_cats))
    fit_s = time.perf_counter() - t0
    logger.info("Complaint CatBoost fit finished in %.1fs", fit_s)

    probs = clf.predict_proba(Pool(cb_va, cat_features=cb_cats))
    metrics = evaluate_multiclass(
        y_true=[labels[i] for i in y_va],
        y_pred=[labels[i] for i in probs.argmax(axis=1)],
        labels=labels,
        emergency_label=EMERGENCY_CLASS,
        model_name="catboost",
        task_name=TARGET_COMPLAINT_TYPE,
    )
    logger.info(
        "Restored complaint classifier val metrics: Acc=%.4f Macro-F1=%.4f (published 0.6777/0.4611)",
        metrics["accuracy"], metrics["macro_f1"],
    )

    bundle = {
        "model_name": "catboost__tempered_sqrt",
        "feature_config": FEATURE_CONFIG,
        "labels": labels,
        "model": clf,
        "extra": {"type": "catboost", "cats": cb_cats},
        "val_macro_f1": metrics["macro_f1"],
    }
    path = MODELS_DIR / "best_complaint_classifier.joblib"
    joblib.dump(bundle, path)
    logger.info("Saved %s", path)
    return {"path": str(path), "val_macro_f1": metrics["macro_f1"]}


def restore_complaint_classifier_xgb(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    X_tr_raw: pd.DataFrame,
    X_va_raw: pd.DataFrame,
) -> dict[str, Any]:
    """Fallback: re-train xgboost__tempered_sqrt (macro_f1=0.4493, Phase-2 row 12).

    Used only when the CatBoost winner cannot be trained on this machine
    (Application Control / RAM constraints). Same v3 features, same eval split.
    """
    import xgboost as xgb

    from src.phase2_utils import compute_sample_weights

    labels = sorted(train_df[TARGET_COMPLAINT_TYPE].dropna().unique().tolist())
    t_to_i = {l: i for i, l in enumerate(labels)}
    y_tr = train_df[TARGET_COMPLAINT_TYPE].map(t_to_i).to_numpy(dtype=np.int32)
    y_va = val_df[TARGET_COMPLAINT_TYPE].map(t_to_i).to_numpy(dtype=np.int32)

    X_tr_cat, X_va_cat, _ = build_category_frame_for_boosting(X_tr_raw, X_va_raw)
    sw_temp = compute_sample_weights(y_tr, strategy="tempered", power=0.5)

    clf = xgb.XGBClassifier(
        objective="multi:softprob",
        num_class=len(labels),
        tree_method="hist",
        enable_categorical=True,
        max_cat_to_onehot=4,
        n_estimators=320,
        learning_rate=0.06,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=5,
        reg_alpha=0.5,
        reg_lambda=1.5,
        n_jobs=-1,
        random_state=RANDOM_STATE,
        eval_metric="mlogloss",
    )
    t0 = time.perf_counter()
    clf.fit(X_tr_cat, y_tr, sample_weight=sw_temp)
    fit_s = time.perf_counter() - t0
    probs = clf.predict_proba(X_va_cat)

    metrics = evaluate_multiclass(
        y_true=[labels[i] for i in y_va],
        y_pred=[labels[i] for i in probs.argmax(axis=1)],
        labels=labels,
        emergency_label=EMERGENCY_CLASS,
        model_name="xgboost",
        task_name=TARGET_COMPLAINT_TYPE,
    )
    metrics["fit_seconds"] = round(fit_s, 2)
    logger.info(
        "Fallback complaint classifier (xgboost__tempered_sqrt) val: Acc=%.4f Macro-F1=%.4f (published 0.6761/0.4493)",
        metrics["accuracy"], metrics["macro_f1"],
    )

    bundle = {
        "model_name": "xgboost__tempered_sqrt_FALLBACK",
        "feature_config": FEATURE_CONFIG,
        "labels": labels,
        "model": clf,
        "extra": {"type": "xgb"},
        "val_macro_f1": metrics["macro_f1"],
        "note": "Fallback artifact: Phase-2 winner (catboost__tempered_sqrt) could not be retrained on this machine; this is the next-best verified Phase-2 run.",
    }
    path = MODELS_DIR / "best_complaint_classifier.joblib"
    joblib.dump(bundle, path)
    logger.info("Saved %s", path)
    return {"path": str(path), "val_macro_f1": metrics["macro_f1"], "fallback": True}


def restore_office_router(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    X_tr_raw: pd.DataFrame,
    X_va_raw: pd.DataFrame,
) -> dict[str, Any]:
    """Re-train office_direct_lightgbm_cal / direct_tail_cal (macro_f1=0.7545)."""
    office_labels = sorted(train_df[TARGET_OFFICE].dropna().unique().tolist())
    type_labels = sorted(train_df[TARGET_COMPLAINT_TYPE].dropna().unique().tolist())
    o_to_i = {l: i for i, l in enumerate(office_labels)}
    t_to_i = {l: i for i, l in enumerate(type_labels)}
    y_tr_o = train_df[TARGET_OFFICE].map(o_to_i).to_numpy(dtype=np.int32)
    y_tr_t = train_df[TARGET_COMPLAINT_TYPE].map(t_to_i).to_numpy(dtype=np.int32)

    X_tr_cat, X_va_cat, _ = build_category_frame_for_boosting(X_tr_raw, X_va_raw)

    # P(office | type) transition matrix learned from train only
    ct = pd.crosstab(train_df[TARGET_COMPLAINT_TYPE], train_df[TARGET_OFFICE])
    ct = ct.reindex(index=type_labels, columns=office_labels, fill_value=0)
    row_sums = ct.sum(axis=1).replace(0, 1).to_numpy()[:, None]
    trans_matrix = (ct.to_numpy() / row_sums).astype(np.float64)

    # Train-tail multipliers fit strictly on train internal holdout (>=2025-10-15)
    fit_mask, hold_mask = make_internal_temporal_split(train_df, cutoff_date="2025-10-15")
    inner_dir = lgb.LGBMClassifier(
        objective="multiclass",
        num_class=len(office_labels),
        n_estimators=320,
        learning_rate=0.06,
        num_leaves=63,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        min_child_samples=40,
        n_jobs=-1,
        random_state=RANDOM_STATE,
        verbose=-1,
    )
    inner_dir.fit(X_tr_cat.iloc[fit_mask], y_tr_o[fit_mask])
    inner_probs = inner_dir.predict_proba(X_tr_cat.iloc[hold_mask])
    dir_mults = optimize_class_multipliers(inner_probs, y_tr_o[hold_mask], n_classes=len(office_labels), n_rounds=3)

    # Full-train direct LightGBM (unweighted)
    full_dir = lgb.LGBMClassifier(
        objective="multiclass",
        num_class=len(office_labels),
        n_estimators=350,
        learning_rate=0.06,
        num_leaves=63,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        min_child_samples=40,
        n_jobs=-1,
        random_state=RANDOM_STATE,
        verbose=-1,
    )
    t0 = time.perf_counter()
    full_dir.fit(X_tr_cat, y_tr_o)
    logger.info("Office direct LightGBM fit in %.1fs", time.perf_counter() - t0)

    y_va_o = val_df[TARGET_OFFICE].map(o_to_i).to_numpy(dtype=np.int32)
    va_probs = full_dir.predict_proba(X_va_cat)
    pred_idx = (va_probs * dir_mults[None, :]).argmax(axis=1)
    metrics = evaluate_multiclass(
        y_true=[office_labels[i] for i in y_va_o],
        y_pred=[office_labels[i] for i in pred_idx],
        labels=office_labels,
        emergency_label=None,
        model_name="office_direct_lightgbm_cal",
        task_name=TARGET_OFFICE,
    )
    logger.info(
        "Restored office router val metrics: Acc=%.4f Macro-F1=%.4f (published 0.9861/0.7545)",
        metrics["accuracy"], metrics["macro_f1"],
    )

    bundle = {
        "model_name": "office_direct_lightgbm_cal__direct_tail_cal",
        "feature_config": FEATURE_CONFIG,
        "office_labels": office_labels,
        "type_labels": type_labels,
        "trans_matrix": trans_matrix,
        "artifact": {"type": "direct_lgbm_cal", "model": full_dir, "multipliers": dir_mults},
        "val_macro_f1": metrics["macro_f1"],
    }
    path = MODELS_DIR / "best_office_router.joblib"
    joblib.dump(bundle, path)
    logger.info("Saved %s", path)
    return {"path": str(path), "val_macro_f1": metrics["macro_f1"]}


def restore_emergency_detector(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    X_tr_raw: pd.DataFrame,
    X_va_raw: pd.DataFrame,
) -> dict[str, Any]:
    """Re-train emergency_catboost__unweighted (PR-AUC=0.2091, Phase-2 winner)."""
    y_tr = (train_df[TARGET_COMPLAINT_TYPE] == EMERGENCY_CLASS).astype(int).to_numpy()
    y_va = (val_df[TARGET_COMPLAINT_TYPE] == EMERGENCY_CLASS).astype(int).to_numpy()

    cb_tr, cb_cats = _catboost_frame(X_tr_raw)
    cb_va, _ = _catboost_frame(X_va_raw)

    fit_mask, hold_mask = make_internal_temporal_split(train_df, cutoff_date="2025-10-15")

    cb_in = CatBoostClassifier(
        loss_function="Logloss", iterations=220, learning_rate=0.08, depth=6,
        max_ctr_complexity=1, one_hot_max_size=10,
        random_seed=RANDOM_STATE, thread_count=-1, verbose=False,
    )
    cb_in.fit(Pool(cb_tr.iloc[fit_mask], label=y_tr[fit_mask], cat_features=cb_cats))
    th_c, _ = _best_f1_threshold(
        y_tr[hold_mask],
        cb_in.predict_proba(Pool(cb_tr.iloc[hold_mask], cat_features=cb_cats))[:, 1],
    )

    cb_f = CatBoostClassifier(
        loss_function="Logloss", iterations=280, learning_rate=0.08, depth=6,
        max_ctr_complexity=1, one_hot_max_size=10,
        random_seed=RANDOM_STATE, thread_count=-1, verbose=False,
    )
    t0 = time.perf_counter()
    cb_f.fit(Pool(cb_tr, label=y_tr, cat_features=cb_cats))
    logger.info("Emergency CatBoost fit in %.1fs", time.perf_counter() - t0)

    cb_probs = cb_f.predict_proba(Pool(cb_va, cat_features=cb_cats))[:, 1]
    m_def = evaluate_binary_detector(y_va, cb_probs, threshold=0.50, model_name="emergency_catboost")
    logger.info(
        "Restored emergency detector val PR-AUC=%.4f (published 0.2091), tuned_th=%.2f",
        m_def["pr_auc"], th_c,
    )

    bundle = {
        "model_name": "emergency_catboost__unweighted",
        "feature_config": FEATURE_CONFIG,
        "pr_auc": m_def["pr_auc"],
        "roc_auc": m_def["roc_auc"],
        "tuned_threshold": th_c,
        "model": cb_f,
        "extra": {"type": "catboost", "cats": cb_cats},
    }
    path = MODELS_DIR / "best_emergency_detector.joblib"
    joblib.dump(bundle, path)
    logger.info("Saved %s", path)
    return {"path": str(path), "pr_auc": m_def["pr_auc"], "tuned_threshold": th_c}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    parser = argparse.ArgumentParser(description="Restore Phase-2 best model bundles.")
    parser.add_argument(
        "--only",
        nargs="+",
        choices=["complaint", "complaint_xgb", "office", "emergency"],
        default=["complaint", "office", "emergency"],
    )
    args = parser.parse_args()

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    train_df = load_train()
    val_df = load_val()

    need_v3 = bool({"complaint", "complaint_xgb", "office", "emergency"} & set(args.only))
    X_tr_raw = X_va_raw = None
    if need_v3:
        X_tr_raw, X_va_raw = _build_v3_features(train_df, val_df)

    results: dict[str, Any] = {}
    if "office" in args.only:
        results["office"] = restore_office_router(train_df, val_df, X_tr_raw, X_va_raw)
    if "emergency" in args.only:
        results["emergency"] = restore_emergency_detector(train_df, val_df, X_tr_raw, X_va_raw)
    if "complaint" in args.only:
        results["complaint"] = restore_complaint_classifier(train_df, val_df, X_tr_raw, X_va_raw)
    if "complaint_xgb" in args.only:
        results["complaint"] = restore_complaint_classifier_xgb(train_df, val_df, X_tr_raw, X_va_raw)

    summary_path = REPORTS_DIR / "phase2_models_restored.json"
    with open(summary_path, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, default=str)
    logger.info("Done. Summary -> %s", summary_path)


if __name__ == "__main__":
    main()
