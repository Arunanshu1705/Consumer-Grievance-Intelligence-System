"""Phase 2: Dedicated binary Emergency & safety-critical complaint detection."""

from __future__ import annotations

import logging
import time
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier, Pool
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline

from src.config import (
    EMERGENCY_CLASS,
    MODELS_DIR,
    PLOTS_DIR,
    RANDOM_STATE,
    REPORTS_DIR,
    TARGET_COMPLAINT_TYPE,
)
from src.evaluation import save_confusion_matrix_plot, save_metrics_json
from src.feature_engineering import (
    build_category_frame_for_boosting,
    build_linear_preprocessor,
    fit_ordinal_encode,
    get_feature_columns,
)
from src.phase2_utils import (
    evaluate_binary_detector,
    make_internal_temporal_split,
    metrics_to_comparison_row,
    save_pr_curve_plot,
    upsert_comparison_rows,
)

logger = logging.getLogger(__name__)


def _best_f1_threshold(y_true: np.ndarray, probs: np.ndarray) -> tuple[float, float]:
    """Find probability threshold maximizing F1 on the given (train-tail) split."""
    grid = np.linspace(0.01, 0.90, 90)
    best_th, best_f1 = 0.5, -1.0
    for th in grid:
        score = f1_score(y_true, (probs >= th).astype(int), zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_th = float(th)
    return round(best_th, 3), float(best_f1)


def run_emergency_detection_experiments(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    X_tr_v1: pd.DataFrame,
    X_va_v1: pd.DataFrame,
    X_tr_raw: pd.DataFrame,
    X_va_raw: pd.DataFrame,
    feature_config: str,
) -> dict[str, Any]:
    """Compare binary Logistic Regression, RF, LightGBM, XGBoost, and CatBoost."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    y_tr = (train_df[TARGET_COMPLAINT_TYPE] == EMERGENCY_CLASS).astype(int).to_numpy()
    y_va = (val_df[TARGET_COMPLAINT_TYPE] == EMERGENCY_CLASS).astype(int).to_numpy()
    neg_pos_ratio = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))
    val_rate = float(y_va.mean())
    logger.info(
        "Emergency binary task | train pos=%d (%.3f%%) | val pos=%d (%.3f%%) | scale_pos_weight=%.1f",
        int(y_tr.sum()), y_tr.mean() * 100, int(y_va.sum()), val_rate * 100, neg_pos_ratio,
    )

    X_tr_cat, X_va_cat, _ = build_category_frame_for_boosting(X_tr_raw, X_va_raw)
    X_tr_ord, X_va_ord, _, vocab = fit_ordinal_encode(X_tr_raw, X_va_raw)

    fit_mask, hold_mask = make_internal_temporal_split(train_df, cutoff_date="2025-10-15")

    curves: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
    best: dict[str, Any] = {"pr_auc": -1.0, "model_name": None}

    def _record(
        name: str,
        feat_cfg: str,
        imb_tag: str,
        probs_va: np.ndarray,
        tuned_th: float,
        fit_s: float,
        pred_s: float,
        artifact: Any,
        extra: dict[str, Any],
    ) -> None:
        # Evaluate at BOTH default 0.50 and train-tail-tuned F1 threshold
        m_def = evaluate_binary_detector(y_va, probs_va, threshold=0.50, model_name=name, feature_config=feat_cfg, imbalance_strategy=f"{imb_tag}_th0.50")
        m_def["fit_seconds"] = round(fit_s, 2)
        m_def["predict_seconds"] = round(pred_s, 2)
        m_tuned = evaluate_binary_detector(y_va, probs_va, threshold=tuned_th, model_name=name, feature_config=feat_cfg, imbalance_strategy=f"{imb_tag}_tail_th{tuned_th:.2f}")
        m_tuned["fit_seconds"] = round(fit_s, 2)
        m_tuned["predict_seconds"] = round(pred_s, 2)

        logger.info(
            "[%s | %s] PR-AUC=%.4f ROC-AUC=%.4f | @0.50: P=%.4f R=%.4f F1=%.4f | @tail(%.2f): P=%.4f R=%.4f F1=%.4f",
            name, imb_tag, m_def["pr_auc"], m_def["roc_auc"],
            m_def["emergency_precision"], m_def["emergency_recall"], m_def["emergency_f1"],
            tuned_th,
            m_tuned["emergency_precision"], m_tuned["emergency_recall"], m_tuned["emergency_f1"],
        )

        slug = f"{name}__{imb_tag}"
        save_metrics_json(m_tuned, REPORTS_DIR / f"p2_emergency_{slug}.json")
        save_confusion_matrix_plot(
            m_tuned["confusion_matrix"],
            labels=["Non-Emergency", "Emergency"],
            output_path=PLOTS_DIR / f"cm_p2_emergency_{slug}.png",
            title=f"Emergency Detection — {name} (th={tuned_th:.2f}, Val)",
            normalize=False,
        )
        upsert_comparison_rows(
            [
                metrics_to_comparison_row(m_def, feat_cfg, f"{imb_tag}_th0.50", notes="default_threshold"),
                metrics_to_comparison_row(m_tuned, feat_cfg, f"{imb_tag}_tail_th{tuned_th:.2f}", notes="threshold_fit_on_train_tail"),
            ]
        )
        curves[f"{name} ({imb_tag})"] = (y_va, probs_va, m_def["pr_auc"])
        if m_def["pr_auc"] > best["pr_auc"]:
            best.update(
                {
                    "pr_auc": m_def["pr_auc"],
                    "roc_auc": m_def["roc_auc"],
                    "model_name": f"{name}__{imb_tag}",
                    "tuned_threshold": tuned_th,
                    "val_f1_at_tuned": m_tuned["emergency_f1"],
                    "val_precision_at_tuned": m_tuned["emergency_precision"],
                    "val_recall_at_tuned": m_tuned["emergency_recall"],
                    "artifact": artifact,
                    "extra": extra,
                    "feature_config": feat_cfg,
                }
            )

    # 1. Binary Logistic Regression (Phase 1 sparse OHE baseline)
    t0 = time.perf_counter()
    lr_pipe = Pipeline(
        steps=[
            ("preprocessor", build_linear_preprocessor()),
            ("classifier", LogisticRegression(class_weight="balanced", max_iter=500, random_state=RANDOM_STATE)),
        ]
    )
    lr_pipe.fit(X_tr_v1.iloc[fit_mask], y_tr[fit_mask])
    th_lr, _ = _best_f1_threshold(y_tr[hold_mask], lr_pipe.predict_proba(X_tr_v1.iloc[hold_mask])[:, 1])
    lr_pipe.fit(X_tr_v1, y_tr)
    fit_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    lr_probs = lr_pipe.predict_proba(X_va_v1)[:, 1]
    pred_s = time.perf_counter() - t1
    _record("emergency_logreg", "v1_phase1", "balanced", lr_probs, th_lr, fit_s, pred_s, lr_pipe, {"type": "sklearn_pipe"})

    # 2. Random Forest (balanced_subsample)
    t0 = time.perf_counter()
    rf_inner = RandomForestClassifier(
        n_estimators=120, max_depth=20, min_samples_leaf=4,
        class_weight="balanced_subsample", n_jobs=-1, random_state=RANDOM_STATE,
    )
    rf_inner.fit(X_tr_ord.iloc[fit_mask], y_tr[fit_mask])
    th_rf, _ = _best_f1_threshold(y_tr[hold_mask], rf_inner.predict_proba(X_tr_ord.iloc[hold_mask])[:, 1])

    rf = RandomForestClassifier(
        n_estimators=160, max_depth=20, min_samples_leaf=4,
        class_weight="balanced_subsample", n_jobs=-1, random_state=RANDOM_STATE,
    )
    rf.fit(X_tr_ord, y_tr)
    fit_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    rf_probs = rf.predict_proba(X_va_ord)[:, 1]
    pred_s = time.perf_counter() - t1
    _record("emergency_rf", feature_config, "balanced_subsample", rf_probs, th_rf, fit_s, pred_s, rf, {"type": "ord", "vocab": vocab})

    # 3. LightGBM (unweighted vs tempered sqrt scale_pos_weight)
    for tag, spw in [("unweighted", 1.0), ("sqrt_spw", float(np.sqrt(neg_pos_ratio)))]:
        t0 = time.perf_counter()
        lgb_in = lgb.LGBMClassifier(
            objective="binary", n_estimators=300, learning_rate=0.05, num_leaves=63,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8, min_child_samples=30,
            scale_pos_weight=spw, n_jobs=-1, random_state=RANDOM_STATE, verbose=-1,
        )
        lgb_in.fit(X_tr_cat.iloc[fit_mask], y_tr[fit_mask])
        th_l, _ = _best_f1_threshold(y_tr[hold_mask], lgb_in.predict_proba(X_tr_cat.iloc[hold_mask])[:, 1])

        lgb_f = lgb.LGBMClassifier(
            objective="binary", n_estimators=350, learning_rate=0.05, num_leaves=63,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8, min_child_samples=30,
            scale_pos_weight=spw, n_jobs=-1, random_state=RANDOM_STATE, verbose=-1,
        )
        lgb_f.fit(X_tr_cat, y_tr)
        fit_s = time.perf_counter() - t0
        t1 = time.perf_counter()
        lgb_probs = lgb_f.predict_proba(X_va_cat)[:, 1]
        pred_s = time.perf_counter() - t1
        _record("emergency_lightgbm", feature_config, tag, lgb_probs, th_l, fit_s, pred_s, lgb_f, {"type": "lgbm"})

    # 4. XGBoost (unweighted vs sqrt_spw)
    for tag, spw in [("unweighted", 1.0), ("sqrt_spw", float(np.sqrt(neg_pos_ratio)))]:
        t0 = time.perf_counter()
        xgb_in = xgb.XGBClassifier(
            objective="binary:logistic", tree_method="hist", enable_categorical=True,
            max_cat_to_onehot=4, n_estimators=300, learning_rate=0.05, max_depth=6,
            subsample=0.8, colsample_bytree=0.8, scale_pos_weight=spw,
            n_jobs=-1, random_state=RANDOM_STATE, eval_metric="aucpr",
        )
        xgb_in.fit(X_tr_cat.iloc[fit_mask], y_tr[fit_mask])
        th_x, _ = _best_f1_threshold(y_tr[hold_mask], xgb_in.predict_proba(X_tr_cat.iloc[hold_mask])[:, 1])

        xgb_f = xgb.XGBClassifier(
            objective="binary:logistic", tree_method="hist", enable_categorical=True,
            max_cat_to_onehot=4, n_estimators=350, learning_rate=0.05, max_depth=6,
            subsample=0.8, colsample_bytree=0.8, scale_pos_weight=spw,
            n_jobs=-1, random_state=RANDOM_STATE, eval_metric="aucpr",
        )
        xgb_f.fit(X_tr_cat, y_tr)
        fit_s = time.perf_counter() - t0
        t1 = time.perf_counter()
        xgb_probs = xgb_f.predict_proba(X_va_cat)[:, 1]
        pred_s = time.perf_counter() - t1
        _record("emergency_xgboost", feature_config, tag, xgb_probs, th_x, fit_s, pred_s, xgb_f, {"type": "xgb"})

    # 5. CatBoost (unweighted vs Balanced)
    cb_tr = X_tr_raw.copy()
    cb_va = X_va_raw.copy()
    num_cols, cb_cats = get_feature_columns(cb_tr)
    for c in cb_cats:
        cb_tr[c] = cb_tr[c].fillna("MISSING").astype(str)
        cb_va[c] = cb_va[c].fillna("MISSING").astype(str)
    for c in num_cols:
        med = float(cb_tr[c].median()) if cb_tr[c].notna().any() else 0.0
        cb_tr[c] = cb_tr[c].fillna(med).astype("float32")
        cb_va[c] = cb_va[c].fillna(med).astype("float32")

    for tag, acw in [("unweighted", None), ("balanced", "Balanced")]:
        t0 = time.perf_counter()
        kw_in: dict[str, Any] = dict(
            loss_function="Logloss", iterations=220, learning_rate=0.08, depth=6,
            max_ctr_complexity=1, one_hot_max_size=10,
            random_seed=RANDOM_STATE, thread_count=-1, verbose=False,
        )
        if acw:
            kw_in["auto_class_weights"] = acw
        cb_in = CatBoostClassifier(**kw_in)
        cb_in.fit(Pool(cb_tr.iloc[fit_mask], label=y_tr[fit_mask], cat_features=cb_cats))
        th_c, _ = _best_f1_threshold(
            y_tr[hold_mask],
            cb_in.predict_proba(Pool(cb_tr.iloc[hold_mask], cat_features=cb_cats))[:, 1],
        )

        kw_f = dict(kw_in, iterations=280)
        cb_f = CatBoostClassifier(**kw_f)
        cb_f.fit(Pool(cb_tr, label=y_tr, cat_features=cb_cats))
        fit_s = time.perf_counter() - t0
        t1 = time.perf_counter()
        cb_probs = cb_f.predict_proba(Pool(cb_va, cat_features=cb_cats))[:, 1]
        pred_s = time.perf_counter() - t1
        _record("emergency_catboost", feature_config, tag, cb_probs, th_c, fit_s, pred_s, cb_f, {"type": "catboost", "cats": cb_cats})

    save_pr_curve_plot(
        curves,
        output_path=PLOTS_DIR / "emergency_pr_curves.png",
        baseline_rate=val_rate,
    )

    best_path = MODELS_DIR / "best_emergency_detector.joblib"
    joblib.dump(
        {
            "model_name": best["model_name"],
            "feature_config": best["feature_config"],
            "pr_auc": best["pr_auc"],
            "roc_auc": best["roc_auc"],
            "tuned_threshold": best["tuned_threshold"],
            "model": best["artifact"],
            "extra": best["extra"],
        },
        best_path,
    )
    logger.info(
        "Saved best Emergency detector (%s, PR-AUC=%.4f, tuned_th=%.2f) -> %s",
        best["model_name"], best["pr_auc"], best["tuned_threshold"], best_path,
    )
    return {
        "best_model_name": best["model_name"],
        "pr_auc": best["pr_auc"],
        "roc_auc": best["roc_auc"],
        "tuned_threshold": best["tuned_threshold"],
        "val_f1_at_tuned": best["val_f1_at_tuned"],
        "best_path": str(best_path),
    }
