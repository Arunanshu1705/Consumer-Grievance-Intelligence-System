"""Phase 2: Office routing investigation comparing 3 distinct strategies.

1. Direct 3-class office classification from intake features.
2. Predict 7-class complaint type, then map deterministically (learned from train).
3. Aggregate 7-class complaint-type probabilities via empirical P(office | type)
   transition matrix learned from train + calibrated/thresholded routing.
"""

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
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier

from src.config import (
    MODELS_DIR,
    PLOTS_DIR,
    RANDOM_STATE,
    REPORTS_DIR,
    TARGET_COMPLAINT_TYPE,
    TARGET_OFFICE,
)
from src.evaluation import (
    evaluate_multiclass,
    save_confusion_matrix_plot,
    save_metrics_json,
)
from src.feature_engineering import (
    build_category_frame_for_boosting,
    fit_ordinal_encode,
    get_feature_columns,
)
from src.phase2_utils import (
    compute_sample_weights,
    get_class_weight_dict,
    make_internal_temporal_split,
    metrics_to_comparison_row,
    optimize_class_multipliers,
    upsert_comparison_rows,
)

logger = logging.getLogger(__name__)


def _learn_type_to_office_matrix(
    train_df: pd.DataFrame,
    type_labels: list[str],
    office_labels: list[str],
) -> tuple[np.ndarray, dict[str, str]]:
    """Learn empirical conditional matrix P(office | complaint_type) from train ONLY."""
    ct = pd.crosstab(train_df[TARGET_COMPLAINT_TYPE], train_df[TARGET_OFFICE])
    ct = ct.reindex(index=type_labels, columns=office_labels, fill_value=0)
    row_sums = ct.sum(axis=1).replace(0, 1).to_numpy()[:, None]
    matrix = (ct.to_numpy() / row_sums).astype(np.float64)
    det_map = {
        type_labels[i]: office_labels[int(matrix[i].argmax())]
        for i in range(len(type_labels))
    }
    return matrix, det_map


def _save_office_result(
    metrics: dict[str, Any],
    office_labels: list[str],
    feature_config: str,
    strategy_tag: str,
    notes: str = "",
) -> None:
    slug = f"{metrics['model']}__{feature_config}__{strategy_tag}"
    save_metrics_json(metrics, REPORTS_DIR / f"p2_office_{slug}.json")
    save_confusion_matrix_plot(
        metrics["confusion_matrix"],
        labels=office_labels,
        output_path=PLOTS_DIR / f"cm_p2_office_{slug}.png",
        title=f"Office Routing — {metrics['model']} ({strategy_tag})",
        normalize=True,
    )
    upsert_comparison_rows(
        [
            metrics_to_comparison_row(
                metrics,
                feature_config=feature_config,
                imbalance_strategy=strategy_tag,
                notes=notes,
            )
        ]
    )


def run_office_routing_experiments(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    X_tr_raw: pd.DataFrame,
    X_va_raw: pd.DataFrame,
    feature_config: str,
) -> dict[str, Any]:
    """Compare direct, mapped, and hierarchical probabilistic office routing."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    office_labels = sorted(train_df[TARGET_OFFICE].dropna().unique().tolist())
    type_labels = sorted(train_df[TARGET_COMPLAINT_TYPE].dropna().unique().tolist())
    o_to_i = {l: i for i, l in enumerate(office_labels)}
    t_to_i = {l: i for i, l in enumerate(type_labels)}

    y_tr_o = train_df[TARGET_OFFICE].map(o_to_i).to_numpy(dtype=np.int32)
    y_va_o = val_df[TARGET_OFFICE].map(o_to_i).to_numpy(dtype=np.int32)
    y_tr_t = train_df[TARGET_COMPLAINT_TYPE].map(t_to_i).to_numpy(dtype=np.int32)

    X_tr_cat, X_va_cat, cat_cols = build_category_frame_for_boosting(X_tr_raw, X_va_raw)
    X_tr_ord, X_va_ord, _, vocab = fit_ordinal_encode(X_tr_raw, X_va_raw)

    sw_bal = compute_sample_weights(y_tr_o, strategy="balanced")
    sw_temp = compute_sample_weights(y_tr_o, strategy="tempered", power=0.5)

    best: dict[str, Any] = {"macro_f1": -1.0, "model_name": None, "artifact": None}

    def _track(name: str, metrics: dict[str, Any], artifact: Any) -> None:
        if metrics["macro_f1"] > best["macro_f1"]:
            best.update({"macro_f1": metrics["macro_f1"], "model_name": name, "artifact": artifact})

    # ------------------------------------------------------------------
    # Approach 1: Direct 3-class office classification
    # ------------------------------------------------------------------
    for imb_name, sw in [("none", None), ("balanced", sw_bal), ("tempered_sqrt", sw_temp)]:
        t0 = time.perf_counter()
        clf = lgb.LGBMClassifier(
            objective="multiclass",
            num_class=len(office_labels),
            n_estimators=350,
            learning_rate=0.06,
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
        clf.fit(X_tr_cat, y_tr_o, sample_weight=sw)
        fit_s = time.perf_counter() - t0
        t1 = time.perf_counter()
        probs = clf.predict_proba(X_va_cat)
        pred_s = time.perf_counter() - t1
        m = evaluate_multiclass(
            y_true=[office_labels[i] for i in y_va_o],
            y_pred=[office_labels[i] for i in probs.argmax(axis=1)],
            labels=office_labels,
            emergency_label=None,
            model_name="office_direct_lightgbm",
            task_name=TARGET_OFFICE,
        )
        m["fit_seconds"] = round(fit_s, 2)
        m["predict_seconds"] = round(pred_s, 2)
        logger.info("[office_direct_lightgbm | %s] Acc=%.4f | Macro-F1=%.4f (fit %.1fs)", imb_name, m["accuracy"], m["macro_f1"], fit_s)
        _save_office_result(m, office_labels, feature_config, f"direct_{imb_name}")
        _track(f"office_direct_lightgbm__{imb_name}", m, {"type": "direct_lgbm", "model": clf})

    # RandomForest direct
    t0 = time.perf_counter()
    rf = RandomForestClassifier(
        n_estimators=120,
        max_depth=22,
        min_samples_leaf=5,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )
    rf.fit(X_tr_ord, y_tr_o)
    fit_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    rf_probs = rf.predict_proba(X_va_ord)
    pred_s = time.perf_counter() - t1
    m_rf = evaluate_multiclass(
        y_true=[office_labels[i] for i in y_va_o],
        y_pred=[office_labels[i] for i in rf_probs.argmax(axis=1)],
        labels=office_labels,
        emergency_label=None,
        model_name="office_direct_rf",
        task_name=TARGET_OFFICE,
    )
    m_rf["fit_seconds"] = round(fit_s, 2)
    m_rf["predict_seconds"] = round(pred_s, 2)
    logger.info("[office_direct_rf] Acc=%.4f | Macro-F1=%.4f (fit %.1fs)", m_rf["accuracy"], m_rf["macro_f1"], fit_s)
    _save_office_result(m_rf, office_labels, feature_config, "direct_balanced_subsample")
    _track("office_direct_rf", m_rf, {"type": "direct_rf", "model": rf, "vocab": vocab})

    # ExtraTrees direct
    t0 = time.perf_counter()
    et = ExtraTreesClassifier(
        n_estimators=120,
        max_depth=24,
        min_samples_leaf=5,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )
    et.fit(X_tr_ord, y_tr_o)
    fit_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    et_probs = et.predict_proba(X_va_ord)
    pred_s = time.perf_counter() - t1
    m_et = evaluate_multiclass(
        y_true=[office_labels[i] for i in y_va_o],
        y_pred=[office_labels[i] for i in et_probs.argmax(axis=1)],
        labels=office_labels,
        emergency_label=None,
        model_name="office_direct_et",
        task_name=TARGET_OFFICE,
    )
    m_et["fit_seconds"] = round(fit_s, 2)
    m_et["predict_seconds"] = round(pred_s, 2)
    logger.info("[office_direct_et] Acc=%.4f | Macro-F1=%.4f (fit %.1fs)", m_et["accuracy"], m_et["macro_f1"], fit_s)
    _save_office_result(m_et, office_labels, feature_config, "direct_balanced_subsample")
    _track("office_direct_et", m_et, {"type": "direct_et", "model": et, "vocab": vocab})

    # XGBoost direct (tempered)
    t0 = time.perf_counter()
    xgb_clf = xgb.XGBClassifier(
        objective="multi:softprob",
        num_class=len(office_labels),
        tree_method="hist",
        enable_categorical=True,
        max_cat_to_onehot=4,
        n_estimators=320,
        learning_rate=0.06,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        n_jobs=-1,
        random_state=RANDOM_STATE,
        eval_metric="mlogloss",
    )
    xgb_clf.fit(X_tr_cat, y_tr_o, sample_weight=sw_temp)
    fit_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    xgb_probs = xgb_clf.predict_proba(X_va_cat)
    pred_s = time.perf_counter() - t1
    m_xgb = evaluate_multiclass(
        y_true=[office_labels[i] for i in y_va_o],
        y_pred=[office_labels[i] for i in xgb_probs.argmax(axis=1)],
        labels=office_labels,
        emergency_label=None,
        model_name="office_direct_xgboost",
        task_name=TARGET_OFFICE,
    )
    m_xgb["fit_seconds"] = round(fit_s, 2)
    m_xgb["predict_seconds"] = round(pred_s, 2)
    logger.info("[office_direct_xgboost] Acc=%.4f | Macro-F1=%.4f (fit %.1fs)", m_xgb["accuracy"], m_xgb["macro_f1"], fit_s)
    _save_office_result(m_xgb, office_labels, feature_config, "direct_tempered_sqrt")
    _track("office_direct_xgboost", m_xgb, {"type": "direct_xgb", "model": xgb_clf})

    # CatBoost direct (tempered)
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

    cw_dict = get_class_weight_dict(y_tr_o, "tempered", 0.5)
    t0 = time.perf_counter()
    cb_clf = CatBoostClassifier(
        loss_function="MultiClass",
        iterations=250,
        learning_rate=0.08,
        depth=6,
        max_ctr_complexity=1,
        one_hot_max_size=10,
        class_weights=[cw_dict[i] for i in range(len(office_labels))],
        random_seed=RANDOM_STATE,
        thread_count=-1,
        verbose=False,
    )
    cb_clf.fit(Pool(cb_tr, label=y_tr_o, cat_features=cb_cats))
    fit_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    cb_probs = cb_clf.predict_proba(Pool(cb_va, cat_features=cb_cats))
    pred_s = time.perf_counter() - t1
    m_cb = evaluate_multiclass(
        y_true=[office_labels[i] for i in y_va_o],
        y_pred=[office_labels[i] for i in cb_probs.argmax(axis=1)],
        labels=office_labels,
        emergency_label=None,
        model_name="office_direct_catboost",
        task_name=TARGET_OFFICE,
    )
    m_cb["fit_seconds"] = round(fit_s, 2)
    m_cb["predict_seconds"] = round(pred_s, 2)
    logger.info("[office_direct_catboost] Acc=%.4f | Macro-F1=%.4f (fit %.1fs)", m_cb["accuracy"], m_cb["macro_f1"], fit_s)
    _save_office_result(m_cb, office_labels, feature_config, "direct_tempered_sqrt")
    _track("office_direct_catboost", m_cb, {"type": "direct_catboost", "model": cb_clf, "cats": cb_cats})

    # ------------------------------------------------------------------
    # Approach 2 & 3: Train 7-class complaint model -> map & probabilistic P(office|x)
    # ------------------------------------------------------------------
    trans_matrix, det_map = _learn_type_to_office_matrix(train_df, type_labels, office_labels)
    logger.info("Learned P(office|type) matrix from train: %s", det_map)

    # Fit unweighted 7-class LightGBM (best probability calibration for marginalization!)
    t0 = time.perf_counter()
    type_clf = lgb.LGBMClassifier(
        objective="multiclass",
        num_class=len(type_labels),
        n_estimators=400,
        learning_rate=0.06,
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
    type_clf.fit(X_tr_cat, y_tr_t)
    fit_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    type_va_probs = type_clf.predict_proba(X_va_cat)
    pred_s = time.perf_counter() - t1

    # Approach 2: Hard-map predicted complaint_type -> office
    hard_type_pred = [type_labels[i] for i in type_va_probs.argmax(axis=1)]
    mapped_office_pred = [det_map[t] for t in hard_type_pred]
    m_map = evaluate_multiclass(
        y_true=[office_labels[i] for i in y_va_o],
        y_pred=mapped_office_pred,
        labels=office_labels,
        emergency_label=None,
        model_name="office_mapped_from_type",
        task_name=TARGET_OFFICE,
    )
    m_map["fit_seconds"] = round(fit_s, 2)
    m_map["predict_seconds"] = round(pred_s, 2)
    logger.info("[office_mapped_from_type] Acc=%.4f | Macro-F1=%.4f", m_map["accuracy"], m_map["macro_f1"])
    _save_office_result(m_map, office_labels, feature_config, "approach2_hard_map", notes="type_lgbm_unweighted")
    _track("office_mapped_from_type", m_map, {"type": "mapped", "type_model": type_clf, "det_map": det_map})

    # Approach 3: Marginalized probabilities P(office|x) = P(type|x) @ P(office|type)
    # Raw argmax
    hier_va_probs = type_va_probs @ trans_matrix
    m_hier = evaluate_multiclass(
        y_true=[office_labels[i] for i in y_va_o],
        y_pred=[office_labels[i] for i in hier_va_probs.argmax(axis=1)],
        labels=office_labels,
        emergency_label=None,
        model_name="office_hier_prob_raw",
        task_name=TARGET_OFFICE,
    )
    m_hier["fit_seconds"] = round(fit_s, 2)
    m_hier["predict_seconds"] = round(pred_s, 2)
    logger.info("[office_hier_prob_raw] Acc=%.4f | Macro-F1=%.4f", m_hier["accuracy"], m_hier["macro_f1"])
    _save_office_result(m_hier, office_labels, feature_config, "approach3_prob_raw", notes="marginalized_P_office_given_type")
    _track("office_hier_prob_raw", m_hier, {"type": "hier_raw", "type_model": type_clf, "trans_matrix": trans_matrix})

    # Approach 3b: Calibrated multipliers fit STRICTLY on internal train tail (>=2025-10-15)
    fit_mask, hold_mask = make_internal_temporal_split(train_df, cutoff_date="2025-10-15")
    inner_clf = lgb.LGBMClassifier(
        objective="multiclass",
        num_class=len(type_labels),
        n_estimators=320,
        learning_rate=0.06,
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
    inner_clf.fit(X_tr_cat.iloc[fit_mask], y_tr_t[fit_mask])
    inner_office_probs = inner_clf.predict_proba(X_tr_cat.iloc[hold_mask]) @ trans_matrix
    mults = optimize_class_multipliers(inner_office_probs, y_tr_o[hold_mask], n_classes=len(office_labels), n_rounds=3)
    mult_map = {office_labels[i]: round(float(mults[i]), 3) for i in range(len(office_labels))}
    logger.info("Learned hierarchical office multipliers (train tail): %s", mult_map)

    cal_pred_idx = (hier_va_probs * mults[None, :]).argmax(axis=1)
    m_cal = evaluate_multiclass(
        y_true=[office_labels[i] for i in y_va_o],
        y_pred=[office_labels[i] for i in cal_pred_idx],
        labels=office_labels,
        emergency_label=None,
        model_name="office_hier_prob_calibrated",
        task_name=TARGET_OFFICE,
    )
    m_cal["fit_seconds"] = round(fit_s, 2)
    m_cal["predict_seconds"] = round(pred_s, 2)
    m_cal["multipliers"] = mult_map
    logger.info("[office_hier_prob_calibrated] Acc=%.4f | Macro-F1=%.4f", m_cal["accuracy"], m_cal["macro_f1"])
    _save_office_result(
        m_cal, office_labels, feature_config, "approach3_prob_tail_cal",
        notes=f"mult={mult_map}",
    )
    _track(
        "office_hier_prob_calibrated",
        m_cal,
        {"type": "hier_cal", "type_model": type_clf, "trans_matrix": trans_matrix, "multipliers": mults},
    )

    # Direct LightGBM unweighted + train-tail multipliers for fair comparison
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
    inner_dir_probs = inner_dir.predict_proba(X_tr_cat.iloc[hold_mask])
    dir_mults = optimize_class_multipliers(inner_dir_probs, y_tr_o[hold_mask], n_classes=len(office_labels), n_rounds=3)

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
    fit_s_d = time.perf_counter() - t0
    va_dir_probs = full_dir.predict_proba(X_va_cat)
    m_dcal = evaluate_multiclass(
        y_true=[office_labels[i] for i in y_va_o],
        y_pred=[office_labels[i] for i in (va_dir_probs * dir_mults[None, :]).argmax(axis=1)],
        labels=office_labels,
        emergency_label=None,
        model_name="office_direct_lightgbm_cal",
        task_name=TARGET_OFFICE,
    )
    m_dcal["fit_seconds"] = round(fit_s_d, 2)
    m_dcal["predict_seconds"] = 0.0
    m_dcal["multipliers"] = {office_labels[i]: round(float(dir_mults[i]), 3) for i in range(len(office_labels))}
    logger.info("[office_direct_lightgbm_cal] Acc=%.4f | Macro-F1=%.4f", m_dcal["accuracy"], m_dcal["macro_f1"])
    _save_office_result(
        m_dcal, office_labels, feature_config, "direct_tail_cal",
        notes=f"mult={m_dcal['multipliers']}",
    )
    _track(
        "office_direct_lightgbm_cal",
        m_dcal,
        {"type": "direct_lgbm_cal", "model": full_dir, "multipliers": dir_mults},
    )

    best_path = MODELS_DIR / "best_office_router.joblib"
    joblib.dump(
        {
            "model_name": best["model_name"],
            "feature_config": feature_config,
            "office_labels": office_labels,
            "type_labels": type_labels,
            "trans_matrix": trans_matrix,
            "artifact": best["artifact"],
            "val_macro_f1": best["macro_f1"],
        },
        best_path,
    )
    logger.info(
        "Saved best office router (%s, Macro-F1=%.4f) -> %s",
        best["model_name"], best["macro_f1"], best_path,
    )
    return {
        "best_model_name": best["model_name"],
        "best_macro_f1": best["macro_f1"],
        "best_path": str(best_path),
    }
