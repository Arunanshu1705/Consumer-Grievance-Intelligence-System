"""Phase 2: Advanced 7-class complaint classification, feature ablation, and imbalance studies."""

from __future__ import annotations

import logging
import time
from typing import Any, Optional

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier, Pool
from imblearn.ensemble import BalancedRandomForestClassifier
from imblearn.over_sampling import RandomOverSampler, SMOTE
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier

from src.config import (
    EMERGENCY_CLASS,
    MODELS_DIR,
    PLOTS_DIR,
    RANDOM_STATE,
    REPORTS_DIR,
    TARGET_COMPLAINT_TYPE,
)
from src.evaluation import (
    evaluate_multiclass,
    save_confusion_matrix_plot,
    save_metrics_json,
)
from src.feature_engineering import (
    add_causal_past_volume_features,
    build_category_frame_for_boosting,
    build_intake_features,
    build_intake_features_v2,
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


def _encode_targets(y_train: pd.Series, y_val: pd.Series) -> tuple[np.ndarray, np.ndarray, list[str]]:
    labels = sorted(y_train.dropna().unique().tolist())
    label_to_idx = {lbl: i for i, lbl in enumerate(labels)}
    return (
        y_train.map(label_to_idx).to_numpy(dtype=np.int32),
        y_val.map(label_to_idx).to_numpy(dtype=np.int32),
        labels,
    )


def _save_result(
    metrics: dict[str, Any],
    labels: list[str],
    feature_config: str,
    imbalance_strategy: str,
    notes: str = "",
) -> dict[str, Any]:
    slug = f"{metrics['model']}__{feature_config}__{imbalance_strategy}"
    save_metrics_json(metrics, REPORTS_DIR / f"p2_complaint_{slug}.json")
    save_confusion_matrix_plot(
        metrics["confusion_matrix"],
        labels=labels,
        output_path=PLOTS_DIR / f"cm_p2_complaint_{slug}.png",
        title=f"Complaint Type — {metrics['model']} ({feature_config}, {imbalance_strategy})",
        normalize=True,
    )
    row = metrics_to_comparison_row(
        metrics,
        feature_config=feature_config,
        imbalance_strategy=imbalance_strategy,
        notes=notes,
    )
    upsert_comparison_rows([row])
    return row


def _fit_eval_lgbm(
    X_tr: pd.DataFrame,
    y_tr_idx: np.ndarray,
    X_va: pd.DataFrame,
    y_va_idx: np.ndarray,
    labels: list[str],
    sample_weight: Optional[np.ndarray],
    model_name: str,
    feature_config: str,
    imbalance_strategy: str,
    n_estimators: int = 350,
    learning_rate: float = 0.06,
    num_leaves: int = 63,
    notes: str = "",
) -> tuple[dict[str, Any], lgb.LGBMClassifier, np.ndarray]:
    t0 = time.perf_counter()
    clf = lgb.LGBMClassifier(
        objective="multiclass",
        num_class=len(labels),
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        num_leaves=num_leaves,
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
    clf.fit(X_tr, y_tr_idx, sample_weight=sample_weight)
    fit_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    probs = clf.predict_proba(X_va)
    pred_idx = probs.argmax(axis=1)
    pred_s = time.perf_counter() - t1

    y_true_lbl = [labels[i] for i in y_va_idx]
    y_pred_lbl = [labels[i] for i in pred_idx]
    metrics = evaluate_multiclass(
        y_true=y_true_lbl,
        y_pred=y_pred_lbl,
        labels=labels,
        emergency_label=EMERGENCY_CLASS,
        model_name=model_name,
        task_name=TARGET_COMPLAINT_TYPE,
    )
    metrics["fit_seconds"] = round(fit_s, 2)
    metrics["predict_seconds"] = round(pred_s, 2)
    metrics["feature_config"] = feature_config
    metrics["imbalance_strategy"] = imbalance_strategy
    logger.info(
        "[%s | %s | %s] Acc=%.4f | Macro-F1=%.4f | Wt-F1=%.4f | Emg R=%.4f P=%.4f F1=%.4f (fit %.1fs)",
        model_name, feature_config, imbalance_strategy,
        metrics["accuracy"], metrics["macro_f1"], metrics["weighted_f1"],
        metrics.get("emergency_recall", 0.0),
        metrics.get("emergency_precision", 0.0),
        metrics.get("emergency_f1", 0.0),
        fit_s,
    )
    _save_result(metrics, labels, feature_config, imbalance_strategy, notes=notes)
    return metrics, clf, probs


def build_feature_variants(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
) -> dict[str, tuple[pd.DataFrame, pd.DataFrame]]:
    """Build v1 (Phase 1), v2_cyclical, and v3_past_volume feature sets (strictly leak-free)."""
    logger.info("Building v1 (Phase 1 baseline) features...")
    X_tr_v1 = build_intake_features(train_df)
    X_va_v1 = build_intake_features(val_df)

    logger.info("Building v2_cyclical (cyclical time + geo/source interactions, no raw month)...")
    X_tr_v2 = build_intake_features_v2(train_df, include_raw_month=False)
    X_va_v2 = build_intake_features_v2(val_df, include_raw_month=False)

    logger.info("Building v3_past_volume (v2 + strictly causal past complaint bursts)...")
    X_tr_v3, X_va_v3 = add_causal_past_volume_features(X_tr_v2, train_df, X_va_v2, val_df)

    return {
        "v1_phase1": (X_tr_v1, X_va_v1),
        "v2_cyclical": (X_tr_v2, X_va_v2),
        "v3_past_volume": (X_tr_v3, X_va_v3),
    }


def _compute_recency_weights(train_df: pd.DataFrame, half_life_days: float = 90.0) -> np.ndarray:
    """Exponential decay weights favoring recent training months (strictly train-only)."""
    dates = pd.to_datetime(train_df["complaint_date"])
    max_date = dates.max()
    age_days = (max_date - dates).dt.total_seconds().to_numpy() / 86400.0
    w = np.exp(-np.log(2.0) * age_days / half_life_days).astype(np.float32)
    return w / w.mean()


def run_feature_ablation(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    variants: dict[str, tuple[pd.DataFrame, pd.DataFrame]],
) -> str:
    """Compare v1, v2_cyclical, and v3_past_volume using identical LightGBM config."""
    y_tr_idx, y_va_idx, labels = _encode_targets(
        train_df[TARGET_COMPLAINT_TYPE], val_df[TARGET_COMPLAINT_TYPE]
    )
    sw_temp = compute_sample_weights(y_tr_idx, strategy="tempered", power=0.5)

    best_cfg = "v1_phase1"
    best_f1 = -1.0
    for cfg_name, (X_tr_raw, X_va_raw) in variants.items():
        X_tr_c, X_va_c, _ = build_category_frame_for_boosting(X_tr_raw, X_va_raw)
        metrics, _, _ = _fit_eval_lgbm(
            X_tr_c, y_tr_idx, X_va_c, y_va_idx, labels,
            sample_weight=sw_temp,
            model_name="lightgbm",
            feature_config=cfg_name,
            imbalance_strategy="tempered_sqrt",
            n_estimators=250,
            notes="feature_ablation",
        )
        if metrics["macro_f1"] > best_f1:
            best_f1 = metrics["macro_f1"]
            best_cfg = cfg_name

    # Also test v2 WITH raw month to quantify raw-month extrapolation effect
    X_tr_v2m = build_intake_features_v2(train_df, include_raw_month=True)
    X_va_v2m = build_intake_features_v2(val_df, include_raw_month=True)
    X_tr_m, X_va_m, _ = build_category_frame_for_boosting(X_tr_v2m, X_va_v2m)
    _fit_eval_lgbm(
        X_tr_m, y_tr_idx, X_va_m, y_va_idx, labels,
        sample_weight=sw_temp,
        model_name="lightgbm",
        feature_config="v2_with_raw_month",
        imbalance_strategy="tempered_sqrt",
        n_estimators=250,
        notes="raw_month_ablation",
    )

    logger.info("Best feature configuration from ablation: %s (Macro-F1=%.4f)", best_cfg, best_f1)
    return best_cfg


def run_complaint_model_benchmark(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    X_tr_raw: pd.DataFrame,
    X_va_raw: pd.DataFrame,
    feature_config: str,
) -> dict[str, Any]:
    """Train & evaluate RF, ExtraTrees, BalancedRF, XGBoost, CatBoost, LightGBM + imbalance suite."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    y_tr_idx, y_va_idx, labels = _encode_targets(
        train_df[TARGET_COMPLAINT_TYPE], val_df[TARGET_COMPLAINT_TYPE]
    )

    X_tr_cat, X_va_cat, cat_cols = build_category_frame_for_boosting(X_tr_raw, X_va_raw)
    X_tr_ord, X_va_ord, _, vocab = fit_ordinal_encode(X_tr_raw, X_va_raw)

    sw_bal = compute_sample_weights(y_tr_idx, strategy="balanced")
    sw_temp = compute_sample_weights(y_tr_idx, strategy="tempered", power=0.5)
    sw_mild = compute_sample_weights(y_tr_idx, strategy="tempered", power=0.35)
    recency_w = _compute_recency_weights(train_df, half_life_days=90.0)
    sw_rec_temp = (sw_temp * recency_w).astype(np.float32)
    sw_rec_temp /= sw_rec_temp.mean()

    best_entry: dict[str, Any] = {"macro_f1": -1.0, "model_name": None, "probs": None}

    def _track(name: str, metrics: dict[str, Any], probs: np.ndarray, artifact: Any, extra: Optional[dict] = None) -> None:
        if metrics["macro_f1"] > best_entry["macro_f1"]:
            best_entry.update(
                {
                    "macro_f1": metrics["macro_f1"],
                    "model_name": name,
                    "probs": probs,
                    "metrics": metrics,
                    "artifact": artifact,
                    "extra": extra or {},
                }
            )

    # 1. LightGBM imbalance sweep
    for imb_name, sw in [
        ("none", None),
        ("balanced", sw_bal),
        ("tempered_sqrt", sw_temp),
        ("tempered_p035", sw_mild),
        ("recency_x_tempered", sw_rec_temp),
    ]:
        metrics, clf, probs = _fit_eval_lgbm(
            X_tr_cat, y_tr_idx, X_va_cat, y_va_idx, labels,
            sample_weight=sw,
            model_name="lightgbm",
            feature_config=feature_config,
            imbalance_strategy=imb_name,
            n_estimators=400,
            notes="lgbm_imbalance_sweep",
        )
        _track(f"lightgbm__{imb_name}", metrics, probs, clf, {"type": "lgbm", "cats": cat_cols})

    # 2. Random Forest (balanced_subsample)
    logger.info("Training RandomForestClassifier (balanced_subsample)...")
    t0 = time.perf_counter()
    rf = RandomForestClassifier(
        n_estimators=120,
        max_depth=22,
        min_samples_leaf=5,
        max_features="sqrt",
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )
    rf.fit(X_tr_ord, y_tr_idx)
    fit_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    rf_probs = rf.predict_proba(X_va_ord)
    pred_s = time.perf_counter() - t1
    rf_metrics = evaluate_multiclass(
        y_true=[labels[i] for i in y_va_idx],
        y_pred=[labels[i] for i in rf_probs.argmax(axis=1)],
        labels=labels,
        emergency_label=EMERGENCY_CLASS,
        model_name="random_forest",
        task_name=TARGET_COMPLAINT_TYPE,
    )
    rf_metrics["fit_seconds"] = round(fit_s, 2)
    rf_metrics["predict_seconds"] = round(pred_s, 2)
    logger.info(
        "[random_forest | %s] Acc=%.4f | Macro-F1=%.4f | Emg R=%.4f P=%.4f F1=%.4f (fit %.1fs)",
        feature_config, rf_metrics["accuracy"], rf_metrics["macro_f1"],
        rf_metrics.get("emergency_recall", 0.0), rf_metrics.get("emergency_precision", 0.0),
        rf_metrics.get("emergency_f1", 0.0), fit_s,
    )
    _save_result(rf_metrics, labels, feature_config, "balanced_subsample", notes="ordinal_encoded")
    _track("random_forest__balanced_subsample", rf_metrics, rf_probs, rf, {"type": "sklearn_ord", "vocab": vocab})

    # 3. Extra Trees (balanced_subsample)
    logger.info("Training ExtraTreesClassifier (balanced_subsample)...")
    t0 = time.perf_counter()
    et = ExtraTreesClassifier(
        n_estimators=120,
        max_depth=24,
        min_samples_leaf=5,
        max_features="sqrt",
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )
    et.fit(X_tr_ord, y_tr_idx)
    fit_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    et_probs = et.predict_proba(X_va_ord)
    pred_s = time.perf_counter() - t1
    et_metrics = evaluate_multiclass(
        y_true=[labels[i] for i in y_va_idx],
        y_pred=[labels[i] for i in et_probs.argmax(axis=1)],
        labels=labels,
        emergency_label=EMERGENCY_CLASS,
        model_name="extra_trees",
        task_name=TARGET_COMPLAINT_TYPE,
    )
    et_metrics["fit_seconds"] = round(fit_s, 2)
    et_metrics["predict_seconds"] = round(pred_s, 2)
    logger.info(
        "[extra_trees | %s] Acc=%.4f | Macro-F1=%.4f | Emg R=%.4f P=%.4f F1=%.4f (fit %.1fs)",
        feature_config, et_metrics["accuracy"], et_metrics["macro_f1"],
        et_metrics.get("emergency_recall", 0.0), et_metrics.get("emergency_precision", 0.0),
        et_metrics.get("emergency_f1", 0.0), fit_s,
    )
    _save_result(et_metrics, labels, feature_config, "balanced_subsample", notes="ordinal_encoded")
    _track("extra_trees__balanced_subsample", et_metrics, et_probs, et, {"type": "sklearn_ord", "vocab": vocab})

    # 4. Balanced Random Forest (imblearn)
    logger.info("Training BalancedRandomForestClassifier...")
    t0 = time.perf_counter()
    brf = BalancedRandomForestClassifier(
        n_estimators=150,
        max_depth=20,
        min_samples_leaf=3,
        sampling_strategy="all",
        replacement=True,
        bootstrap=False,
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )
    brf.fit(X_tr_ord, y_tr_idx)
    fit_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    brf_probs = brf.predict_proba(X_va_ord)
    pred_s = time.perf_counter() - t1
    brf_metrics = evaluate_multiclass(
        y_true=[labels[i] for i in y_va_idx],
        y_pred=[labels[i] for i in brf_probs.argmax(axis=1)],
        labels=labels,
        emergency_label=EMERGENCY_CLASS,
        model_name="balanced_rf",
        task_name=TARGET_COMPLAINT_TYPE,
    )
    brf_metrics["fit_seconds"] = round(fit_s, 2)
    brf_metrics["predict_seconds"] = round(pred_s, 2)
    logger.info(
        "[balanced_rf | %s] Acc=%.4f | Macro-F1=%.4f | Emg R=%.4f P=%.4f F1=%.4f (fit %.1fs)",
        feature_config, brf_metrics["accuracy"], brf_metrics["macro_f1"],
        brf_metrics.get("emergency_recall", 0.0), brf_metrics.get("emergency_precision", 0.0),
        brf_metrics.get("emergency_f1", 0.0), fit_s,
    )
    _save_result(brf_metrics, labels, feature_config, "undersampled_trees", notes="imblearn_brf")
    _track("balanced_rf", brf_metrics, brf_probs, brf, {"type": "sklearn_ord", "vocab": vocab})

    # 5. XGBoost (balanced & tempered)
    for imb_name, sw in [("balanced", sw_bal), ("tempered_sqrt", sw_temp), ("recency_x_tempered", sw_rec_temp)]:
        logger.info("Training XGBoost (%s)...", imb_name)
        t0 = time.perf_counter()
        xgb_clf = xgb.XGBClassifier(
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
        xgb_clf.fit(X_tr_cat, y_tr_idx, sample_weight=sw)
        fit_s = time.perf_counter() - t0
        t1 = time.perf_counter()
        xgb_probs = xgb_clf.predict_proba(X_va_cat)
        pred_s = time.perf_counter() - t1
        xgb_metrics = evaluate_multiclass(
            y_true=[labels[i] for i in y_va_idx],
            y_pred=[labels[i] for i in xgb_probs.argmax(axis=1)],
            labels=labels,
            emergency_label=EMERGENCY_CLASS,
            model_name="xgboost",
            task_name=TARGET_COMPLAINT_TYPE,
        )
        xgb_metrics["fit_seconds"] = round(fit_s, 2)
        xgb_metrics["predict_seconds"] = round(pred_s, 2)
        logger.info(
            "[xgboost | %s | %s] Acc=%.4f | Macro-F1=%.4f | Emg R=%.4f P=%.4f F1=%.4f (fit %.1fs)",
            feature_config, imb_name, xgb_metrics["accuracy"], xgb_metrics["macro_f1"],
            xgb_metrics.get("emergency_recall", 0.0), xgb_metrics.get("emergency_precision", 0.0),
            xgb_metrics.get("emergency_f1", 0.0), fit_s,
        )
        _save_result(xgb_metrics, labels, feature_config, imb_name, notes="hist_native_cat")
        _track(f"xgboost__{imb_name}", xgb_metrics, xgb_probs, xgb_clf, {"type": "xgb"})

    # 6. CatBoost (native categorical handling, Balanced & tempered weights)
    cb_tr_df = X_tr_raw.copy()
    cb_va_df = X_va_raw.copy()
    num_cols, cb_cat_cols = get_feature_columns(cb_tr_df)
    for c in cb_cat_cols:
        cb_tr_df[c] = cb_tr_df[c].fillna("MISSING").astype(str)
        cb_va_df[c] = cb_va_df[c].fillna("MISSING").astype(str)
    for c in num_cols:
        med = float(cb_tr_df[c].median()) if cb_tr_df[c].notna().any() else 0.0
        cb_tr_df[c] = cb_tr_df[c].fillna(med).astype("float32")
        cb_va_df[c] = cb_va_df[c].fillna(med).astype("float32")

    va_pool = Pool(cb_va_df, cat_features=cb_cat_cols)
    for imb_name, cw_mode, cw_dict in [
        ("balanced", "Balanced", None),
        ("tempered_sqrt", None, get_class_weight_dict(y_tr_idx, "tempered", 0.5)),
    ]:
        logger.info("Training CatBoost (%s)...", imb_name)
        t0 = time.perf_counter()
        cb_kwargs: dict[str, Any] = dict(
            loss_function="MultiClass",
            iterations=400,
            learning_rate=0.08,
            depth=6,
            l2_leaf_reg=5.0,
            random_seed=RANDOM_STATE,
            thread_count=-1,
            verbose=False,
        )
        if cw_mode is not None:
            cb_kwargs["auto_class_weights"] = cw_mode
        elif cw_dict is not None:
            cb_kwargs["class_weights"] = [cw_dict[i] for i in range(len(labels))]

        tr_pool = Pool(cb_tr_df, label=y_tr_idx, cat_features=cb_cat_cols)
        cb_clf = CatBoostClassifier(**cb_kwargs)
        cb_clf.fit(tr_pool)
        fit_s = time.perf_counter() - t0
        t1 = time.perf_counter()
        cb_probs = cb_clf.predict_proba(va_pool)
        pred_s = time.perf_counter() - t1
        cb_metrics = evaluate_multiclass(
            y_true=[labels[i] for i in y_va_idx],
            y_pred=[labels[i] for i in cb_probs.argmax(axis=1)],
            labels=labels,
            emergency_label=EMERGENCY_CLASS,
            model_name="catboost",
            task_name=TARGET_COMPLAINT_TYPE,
        )
        cb_metrics["fit_seconds"] = round(fit_s, 2)
        cb_metrics["predict_seconds"] = round(pred_s, 2)
        logger.info(
            "[catboost | %s | %s] Acc=%.4f | Macro-F1=%.4f | Emg R=%.4f P=%.4f F1=%.4f (fit %.1fs)",
            feature_config, imb_name, cb_metrics["accuracy"], cb_metrics["macro_f1"],
            cb_metrics.get("emergency_recall", 0.0), cb_metrics.get("emergency_precision", 0.0),
            cb_metrics.get("emergency_f1", 0.0), fit_s,
        )
        _save_result(cb_metrics, labels, feature_config, imb_name, notes="native_cat")
        _track(f"catboost__{imb_name}", cb_metrics, cb_probs, cb_clf, {"type": "catboost", "cats": cb_cat_cols})

    # 7. Controlled Random Oversampling (train-only, capped so dataset stays tractable)
    logger.info("Training LightGBM with capped RandomOverSampler (train-only)...")
    counts = pd.Series(y_tr_idx).value_counts().to_dict()
    ros_strategy = {
        cls_idx: max(cnt, min(25000, cnt * 8))
        for cls_idx, cnt in counts.items()
    }
    ros = RandomOverSampler(sampling_strategy=ros_strategy, random_state=RANDOM_STATE)
    X_tr_ros, y_tr_ros = ros.fit_resample(X_tr_ord, y_tr_idx)
    # Restore categorical dtype for LightGBM
    for c in cat_cols:
        X_tr_ros[c] = pd.Categorical(X_tr_ros[c])
    X_va_ros = X_va_ord.copy()
    for c in cat_cols:
        X_va_ros[c] = pd.Categorical(X_va_ros[c])
    _fit_eval_lgbm(
        X_tr_ros, y_tr_ros, X_va_ros, y_va_idx, labels,
        sample_weight=None,
        model_name="lightgbm",
        feature_config=feature_config,
        imbalance_strategy="random_oversample_capped",
        n_estimators=300,
        notes=f"train_resampled_to_{len(y_tr_ros)}",
    )

    # 8. Controlled SMOTE experiment on numeric/frequency-encoded stratified subset (120k rows)
    logger.info("Training LightGBM with SMOTE on 120k stratified train subset (freq-encoded)...")
    # Build numeric + frequency-encoded frame fit strictly on train
    X_tr_freq = X_tr_raw.copy()
    X_va_freq = X_va_raw.copy()
    num_cols_f, cat_cols_f = get_feature_columns(X_tr_raw)
    for c in cat_cols_f:
        freq_map = X_tr_raw[c].fillna("MISSING").astype(str).value_counts(normalize=True).to_dict()
        X_tr_freq[c] = X_tr_raw[c].fillna("MISSING").astype(str).map(freq_map).astype("float32")
        X_va_freq[c] = X_va_raw[c].fillna("MISSING").astype(str).map(freq_map).fillna(0.0).astype("float32")
    for c in num_cols_f:
        med = float(X_tr_freq[c].median()) if X_tr_freq[c].notna().any() else 0.0
        X_tr_freq[c] = X_tr_freq[c].fillna(med).astype("float32")
        X_va_freq[c] = X_va_freq[c].fillna(med).astype("float32")

    rng = np.random.default_rng(RANDOM_STATE)
    sub_indices = []
    for cls_idx in range(len(labels)):
        idx_c = np.flatnonzero(y_tr_idx == cls_idx)
        take = min(len(idx_c), max(len(idx_c), 0))
        if cls_idx in (4, 5, 6):  # cap very large classes in subset
            take = min(len(idx_c), 35000)
        sub_indices.append(rng.choice(idx_c, size=take, replace=False) if take < len(idx_c) else idx_c)
    sub_idx = np.concatenate(sub_indices)
    X_sub = X_tr_freq.iloc[sub_idx].to_numpy()
    y_sub = y_tr_idx[sub_idx]
    sub_counts = pd.Series(y_sub).value_counts().to_dict()
    smote_target = {k: max(v, min(15000, v * 5)) for k, v in sub_counts.items()}
    t_sm = time.perf_counter()
    smote = SMOTE(sampling_strategy=smote_target, k_neighbors=5, random_state=RANDOM_STATE)
    X_sm, y_sm = smote.fit_resample(X_sub, y_sub)
    sm_secs = time.perf_counter() - t_sm
    _fit_eval_lgbm(
        pd.DataFrame(X_sm, columns=X_tr_freq.columns),
        y_sm,
        X_va_freq,
        y_va_idx,
        labels,
        sample_weight=None,
        model_name="lightgbm",
        feature_config=feature_config,
        imbalance_strategy="smote_freq_subset",
        n_estimators=300,
        notes=f"smote_on_{len(y_sub)}_to_{len(y_sm)}_in_{sm_secs:.1f}s",
    )

    # 9. Honest probability multiplier tuning fit ONLY on internal train tail (zero val leakage!)
    logger.info("Tuning class multipliers strictly on internal train tail (>=2025-10-15)...")
    fit_mask, hold_mask = make_internal_temporal_split(train_df, cutoff_date="2025-10-15")
    sw_tail_fit = compute_sample_weights(y_tr_idx[fit_mask], strategy="tempered", power=0.5)
    t0 = time.perf_counter()
    lgb_inner = lgb.LGBMClassifier(
        objective="multiclass",
        num_class=len(labels),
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
    lgb_inner.fit(X_tr_cat.iloc[fit_mask], y_tr_idx[fit_mask], sample_weight=sw_tail_fit)
    tail_probs = lgb_inner.predict_proba(X_tr_cat.iloc[hold_mask])
    mults = optimize_class_multipliers(tail_probs, y_tr_idx[hold_mask], n_classes=len(labels), n_rounds=2)
    mult_str = {labels[i]: round(float(mults[i]), 3) for i in range(len(labels))}
    logger.info("Learned train-tail multipliers: %s", mult_str)

    # Apply learned multipliers to the full-train unweighted & tempered LightGBM
    for base_imb, sw_base in [("none", None), ("tempered_sqrt", sw_temp)]:
        clf_full = lgb.LGBMClassifier(
            objective="multiclass",
            num_class=len(labels),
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
        t_fit = time.perf_counter()
        clf_full.fit(X_tr_cat, y_tr_idx, sample_weight=sw_base)
        fit_s = time.perf_counter() - t_fit
        t_pr = time.perf_counter()
        probs_full = clf_full.predict_proba(X_va_cat)
        pred_idx = (probs_full * mults[None, :]).argmax(axis=1)
        pred_s = time.perf_counter() - t_pr

        m_opt = evaluate_multiclass(
            y_true=[labels[i] for i in y_va_idx],
            y_pred=[labels[i] for i in pred_idx],
            labels=labels,
            emergency_label=EMERGENCY_CLASS,
            model_name="lightgbm_mult_tuned",
            task_name=TARGET_COMPLAINT_TYPE,
        )
        m_opt["fit_seconds"] = round(fit_s, 2)
        m_opt["predict_seconds"] = round(pred_s, 2)
        m_opt["multipliers"] = mult_str
        logger.info(
            "[lightgbm_mult_tuned | %s | %s+tail_mult] Acc=%.4f | Macro-F1=%.4f | Emg R=%.4f P=%.4f F1=%.4f",
            feature_config, base_imb, m_opt["accuracy"], m_opt["macro_f1"],
            m_opt.get("emergency_recall", 0.0), m_opt.get("emergency_precision", 0.0),
            m_opt.get("emergency_f1", 0.0),
        )
        _save_result(m_opt, labels, feature_config, f"{base_imb}_tail_mult", notes="multipliers_fit_on_train_tail")
        _track(
            f"lightgbm_mult_tuned__{base_imb}",
            m_opt,
            probs_full,
            clf_full,
            {"type": "lgbm_mult", "multipliers": mults, "labels": labels},
        )

    # Save best complaint classifier bundle
    best_path = MODELS_DIR / "best_complaint_classifier.joblib"
    joblib.dump(
        {
            "model_name": best_entry["model_name"],
            "feature_config": feature_config,
            "labels": labels,
            "model": best_entry["artifact"],
            "extra": best_entry["extra"],
            "val_macro_f1": best_entry["macro_f1"],
        },
        best_path,
    )
    logger.info(
        "Saved best complaint classifier (%s, Macro-F1=%.4f) -> %s",
        best_entry["model_name"], best_entry["macro_f1"], best_path,
    )
    return {
        "best_model_name": best_entry["model_name"],
        "best_macro_f1": best_entry["macro_f1"],
        "labels": labels,
        "best_val_probs": best_entry["probs"],
        "best_path": str(best_path),
    }
