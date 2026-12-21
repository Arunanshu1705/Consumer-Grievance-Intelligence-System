"""Phase 3 inference helpers — leakage-safe feature building & model prediction.

Reconstructs the EXACT v3_past_volume feature pipeline used to train the Phase-2/3
models, but computes the strictly-causal past-volume features against the full
complaint history via a precomputed per-key timestamp index (equivalent to
`add_causal_past_volume_features`, O(log n) per record instead of a full rebuild).

Assets cached to ``models/inference_assets.joblib`` (built once from train only):
  * ``feature_columns``  – canonical column order of the v3 feature frame
  * ``cat_vocab``        – per-column category vocabulary fit on TRAIN
  * ``num_medians``      – per-column numeric medians fit on TRAIN

Leakage notes
-------------
* Only intake fields + strictly-past complaint volumes are used.
* The past-volume index contains every complaint's registration timestamp, but
  lookups use ``searchsorted(..., side='left')`` so a record never sees itself
  or any later complaint.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np
import pandas as pd

from src.config import MODELS_DIR, REPORTS_DIR, TARGET_COMPLAINT_TYPE
from src.data_loader import load_test, load_train, load_val
from src.feature_engineering import (
    PAST_VOLUME_NUMERIC_FEATURES,
    build_intake_features_v2,
    get_feature_columns,
)
from src.preprocessing import combine_date_time, select_intake_features

logger = logging.getLogger(__name__)

ASSETS_PATH = MODELS_DIR / "inference_assets.joblib"
WINDOWS_SECTION = [900, 3600, 21600, 86400]  # seconds: 15m, 1h, 6h, 24h
WINDOW_1H = 3600
GAP_CAP_MIN = 10080.0  # 7 days, matches feature_engineering


# ---------------------------------------------------------------------------
# History + past-volume index
# ---------------------------------------------------------------------------


def load_full_history() -> pd.DataFrame:
    """All complaints with intake + registration timestamp (train+val+test)."""
    parts = [load_train(), load_val(), load_test()]
    hist = pd.concat(parts, ignore_index=True)
    hist["_registered_at"] = combine_date_time(hist["complaint_date"], hist["complaint_time"])
    return hist


def _key_series(feat: pd.DataFrame) -> dict[str, pd.Series]:
    return {
        "section": feat["geo_section_key"].astype(str),
        "subdiv": feat["geo_subdiv_key"].astype(str),
        "division": feat["division_name"].astype(str),
        "source": feat["source"].astype(str),
        "section_src": (feat["geo_section_key"].astype(str) + "__" + feat["source"].astype(str)),
    }


class PastVolumeIndex:
    """Sorted per-key timestamp arrays for O(log n) causal window counts."""

    def __init__(self, feat: pd.DataFrame, ts_seconds: np.ndarray):
        self.ts = ts_seconds
        self.maps: dict[str, dict[str, np.ndarray]] = {}
        keys = _key_series(feat)
        for name, s in keys.items():
            codes, uniques = pd.factorize(s, sort=False)
            self.maps[name] = {}
            order = np.argsort(ts_seconds, kind="mergesort")
            t_sorted = ts_seconds[order]
            c_sorted = codes[order]
            # boundaries per code
            for code, uniq in enumerate(uniques):
                mask = c_sorted == code
                self.maps[name][str(uniq)] = t_sorted[mask]

    @classmethod
    def build(cls, history_feat: pd.DataFrame, history_raw: pd.DataFrame) -> "PastVolumeIndex":
        # NOTE: keeps the legacy //1e9 scaling used by feature_engineering —
        # combine_date_time yields datetime64[us], so these are milliseconds.
        # Phase-2/3 models were trained on exactly this scaling, so inference
        # MUST reproduce it (windows are effectively 1000x shorter than named).
        ts = (
            combine_date_time(history_raw["complaint_date"], history_raw["complaint_time"])
            .astype("int64")
            .to_numpy()
            // 10**9
        )
        return cls(history_feat, ts)

    @staticmethod
    def _count(times: np.ndarray, t: float, window: int) -> float:
        hi = np.searchsorted(times, t, side="left")
        lo = np.searchsorted(times, t - window, side="left")
        return float(hi - lo)

    def transform(self, feat: pd.DataFrame, ts_seconds: np.ndarray) -> pd.DataFrame:
        """Compute the 13 past-volume columns for feature rows `feat` (vectorized)."""
        n = len(feat)
        out = {c: np.zeros(n, dtype=np.float64) for c in PAST_VOLUME_NUMERIC_FEATURES}
        gap = np.full(n, -1.0, dtype=np.float64)  # -1 sentinel matches feature_engineering

        keys = _key_series(feat)
        ts = np.asarray(ts_seconds, dtype=np.float64)

        def _counts_for(key_series: pd.Series, windows: dict[str, int], colmap: dict[str, str]):
            # group query rows by key; per key do vectorized searchsorted counts
            codes, uniques = pd.factorize(key_series.astype(str), sort=False)
            for code, uniq in enumerate(uniques):
                times = self.maps_lookup(colmap["_map"], str(uniq))
                if times is None or len(times) == 0:
                    continue
                idx = np.flatnonzero(codes == code)
                q = ts[idx]
                order = np.argsort(q, kind="mergesort")
                qs = q[order]
                idx_sorted = idx[order]
                for col, w in windows.items():
                    hi = np.searchsorted(times, qs, side="left")
                    lo = np.searchsorted(times, qs - w, side="left")
                    vals = (hi - lo).astype(np.float64)
                    out[col][idx_sorted] = vals
                if colmap.get("_gap"):
                    hi = np.searchsorted(times, qs, side="left")
                    has_prev = hi > 0
                    prev_t = np.where(has_prev, times[np.clip(hi - 1, 0, None)], np.nan)
                    g = np.where(has_prev, np.minimum((qs - prev_t) / 60.0, GAP_CAP_MIN), -1.0)
                    gap[idx_sorted] = g

        _counts_for(
            keys["section"],
            {
                "prev_15m_section": 900,
                "prev_1h_section": 3600,
                "prev_6h_section": 21600,
                "prev_24h_section": 86400,
            },
            {"_map": "section", "_gap": True},
        )
        for name, col in [
            ("subdiv", "prev_1h_subdiv"),
            ("division", "prev_1h_division"),
            ("source", "prev_1h_source"),
            ("section_src", "prev_1h_section_same_source"),
        ]:
            _counts_for(keys[name], {col: WINDOW_1H}, {"_map": name})

        res = pd.DataFrame(out, index=feat.index)
        res["time_since_prev_section_min"] = gap
        res["prev_1h_section_ratio_24h"] = (
            res["prev_1h_section"] / (res["prev_24h_section"] + 1.0)
        ).astype("float32")
        res["section_share_of_div_1h"] = (
            res["prev_1h_section"] / (res["prev_1h_division"] + 1.0)
        ).astype("float32")
        res["log1p_prev_1h_section"] = np.log1p(res["prev_1h_section"]).astype("float32")
        res["log1p_prev_1h_subdiv"] = np.log1p(res["prev_1h_subdiv"]).astype("float32")
        # Match column order produced by add_causal_past_volume_features
        ordered = [
            "prev_15m_section", "prev_1h_section", "prev_6h_section", "prev_24h_section",
            "prev_1h_subdiv", "prev_1h_division", "prev_1h_source",
            "prev_1h_section_same_source", "time_since_prev_section_min",
            "prev_1h_section_ratio_24h", "section_share_of_div_1h",
            "log1p_prev_1h_section", "log1p_prev_1h_subdiv",
        ]
        return res[ordered].astype("float32")

    def maps_lookup(self, name: str, key: str) -> Optional[np.ndarray]:
        return self.maps.get(name, {}).get(key)

    # -- causal streaming transform (includes intra-batch history) -------------

    _SEC_WINDOWS = (
        ("prev_15m_section", 900),
        ("prev_1h_section", 3600),
        ("prev_6h_section", 21600),
        ("prev_24h_section", 86400),
    )
    _OTHER_1H = (
        ("subdiv", "prev_1h_subdiv"),
        ("division", "prev_1h_division"),
        ("source", "prev_1h_source"),
        ("section_src", "prev_1h_section_same_source"),
    )

    def transform_causal(self, feat: pd.DataFrame, ts_seconds: np.ndarray) -> pd.DataFrame:
        """Exact causal past-volume features, including earlier rows of `feat` itself.

        Rows are processed in timestamp order; each row's event is added to the
        index only AFTER its features are computed, so no record ever sees itself
        or any later complaint — identical semantics to
        `add_causal_past_volume_features` but for arbitrary batches.
        """
        from bisect import bisect_left, insort

        n = len(feat)
        ts = np.asarray(ts_seconds, dtype=np.float64)
        order = np.argsort(ts, kind="mergesort")
        feat_s = feat.iloc[order].reset_index(drop=True)
        ts_s = ts[order]
        keys = _key_series(feat_s)

        cols = {c: np.zeros(n, dtype=np.float64) for c in PAST_VOLUME_NUMERIC_FEATURES}
        gap = np.full(n, -1.0, dtype=np.float64)
        extras: dict[str, dict[str, list[float]]] = {name: {} for name in self.maps}

        for j in range(n):
            t = float(ts_s[j])

            def _cnt(name: str, key: str, w: int) -> float:
                base = self.maps.get(name, {}).get(key)
                c = 0
                if base is not None and len(base):
                    c += int(np.searchsorted(base, t, "left") - np.searchsorted(base, t - w, "left"))
                ex = extras[name].get(key)
                if ex:
                    c += bisect_left(ex, t) - bisect_left(ex, t - w)
                return float(c)

            sec_key = keys["section"].iat[j]
            for col, w in self._SEC_WINDOWS:
                cols[col][j] = _cnt("section", sec_key, w)

            # gap: latest strictly-earlier event in same section (base + batch)
            last_t = -1.0
            base = self.maps["section"].get(sec_key)
            if base is not None and len(base):
                hi = int(np.searchsorted(base, t, "left"))
                if hi > 0:
                    last_t = float(base[hi - 1])
            ex = extras["section"].get(sec_key)
            if ex:
                hi = bisect_left(ex, t)
                if hi > 0:
                    last_t = max(last_t, float(ex[hi - 1]))
            if last_t >= 0:
                gap[j] = min((t - last_t) / 60.0, GAP_CAP_MIN)

            for name, col in self._OTHER_1H:
                cols[col][j] = _cnt(name, keys[name].iat[j], WINDOW_1H)

            # register this event for subsequent rows
            for name in self.maps:
                k = keys[name].iat[j]
                lst = extras[name].setdefault(k, [])
                insort(lst, t)

        res = pd.DataFrame(cols, index=feat_s.index)
        res["time_since_prev_section_min"] = gap
        res["prev_1h_section_ratio_24h"] = (
            res["prev_1h_section"] / (res["prev_24h_section"] + 1.0)
        )
        res["section_share_of_div_1h"] = (
            res["prev_1h_section"] / (res["prev_1h_division"] + 1.0)
        )
        res["log1p_prev_1h_section"] = np.log1p(res["prev_1h_section"])
        res["log1p_prev_1h_subdiv"] = np.log1p(res["prev_1h_subdiv"])
        ordered = [
            "prev_15m_section", "prev_1h_section", "prev_6h_section", "prev_24h_section",
            "prev_1h_subdiv", "prev_1h_division", "prev_1h_source",
            "prev_1h_section_same_source", "time_since_prev_section_min",
            "prev_1h_section_ratio_24h", "section_share_of_div_1h",
            "log1p_prev_1h_section", "log1p_prev_1h_subdiv",
        ]
        res = res[ordered].astype("float32")
        # restore original row order
        inv = np.empty(n, dtype=np.int64)
        inv[order] = np.arange(n)
        return res.iloc[inv].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Feature frame assembly + train-fit assets
# ---------------------------------------------------------------------------


def _ts_seconds(df: pd.DataFrame) -> np.ndarray:
    # Legacy //1e9 scaling (milliseconds) — must match feature_engineering exactly.
    return (
        combine_date_time(df["complaint_date"], df["complaint_time"])
        .astype("int64")
        .to_numpy()
        // 10**9
    )


def build_v3_features_for(df_new: pd.DataFrame, index: PastVolumeIndex) -> pd.DataFrame:
    """Build the full v3 feature frame for arbitrary intake rows.

    Past-volume features are computed causally, including earlier rows within
    ``df_new`` itself (exact match to `add_causal_past_volume_features`).
    """
    base = build_intake_features_v2(df_new, include_raw_month=False)
    extra = index.transform_causal(base, _ts_seconds(df_new))
    out = base.copy()
    for col in extra.columns:
        out[col] = extra[col].to_numpy()
    return out


def build_intake_frame(df_new: pd.DataFrame) -> pd.DataFrame:
    """Canonical intake feature frame from raw complaint columns.

    Columns are the raw intake fields (same names as the parquet files) so the
    dashboard and scripts can pass either dataframe slices or user-entered
    records. Datetime components are derived here.
    """
    frame = df_new.copy()
    frame = combine_date_time(frame["complaint_date"], frame["complaint_time"])
    return frame


def ensure_inference_assets(force: bool = False) -> dict[str, Any]:
    """Build (once) category vocab + numeric medians + column order from TRAIN."""
    if ASSETS_PATH.exists() and not force:
        return joblib.load(ASSETS_PATH)

    logger.info("Building inference assets from train (one-time)...")
    from src.feature_engineering import add_causal_past_volume_features

    train_df = load_train()
    X_tr_v2 = build_intake_features_v2(train_df, include_raw_month=False)
    X_tr, _ = add_causal_past_volume_features(X_tr_v2, train_df)

    num_cols, cat_cols = get_feature_columns(X_tr)
    vocab = {}
    for c in cat_cols:
        vocab[c] = sorted(X_tr[c].fillna("MISSING").astype(str).unique().tolist())
    medians = {}
    for c in num_cols:
        med = float(X_tr[c].median()) if X_tr[c].notna().any() else 0.0
        medians[c] = med if np.isfinite(med) else 0.0

    assets = {
        "feature_columns": list(X_tr.columns),
        "cat_cols": cat_cols,
        "num_cols": num_cols,
        "cat_vocab": vocab,
        "num_medians": medians,
    }
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(assets, ASSETS_PATH)
    logger.info("Saved inference assets -> %s", ASSETS_PATH)
    return assets


def _history_index() -> PastVolumeIndex:
    """Cached past-volume index over ALL complaints (train+val+test)."""
    cache_path = MODELS_DIR / "past_volume_index.joblib"
    if cache_path.exists():
        return joblib.load(cache_path)
    logger.info("Building past-volume index over full history (one-time)...")
    hist = load_full_history()
    feat = build_intake_features_v2(hist, include_raw_month=False)
    index = PastVolumeIndex.build(feat, hist)
    joblib.dump(index, cache_path)
    return index


# ---------------------------------------------------------------------------
# Model loading & prediction
# ---------------------------------------------------------------------------


def load_model_bundle(name: str) -> Optional[dict[str, Any]]:
    path = MODELS_DIR / name
    if not path.exists():
        logger.warning("Model bundle missing: %s", path)
        return None
    return joblib.load(path)


def _prepare_frames(X: pd.DataFrame, assets: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (catboost-style str frame, lgbm/xgb category-dtype frame)."""
    X = X.reindex(columns=assets["feature_columns"])
    cb = X.copy()
    for c in assets["cat_cols"]:
        cb[c] = cb[c].fillna("MISSING").astype(str)
    for c in assets["num_cols"]:
        med = assets["num_medians"].get(c, 0.0)
        cb[c] = pd.to_numeric(cb[c], errors="coerce").fillna(med).astype("float32")

    gb = X.copy()
    for c in assets["cat_cols"]:
        vocab = assets["cat_vocab"].get(c, [])
        cat_type = pd.CategoricalDtype(categories=vocab)
        s = gb[c].fillna("MISSING").astype(str)
        gb[c] = s.astype(cat_type)
    for c in assets["num_cols"]:
        med = assets["num_medians"].get(c, 0.0)
        gb[c] = pd.to_numeric(gb[c], errors="coerce").fillna(med).astype("float32")
    return cb, gb


def predict_complaint_type(X: pd.DataFrame, bundle: Optional[dict[str, Any]] = None, assets: Optional[dict[str, Any]] = None) -> tuple[np.ndarray, list[str]]:
    """Return (class-probability matrix [n, n_classes], label list)."""
    bundle = bundle or load_model_bundle("best_complaint_classifier.joblib")
    assets = assets or ensure_inference_assets()
    if bundle is None:
        raise FileNotFoundError("best_complaint_classifier.joblib not found")
    cb, gb = _prepare_frames(X, assets)
    extra = bundle.get("extra", {})
    etype = extra.get("type")
    model = bundle["model"]
    if etype == "catboost":
        from catboost import Pool

        probs = model.predict_proba(Pool(cb, cat_features=extra.get("cats", assets["cat_cols"])))
    elif etype in ("lgbm", "xgb", "sklearn_ord", "direct_lgbm", "direct_lgbm_cal"):
        probs = model.predict_proba(gb)
    else:
        raise ValueError(f"Unknown complaint artifact type: {etype}")
    labels = bundle["labels"]
    return np.asarray(probs, dtype=np.float64), list(labels)


def predict_office(X: pd.DataFrame, bundle: Optional[dict[str, Any]] = None, assets: Optional[dict[str, Any]] = None) -> tuple[np.ndarray, list[str]]:
    """Return (office_probs[n,3], office_labels)."""
    bundle = bundle or load_model_bundle("best_office_router.joblib")
    assets = assets or ensure_inference_assets()
    if bundle is None:
        raise FileNotFoundError("best_office_router.joblib not found")
    _, gb = _prepare_frames(X, assets)
    artifact = bundle.get("artifact", {})
    etype = artifact.get("type")
    office_labels = bundle["office_labels"]
    if etype == "direct_lgbm_cal":
        model = artifact["model"]
        mults = np.asarray(artifact["multipliers"], dtype=np.float64)
        raw = model.predict_proba(gb)
        scaled = raw * mults[None, :]
        # Return scaled probabilities renormalized for display
        probs = scaled / scaled.sum(axis=1, keepdims=True)
        return probs, office_labels
    if etype in ("direct_lgbm", "direct_xgb", "direct_catboost", "direct_et", "direct_rf"):
        model = artifact["model"]
        if etype == "direct_catboost":
            cb, _ = _prepare_frames(X, assets)
            from catboost import Pool

            probs = model.predict_proba(Pool(cb, cat_features=artifact.get("cats", assets["cat_cols"])))
        else:
            probs = model.predict_proba(gb)
        return probs, office_labels
    if etype in ("mapped", "hier_raw", "hier_cal"):
        # Hierarchical: P(type|x) @ P(office|type), optional multipliers
        type_model = artifact["type_model"]
        cb, gb2 = _prepare_frames(X, assets)
        extra_t = bundle.get("extra", {})
        if getattr(type_model, "__class__", None) and "CatBoost" in type_model.__class__.__name__:
            from catboost import Pool

            type_probs = type_model.predict_proba(Pool(cb, cat_features=assets["cat_cols"]))
        else:
            type_probs = type_model.predict_proba(gb2)
        trans = np.asarray(bundle["trans_matrix"], dtype=np.float64)
        office_probs = type_probs @ trans
        if etype == "hier_cal":
            mults = np.asarray(artifact["multipliers"], dtype=np.float64)
            office_probs = office_probs * mults[None, :]
        office_probs = office_probs / office_probs.sum(axis=1, keepdims=True)
        return office_probs, office_labels
    raise ValueError(f"Unknown office artifact type: {etype}")


def predict_emergency(X: pd.DataFrame, bundle: Optional[dict[str, Any]] = None, assets: Optional[dict[str, Any]] = None) -> tuple[np.ndarray, float]:
    """Return (P(emergency) per row, tuned_threshold)."""
    bundle = bundle or load_model_bundle("best_emergency_detector.joblib")
    assets = assets or ensure_inference_assets()
    if bundle is None:
        raise FileNotFoundError("best_emergency_detector.joblib not found")
    cb, _ = _prepare_frames(X, assets)
    extra = bundle.get("extra", {})
    model = bundle["model"]
    if extra.get("type") == "catboost":
        from catboost import Pool

        probs = model.predict_proba(Pool(cb, cat_features=extra.get("cats", assets["cat_cols"])))[:, 1]
    elif extra.get("type") == "lgbm":
        _, gb = _prepare_frames(X, assets)
        probs = model.predict_proba(gb)[:, 1]
    else:
        _, gb = _prepare_frames(X, assets)
        probs = model.predict_proba(gb)[:, 1]
    return np.asarray(probs, dtype=float), float(bundle.get("tuned_threshold", 0.5))


def predict_resolution_hours(X_raw: pd.DataFrame, bundle: Optional[dict[str, Any]] = None, assets: Optional[dict[str, Any]] = None, index: Optional["PastVolumeIndex"] = None) -> np.ndarray:
    """Predict resolution hours (inverse log1p transform, clipped >= 0).

    ``X_raw`` is the raw intake frame; the same leakage-safe v3 feature set used
    in training is rebuilt here (timestamps -> cyclical features + causal
    past-volume counts). The saved bundle stores ``extra.type`` in
    {lgbm, xgb, catboost, dummy}.
    """
    bundle = bundle or load_model_bundle("best_resolution_regressor.joblib")
    if bundle is None:
        raise FileNotFoundError("best_resolution_regressor.joblib not found")
    assets = assets or ensure_inference_assets()
    index = index or _history_index()
    X_v3 = build_v3_features_for(X_raw, index)
    cb, gb = _prepare_frames(X_v3, assets)

    model = bundle["model"]
    extra = bundle.get("extra", {})
    etype = extra.get("type")

    if etype == "catboost":
        from catboost import Pool

        pred_log = model.predict(Pool(cb, cat_features=extra.get("cats", assets["cat_cols"])))
    elif etype in ("lgbm", "xgb"):
        pred_log = model.predict(gb)
    elif etype == "dummy":
        med = model.get("median_log") if isinstance(model, dict) else None
        pred_log = np.full(len(X_raw), float(med if med is not None else 0.0))
    else:
        raise ValueError(f"Unknown regressor artifact type: {etype}")
    return np.clip(np.expm1(np.asarray(pred_log, dtype=np.float64)), 0.0, None)


def run_all_predictions(df_new: pd.DataFrame, index: Optional[PastVolumeIndex] = None) -> dict[str, Any]:
    """End-to-end intake->predictions for a DataFrame of new complaints."""
    assets = ensure_inference_assets()
    index = index or _history_index()
    X = build_v3_features_for(df_new, index)

    out: dict[str, Any] = {"n": len(df_new)}

    cb_bundle = load_model_bundle("best_complaint_classifier.joblib")
    if cb_bundle:
        probs, labels = predict_complaint_type(X, cb_bundle, assets)
        pred_idx = probs.argmax(axis=1)
        out["complaint_type"] = [labels[i] for i in pred_idx]
        out["complaint_type_probs"] = probs
        out["complaint_type_labels"] = labels

    off_bundle = load_model_bundle("best_office_router.joblib")
    if off_bundle:
        probs, labels = predict_office(X, off_bundle, assets)
        pred_idx = probs.argmax(axis=1)
        out["office"] = [labels[i] for i in pred_idx]
        out["office_probs"] = probs
        out["office_labels"] = labels

    em_bundle = load_model_bundle("best_emergency_detector.joblib")
    if em_bundle:
        probs, th = predict_emergency(X, em_bundle, assets)
        out["emergency_prob"] = probs
        out["emergency_flag"] = probs >= th
        out["emergency_threshold"] = th

    res_bundle = load_model_bundle("best_resolution_regressor.joblib")
    if res_bundle:
        out["resolution_hours_pred"] = predict_resolution_hours(df_new, res_bundle, assets, index=index)

    # SLA deadlines / breach risk (rules file + optional resolution model)
    try:
        from src.sla_monitor import (
            add_predicted_breach_risk,
            compute_sla_table,
            parse_response_time_rules,
        )

        df_raw = df_new.copy()
        sla_df = compute_sla_table(df_raw, rules=parse_response_time_rules())
        out["sla"] = sla_df
        res_bundle = load_model_bundle("best_resolution_regressor.joblib")
        if res_bundle and "resolution_hours_pred" in out:
            out["sla"] = add_predicted_breach_risk(
                sla_df, out["resolution_hours_pred"]
            )
    except Exception as exc:  # noqa: BLE001 - SLA is best-effort in batch mode
        logger.warning("SLA evaluation skipped: %s", exc)

    return out
