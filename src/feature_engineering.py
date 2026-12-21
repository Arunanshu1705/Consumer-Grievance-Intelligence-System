"""Leakage-safe feature engineering for intake-only complaint features.

All stateful transformations (e.g., OneHotEncoder categories, scaling) are fit
strictly on the training set inside scikit-learn Pipelines.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from src.config import RAW_CATEGORICAL_FEATURES
from src.preprocessing import (
    combine_date_time,
    select_intake_features,
    timestamps_to_unix_seconds,
)

ENGINEERED_NUMERIC_FEATURES = [
    "hour",
    "day",
    "day_of_week",
    "month",
    "is_weekend",
    "is_business_hours",
]

ENGINEERED_CATEGORICAL_FEATURES = [
    "time_of_day",
]

ALL_CATEGORICAL_FEATURES = RAW_CATEGORICAL_FEATURES + ENGINEERED_CATEGORICAL_FEATURES


def _map_time_of_day(hour: pd.Series) -> pd.Series:
    """Map hour of day [0..23] into interpretable coarse buckets."""
    conditions = [
        (hour >= 0) & (hour < 6),
        (hour >= 6) & (hour < 12),
        (hour >= 12) & (hour < 17),
        (hour >= 17) & (hour < 21),
        (hour >= 21) & (hour <= 23),
    ]
    choices = ["night", "morning", "afternoon", "evening", "late_night"]
    return pd.Series(
        np.select(conditions, choices, default="unknown"),
        index=hour.index,
        dtype="object",
    )


def build_intake_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extract leakage-safe temporal, geographical, and categorical features.

    Accepts a raw DataFrame (train, val, or test) and immediately restricts it
    to ALLOWED_INTAKE_FEATURES before computing derived temporal features.
    """
    raw = select_intake_features(df)
    reg_dt = combine_date_time(raw["complaint_date"], raw["complaint_time"])

    features = pd.DataFrame(index=raw.index)

    # Temporal features from complaint registration timestamp
    features["hour"] = reg_dt.dt.hour
    features["day"] = reg_dt.dt.day
    features["day_of_week"] = reg_dt.dt.dayofweek  # 0=Mon, 6=Sun
    features["month"] = reg_dt.dt.month
    features["is_weekend"] = (reg_dt.dt.dayofweek >= 5).astype("float64")
    features.loc[reg_dt.isna(), "is_weekend"] = np.nan

    # Standard utility business hours: Mon-Sat, 09:00-17:59
    is_biz = (
        (reg_dt.dt.dayofweek < 6)
        & (reg_dt.dt.hour >= 9)
        & (reg_dt.dt.hour < 18)
    ).astype("float64")
    is_biz.loc[reg_dt.isna()] = np.nan
    features["is_business_hours"] = is_biz

    features["time_of_day"] = _map_time_of_day(features["hour"])

    # Raw geographical hierarchy + channel + consumer attributes
    for col in RAW_CATEGORICAL_FEATURES:
        # Preserve missingness cleanly while stripping whitespace
        s = raw[col].astype("string").str.strip()
        features[col] = s.where(s.notna() & (s != ""), other=pd.NA).astype("object")

    return features[ENGINEERED_NUMERIC_FEATURES + ALL_CATEGORICAL_FEATURES]


def build_linear_preprocessor() -> "ColumnTransformer":
    """Create a sparse, leakage-safe ColumnTransformer for linear baselines.

    sklearn.compose/impute/preprocessing imports are deferred to call time:
    this environment's Application Control policy blocks several sklearn native
    binaries, and the tree/boosting pipelines do not need this preprocessor.
    """
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="MISSING")),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    min_frequency=10,
                    sparse_output=True,
                ),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, ENGINEERED_NUMERIC_FEATURES),
            ("cat", categorical_pipeline, ALL_CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


# =============================================================================
# Phase 2 Feature Engineering (additive; Phase 1 functions above stay unchanged)
# =============================================================================

CYCLICAL_NUMERIC_FEATURES = [
    "hour",
    "day",
    "day_of_week",
    "is_weekend",
    "is_business_hours",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "month_sin",
    "month_cos",
    "is_night",
]

INTERACTION_CATEGORICAL_FEATURES = [
    "source_x_category",
    "source_x_segment",
    "circle_x_segment",
    "geo_subdiv_key",
    "geo_section_key",
]

PAST_VOLUME_NUMERIC_FEATURES = [
    "prev_1h_section",
    "prev_6h_section",
    "prev_24h_section",
    "prev_1h_subdiv",
    "prev_1h_division",
    "prev_1h_source",
    "prev_1h_section_ratio_24h",
    "time_since_prev_section_min",
    "prev_1h_section_same_source",
    "prev_15m_section",
]


def _compute_past_window_counts(
    ts_seconds: np.ndarray,
    group_codes: np.ndarray,
    windows_seconds: list[int],
    compute_gap: bool = False,
) -> tuple[dict[int, np.ndarray], Optional[np.ndarray]]:
    """Compute STRICTLY causal rolling counts (prior timestamps only, closed left).

    Uses `searchsorted(..., side='left')` inside each chronologically sorted group,
    so neither the current record nor any future/same-second record is ever counted.
    """
    n = len(ts_seconds)
    out = {w: np.zeros(n, dtype=np.float32) for w in windows_seconds}
    gap = np.full(n, -1.0, dtype=np.float32) if compute_gap else None

    valid_ts_mask = np.isfinite(ts_seconds)
    if not valid_ts_mask.any():
        return out, gap

    valid_idx = np.flatnonzero(valid_ts_mask)
    ts_valid = ts_seconds[valid_idx]
    gc_valid = group_codes[valid_idx]

    # Sort primarily by group code, secondarily by timestamp
    order_local = np.lexsort((ts_valid, gc_valid))
    g_sorted = gc_valid[order_local]
    t_sorted = ts_valid[order_local]
    orig_sorted = valid_idx[order_local]

    # Locate contiguous group boundaries
    boundaries = np.flatnonzero(np.diff(g_sorted)) + 1
    starts = np.concatenate(([0], boundaries))
    ends = np.concatenate((boundaries, [len(ts_valid)]))

    for s, e in zip(starts, ends):
        ts_g = t_sorted[s:e]
        idx_g = orig_sorted[s:e]
        # `left` index gives count of elements strictly < t
        hi = np.searchsorted(ts_g, ts_g, side="left")
        for w in windows_seconds:
            lo = np.searchsorted(ts_g, ts_g - w, side="left")
            out[w][idx_g] = (hi - lo).astype(np.float32)
        if gap is not None:
            # Time since strictly previous complaint in same group (minutes)
            prev_pos = hi - 1
            valid = prev_pos >= 0
            g_vals = np.full(len(ts_g), -1.0, dtype=np.float32)
            if valid.any():
                dt_min = (ts_g[valid] - ts_g[prev_pos[valid]]) / 60.0
                g_vals[valid] = np.clip(dt_min, 0.0, 10080.0).astype(np.float32)  # cap at 7 days
            gap[idx_g] = g_vals

    return out, gap


def build_intake_features_v2(
    df: pd.DataFrame,
    include_raw_month: bool = False,
) -> pd.DataFrame:
    """Build cyclical temporal + geographical hierarchy + interaction features (no leakage)."""
    base = build_intake_features(df)
    raw = select_intake_features(df)
    reg_dt = combine_date_time(raw["complaint_date"], raw["complaint_time"])

    out = pd.DataFrame(index=base.index)
    out["hour"] = base["hour"].astype("float32")
    out["day"] = base["day"].astype("float32")
    out["day_of_week"] = base["day_of_week"].astype("float32")
    if include_raw_month:
        out["month"] = base["month"].astype("float32")
    out["is_weekend"] = base["is_weekend"].astype("float32")
    out["is_business_hours"] = base["is_business_hours"].astype("float32")

    # Cyclical encodings (prevents raw month=1 vs month=12 extrapolation!)
    hour_f = base["hour"].astype("float64")
    dow_f = base["day_of_week"].astype("float64")
    month_f = base["month"].astype("float64")
    out["hour_sin"] = np.sin(2.0 * np.pi * hour_f / 24.0).astype("float32")
    out["hour_cos"] = np.cos(2.0 * np.pi * hour_f / 24.0).astype("float32")
    out["dow_sin"] = np.sin(2.0 * np.pi * dow_f / 7.0).astype("float32")
    out["dow_cos"] = np.cos(2.0 * np.pi * dow_f / 7.0).astype("float32")
    out["month_sin"] = np.sin(2.0 * np.pi * (month_f - 1.0) / 12.0).astype("float32")
    out["month_cos"] = np.cos(2.0 * np.pi * (month_f - 1.0) / 12.0).astype("float32")
    out["is_night"] = ((hour_f < 6) | (hour_f >= 21)).astype("float32")

    # Preserve raw categorical columns
    for col in ALL_CATEGORICAL_FEATURES:
        out[col] = base[col].fillna("MISSING").astype(str)

    # Hierarchical geo & source/tariff interaction features
    out["source_x_category"] = out["source"] + "__" + out["category"]
    out["source_x_segment"] = out["source"] + "__" + out["segment_rural_urban"]
    out["circle_x_segment"] = out["circle_name"] + "__" + out["segment_rural_urban"]
    out["geo_subdiv_key"] = out["division_name"] + "__" + out["sub_division_name"]
    out["geo_section_key"] = out["sub_division_name"] + "__" + out["section_name"]

    # Minute-of-day continuous signal (fine-grained within hour)
    minute_of_day = (
        reg_dt.dt.hour.fillna(0) * 60 + reg_dt.dt.minute.fillna(0)
    ).astype("float32")
    out["minute_of_day"] = minute_of_day
    out["is_month_start"] = (reg_dt.dt.day <= 5).astype("float32")
    out["is_month_end"] = (reg_dt.dt.day >= 26).astype("float32")

    return out


def add_causal_past_volume_features(
    train_feat: pd.DataFrame,
    train_raw: pd.DataFrame,
    val_feat: Optional[pd.DataFrame] = None,
    val_raw: Optional[pd.DataFrame] = None,
) -> tuple[pd.DataFrame, Optional[pd.DataFrame]]:
    """Append STRICTLY past-only rolling complaint volume features (outage-burst proxy).

    When `val_raw` is provided, its history includes earlier `train` complaints and
    strictly earlier `val` complaints (zero future leakage, zero target usage).
    """
    tr_raw = select_intake_features(train_raw)
    tr_ts = timestamps_to_unix_seconds(
        combine_date_time(tr_raw["complaint_date"], tr_raw["complaint_time"])
    )

    if val_raw is not None and val_feat is not None:
        va_raw = select_intake_features(val_raw)
        va_ts = timestamps_to_unix_seconds(
            combine_date_time(va_raw["complaint_date"], va_raw["complaint_time"])
        )
        n_tr = len(tr_raw)
        ts_all = np.concatenate([tr_ts, va_ts])
        combined_cat = pd.concat(
            [
                train_feat[["geo_section_key", "geo_subdiv_key", "division_name", "source"]],
                val_feat[["geo_section_key", "geo_subdiv_key", "division_name", "source"]],
            ],
            ignore_index=True,
        )
    else:
        n_tr = len(tr_raw)
        ts_all = tr_ts
        combined_cat = train_feat[["geo_section_key", "geo_subdiv_key", "division_name", "source"]].reset_index(drop=True)

    sec_codes = pd.Categorical(combined_cat["geo_section_key"]).codes
    sub_codes = pd.Categorical(combined_cat["geo_subdiv_key"]).codes
    div_codes = pd.Categorical(combined_cat["division_name"]).codes
    src_codes = pd.Categorical(combined_cat["source"]).codes
    sec_src_codes = pd.Categorical(
        combined_cat["geo_section_key"] + "__" + combined_cat["source"]
    ).codes

    sec_counts, sec_gap = _compute_past_window_counts(
        ts_all, sec_codes, windows_seconds=[900, 3600, 21600, 86400], compute_gap=True
    )
    sub_counts, _ = _compute_past_window_counts(ts_all, sub_codes, windows_seconds=[3600])
    div_counts, _ = _compute_past_window_counts(ts_all, div_codes, windows_seconds=[3600])
    src_counts, _ = _compute_past_window_counts(ts_all, src_codes, windows_seconds=[3600])
    sec_src_counts, _ = _compute_past_window_counts(ts_all, sec_src_codes, windows_seconds=[3600])

    extra = pd.DataFrame(
        {
            "prev_15m_section": sec_counts[900],
            "prev_1h_section": sec_counts[3600],
            "prev_6h_section": sec_counts[21600],
            "prev_24h_section": sec_counts[86400],
            "prev_1h_subdiv": sub_counts[3600],
            "prev_1h_division": div_counts[3600],
            "prev_1h_source": src_counts[3600],
            "prev_1h_section_same_source": sec_src_counts[3600],
            "time_since_prev_section_min": sec_gap,
        }
    )
    # Relative burst intensity: share of last 24h section complaints occurring in last 1h
    extra["prev_1h_section_ratio_24h"] = (
        extra["prev_1h_section"] / (extra["prev_24h_section"] + 1.0)
    ).astype("float32")
    # Share of division's last-hour burst concentrated in this section
    extra["section_share_of_div_1h"] = (
        extra["prev_1h_section"] / (extra["prev_1h_division"] + 1.0)
    ).astype("float32")
    # Log-compressed burst magnitude for linear/tree stability
    extra["log1p_prev_1h_section"] = np.log1p(extra["prev_1h_section"]).astype("float32")
    extra["log1p_prev_1h_subdiv"] = np.log1p(extra["prev_1h_subdiv"]).astype("float32")

    tr_out = train_feat.copy()
    for col in extra.columns:
        tr_out[col] = extra[col].iloc[:n_tr].to_numpy()

    if val_feat is not None and val_raw is not None:
        va_out = val_feat.copy()
        for col in extra.columns:
            va_out[col] = extra[col].iloc[n_tr:].to_numpy()
        return tr_out, va_out

    return tr_out, None


def get_feature_columns(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Split a feature DataFrame into (numeric_cols, categorical_cols)."""
    num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    cat_cols = [c for c in df.columns if c not in num_cols]
    return num_cols, cat_cols


def fit_ordinal_encode(
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str], dict[str, list[str]]]:
    """Fit category vocabularies strictly on train and return integer-coded DataFrames."""
    num_cols, cat_cols = get_feature_columns(X_train)
    tr = X_train.copy()
    va = X_val.copy()
    vocab: dict[str, list[str]] = {}

    for c in cat_cols:
        tr_s = tr[c].fillna("MISSING").astype(str)
        va_s = va[c].fillna("MISSING").astype(str)
        cats = sorted(tr_s.unique().tolist())
        vocab[c] = cats
        cat_type = pd.CategoricalDtype(categories=cats)
        tr[c] = tr_s.astype(cat_type).cat.codes.astype("int32")
        # Unseen categories get code -1 (handled cleanly by tree models)
        va[c] = va_s.astype(cat_type).cat.codes.astype("int32")

    for c in num_cols:
        med = float(tr[c].median()) if tr[c].notna().any() else 0.0
        tr[c] = tr[c].fillna(med).astype("float32")
        va[c] = va[c].fillna(med).astype("float32")

    return tr, va, cat_cols, vocab


def build_category_frame_for_boosting(
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Prepare pandas `category` dtype frames fit strictly on train for XGBoost/LightGBM."""
    num_cols, cat_cols = get_feature_columns(X_train)
    tr = X_train.copy()
    va = X_val.copy()

    for c in cat_cols:
        tr_s = tr[c].fillna("MISSING").astype(str)
        va_s = va[c].fillna("MISSING").astype(str)
        cats = sorted(tr_s.unique().tolist())
        cat_type = pd.CategoricalDtype(categories=cats)
        tr[c] = tr_s.astype(cat_type)
        va[c] = va_s.astype(cat_type)

    for c in num_cols:
        med = float(tr[c].median()) if tr[c].notna().any() else 0.0
        tr[c] = tr[c].fillna(med).astype("float32")
        va[c] = va[c].fillna(med).astype("float32")

    return tr, va, cat_cols

