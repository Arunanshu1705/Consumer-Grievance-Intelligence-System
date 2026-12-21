"""Schema validation, leakage guardrails, timestamp parsing, and data quality checks."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
import pandas as pd

from src.config import (
    ALLOWED_INTAKE_FEATURES,
    FORBIDDEN_FEATURE_COLUMNS,
    TARGET_COMPLAINT_TYPE,
    TARGET_OFFICE,
)


def assert_no_leakage(columns: list[str]) -> None:
    """Raise ValueError if any forbidden/post-intake column is present in features."""
    leaked = [col for col in columns if col in FORBIDDEN_FEATURE_COLUMNS]
    if leaked:
        raise ValueError(
            f"Data leakage detected! Forbidden columns in model inputs: {leaked}"
        )
    unexpected = [col for col in columns if col not in ALLOWED_INTAKE_FEATURES]
    if unexpected:
        raise ValueError(
            f"Unexpected feature columns not in ALLOWED_INTAKE_FEATURES: {unexpected}"
        )


def select_intake_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a clean copy containing ONLY allowed intake columns."""
    missing = [col for col in ALLOWED_INTAKE_FEATURES if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required intake columns: {missing}")
    X = df[ALLOWED_INTAKE_FEATURES].copy()
    assert_no_leakage(list(X.columns))
    return X


def combine_date_time(date_series: pd.Series, time_series: pd.Series) -> pd.Series:
    """Combine a date column and an HH:MM:SS string column into timestamps.

    Invalid or missing values are coerced to NaT rather than raising errors.
    """
    dates = pd.to_datetime(date_series, errors="coerce").dt.strftime("%Y-%m-%d")
    times = time_series.astype("string").str.strip()
    combined = dates + " " + times
    # Mask rows where either date or time was missing
    invalid_mask = dates.isna() | times.isna() | (times == "")
    combined = combined.where(~invalid_mask, pd.NA)
    return pd.to_datetime(combined, format="%Y-%m-%d %H:%M:%S", errors="coerce")


def timestamps_to_unix_seconds(values: pd.Series | pd.DatetimeIndex | Any) -> np.ndarray:
    """Convert timestamps of any datetime resolution (s, ms, us, ns) to Unix seconds.

    Timezone convention:
    - Timezone-aware timestamps are converted to UTC before stripping timezone info.
    - Timezone-naive timestamps (such as DISCOM local wall-clock registration times)
      are measured relative to naive ``1970-01-01 00:00:00`` without applying an
      implicit host-timezone offset.
    - Missing, invalid, or ``NaT`` values yield ``np.nan`` in a ``float64`` array.
    """
    if isinstance(values, pd.Series):
        s = values
    else:
        s = pd.Series(values)

    if len(s) == 0:
        return np.empty(0, dtype=np.float64)

    if isinstance(s.dtype, pd.DatetimeTZDtype):
        s_naive = s.dt.tz_convert("UTC").dt.tz_localize(None)
    elif pd.api.types.is_datetime64_any_dtype(s.dtype):
        s_naive = s
    elif s.dtype == object and any(
        getattr(v, "tzinfo", None) is not None for v in s if pd.notna(v)
    ):
        parsed_utc = pd.to_datetime(s, errors="coerce", utc=True)
        s_naive = parsed_utc.dt.tz_localize(None)
    else:
        parsed = pd.to_datetime(s, errors="coerce")
        if isinstance(parsed.dtype, pd.DatetimeTZDtype):
            s_naive = parsed.dt.tz_convert("UTC").dt.tz_localize(None)
        elif pd.api.types.is_datetime64_any_dtype(parsed.dtype):
            s_naive = parsed
        else:
            # Mixed-timezone string or heterogeneous object inputs
            parsed_utc = pd.to_datetime(s, errors="coerce", utc=True)
            s_naive = parsed_utc.dt.tz_localize(None)

    return (s_naive - pd.Timestamp("1970-01-01")).dt.total_seconds().to_numpy(dtype=np.float64)


def compute_resolution_hours(df: pd.DataFrame) -> pd.Series:
    """Derive resolution duration in hours (training/validation analysis ONLY).

    Never pass the returned series into intake-time model features.
    """
    registered_at = combine_date_time(df["complaint_date"], df["complaint_time"])
    completed_at = combine_date_time(df["completion_by_date"], df["completion_time"])
    return (completed_at - registered_at).dt.total_seconds() / 3600.0


def run_data_quality_checks(
    train_df: pd.DataFrame,
    val_df: Optional[pd.DataFrame] = None,
    test_df: Optional[pd.DataFrame] = None,
    rules_df: Optional[pd.DataFrame] = None,
) -> dict[str, Any]:
    """Run comprehensive data quality checks across available splits."""
    report: dict[str, Any] = {}

    def _check_split(df: pd.DataFrame, is_labeled: bool) -> dict[str, Any]:
        missing_counts = {
            col: int(cnt) for col, cnt in df.isnull().sum().items() if cnt > 0
        }
        dup_rows = int(df.duplicated().sum())
        dup_ids = (
            int(df["complaint_id"].duplicated().sum())
            if "complaint_id" in df.columns
            else None
        )
        reg_dt = combine_date_time(df["complaint_date"], df["complaint_time"])
        invalid_reg_dt = int(reg_dt.isna().sum())

        info: dict[str, Any] = {
            "rows": int(len(df)),
            "columns": int(df.shape[1]),
            "column_names": list(df.columns),
            "missing_values": missing_counts,
            "total_missing_cells": int(df.isnull().sum().sum()),
            "duplicate_rows": dup_rows,
            "duplicate_complaint_ids": dup_ids,
            "invalid_registration_timestamps": invalid_reg_dt,
            "date_min": str(reg_dt.min()) if reg_dt.notna().any() else None,
            "date_max": str(reg_dt.max()) if reg_dt.notna().any() else None,
        }

        if is_labeled:
            res_hrs = compute_resolution_hours(df)
            valid_res = res_hrs.dropna()
            info["missing_targets"] = {
                TARGET_COMPLAINT_TYPE: int(df[TARGET_COMPLAINT_TYPE].isna().sum()),
                TARGET_OFFICE: int(df[TARGET_OFFICE].isna().sum()),
            }
            info["resolution_hours_summary"] = {
                "valid_count": int(len(valid_res)),
                "missing_count": int(res_hrs.isna().sum()),
                "negative_count": int((valid_res < 0).sum()),
                "zero_count": int((valid_res == 0).sum()),
                "gt_720h_30d_count": int((valid_res > 720).sum()),
                "min": round(float(valid_res.min()), 4) if len(valid_res) else None,
                "median": round(float(valid_res.median()), 4) if len(valid_res) else None,
                "p90": round(float(np.percentile(valid_res, 90)), 4) if len(valid_res) else None,
                "p95": round(float(np.percentile(valid_res, 95)), 4) if len(valid_res) else None,
                "p99": round(float(np.percentile(valid_res, 99)), 4) if len(valid_res) else None,
                "max": round(float(valid_res.max()), 4) if len(valid_res) else None,
            }
            # Whitespace / empty string checks on categorical columns
            cat_cols = [c for c in ALLOWED_INTAKE_FEATURES if c not in ("complaint_date", "complaint_time")]
            empty_str_counts = {}
            for col in cat_cols:
                s = df[col].astype("string")
                cnt = int((s.str.strip() == "").fillna(False).sum())
                if cnt > 0:
                    empty_str_counts[col] = cnt
            info["empty_string_values"] = empty_str_counts

        return info

    report["train"] = _check_split(train_df, is_labeled=True)

    if val_df is not None:
        report["val"] = _check_split(val_df, is_labeled=True)
        # Check unseen categories in val relative to train
        unseen_in_val: dict[str, int] = {}
        for col in [c for c in ALLOWED_INTAKE_FEATURES if c not in ("complaint_date", "complaint_time")]:
            train_vals = set(train_df[col].dropna().astype(str).unique())
            val_vals = set(val_df[col].dropna().astype(str).unique())
            diff = val_vals - train_vals
            if diff:
                unseen_in_val[col] = len(diff)
        report["unseen_categories_val_vs_train"] = unseen_in_val

        # Check chronological separation
        train_max = pd.to_datetime(train_df["complaint_date"]).max()
        val_min = pd.to_datetime(val_df["complaint_date"]).min()
        report["chronological_check_train_val"] = {
            "train_max_date": str(train_max.date()),
            "val_min_date": str(val_min.date()),
            "strictly_chronological": bool(val_min > train_max),
        }

    if test_df is not None:
        # Schema verification only — do not leak test statistics into modeling decisions
        leaked_present = [c for c in FORBIDDEN_FEATURE_COLUMNS if c in test_df.columns and c != "complaint_id"]
        missing_intake = [c for c in ALLOWED_INTAKE_FEATURES if c not in test_df.columns]
        report["test_schema_verification"] = {
            "rows": int(len(test_df)),
            "columns": int(test_df.shape[1]),
            "column_names": list(test_df.columns),
            "missing_intake_columns": missing_intake,
            "withheld_target_columns_absent": len(leaked_present) == 0,
            "unexpected_target_columns_found": leaked_present,
        }

    if rules_df is not None:
        report["response_time_rules"] = {
            "rows": int(len(rules_df)),
            "columns": list(rules_df.columns),
            "missing_values": {
                col: int(cnt) for col, cnt in rules_df.isnull().sum().items() if cnt > 0
            },
        }

    return report
