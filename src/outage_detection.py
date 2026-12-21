"""Phase 3 Module C (part 2) — Area-level outage-cluster detection.

Detects unusual concentrations of **No Power Supply** complaints within a
geographic area (section / sub-division / division) and a short time window —
a proxy for localized outages (feeder/DT failures), NOT confirmed outages.

Methods compared
----------------
1. ``rule_threshold``      — raw count in (geo, bin) >= calibrated threshold.
2. ``rolling_baseline_z``  — z-score vs the SAME geo's trailing same-hour-of-week
                             baseline (strictly past data only -> time-safe).
3. ``robust_mad``          — unsupervised robust z-score using median/MAD of the
                             trailing baseline (IsolationForest-style anomaly
                             detection is unavailable because the Windows
                             Application Control policy blocks sklearn.ensemble
                             native binaries; robust statistics serve as the
                             distribution-free anomaly detector).

All features are computed exclusively from information available at detection
time: event timestamps and geo labels of No-Power-Supply complaints only.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import pandas as pd

from src.config import REPORTS_DIR
from src.preprocessing import combine_date_time

logger = logging.getLogger(__name__)

EVAL_JSON = REPORTS_DIR / "cluster_detection_evaluation.json"
NPS_PATTERN = "No Power Supply"


@dataclass
class OutageConfig:
    geo_level: str = "section_name"
    bin_hours: float = 1.0
    baseline_weeks: int = 4          # trailing same-hour-of-week samples
    min_count: int = 8                # minimum events for any alert
    z_threshold: float = 4.0
    mad_threshold: float = 4.0
    rule_count_threshold: Optional[int] = None  # auto-calibrated on train if None


def is_no_power_supply(df: pd.DataFrame) -> pd.Series:
    """Boolean mask of No Power Supply complaints (type or sub-type)."""
    mask = pd.Series(False, index=df.index)
    for col in ("complaint_sub_type", "complaint_type"):
        if col in df.columns:
            mask |= df[col].astype("string").str.contains(NPS_PATTERN, case=False, na=False)
    return mask


def _hourly_counts(
    events: pd.DataFrame, geo_col: str, bin_hours: float
) -> tuple[pd.DataFrame, pd.DatetimeIndex]:
    """Return (geo x bin) count matrix on a regular time grid."""
    ev = events.dropna(subset=["_registered_at", geo_col]).copy()
    ev["_bin"] = ev["_registered_at"].dt.floor(f"{int(bin_hours * 60)}min")
    counts = (
        ev.groupby([geo_col, "_bin"]).size().unstack(fill_value=0)
    )
    if counts.empty:
        return counts, pd.DatetimeIndex([])
    counts.index.name = geo_col
    full_idx = pd.date_range(counts.columns.min(), counts.columns.max(), freq=f"{int(bin_hours * 60)}min")
    counts = counts.reindex(columns=full_idx, fill_value=0)
    return counts, full_idx


def _lag_matrix(counts: np.ndarray, bin_hours: float, weeks: int) -> np.ndarray:
    """Matrix S[l, t] = count at t - lag_l for the `weeks` same-hour-of-week lags."""
    n = len(counts)
    offset = int(round((7 * 24) / bin_hours))
    lags = [offset * k for k in range(1, weeks + 1) if offset * k < n]
    if not lags:
        return np.full((0, n), np.nan)
    c = counts.astype(np.float64)
    return np.stack(
        [np.concatenate([np.full(lag, np.nan), c[: n - lag]]) for lag in lags]
    )


def _trailing_baseline_z(S: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean/std/n over the lag matrix -> (mean, std, n_samples) per cell."""
    n = S.shape[1]
    nan = np.full(n, np.nan)
    if S.shape[0] == 0:
        return nan.copy(), nan.copy(), np.zeros(n, dtype=np.int32)
    valid = ~np.isnan(S)
    nsamp = valid.sum(axis=0).astype(np.int32)
    S_safe = np.where(valid, S, 0.0)
    mean = S_safe.sum(axis=0) / np.maximum(nsamp, 1)
    var = (S_safe**2).sum(axis=0) / np.maximum(nsamp, 1) - mean**2
    std = np.sqrt(np.maximum(var, 0.0))
    mean = np.where(nsamp >= 2, mean, np.nan)
    std = np.where(nsamp >= 2, std, np.nan)
    return mean, std, nsamp


def _trailing_baseline_mad(S: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Median/MAD (scaled) of the lag matrix -> (median, mad) per cell."""
    n = S.shape[1]
    nan = np.full(n, np.nan)
    if S.shape[0] == 0:
        return nan.copy(), nan.copy()
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        med = np.nanmedian(S, axis=0)
        mad = 1.4826 * np.nanmedian(np.abs(S - med[None, :]), axis=0)
    nsamp = (~np.isnan(S)).sum(axis=0)
    med = np.where(nsamp >= 2, med, np.nan)
    mad = np.where(nsamp >= 2, mad, np.nan)
    return med, mad


def detect_outage_clusters(
    df: pd.DataFrame,
    cfg: Optional[OutageConfig] = None,
    nps_mask: Optional[pd.Series] = None,
) -> pd.DataFrame:
    """Flag (geo, bin) cells that look like outage clusters.

    Returns an alerts DataFrame; each row is a *candidate* outage cluster with
    method flags and a confidence score — never a confirmed outage.
    """
    cfg = cfg or OutageConfig()
    work = df.copy()
    work["_registered_at"] = combine_date_time(work["complaint_date"], work["complaint_time"])
    mask = is_no_power_supply(work) if nps_mask is None else nps_mask
    events = work[mask & work["_registered_at"].notna()]

    geo_col = cfg.geo_level
    if geo_col not in events.columns:
        raise ValueError(f"Geo column {geo_col!r} not in dataframe")

    counts_df, grid = _hourly_counts(events, geo_col, cfg.bin_hours)
    if counts_df.empty:
        return pd.DataFrame()

    alerts: list[dict[str, Any]] = []
    geo_values = counts_df.index.astype(str).tolist()
    mat = counts_df.to_numpy(dtype=np.float64)

    for gi, geo in enumerate(geo_values):
        row = mat[gi]
        S = _lag_matrix(row, cfg.bin_hours, cfg.baseline_weeks)
        mean, std, nsamp = _trailing_baseline_z(S)
        med, mad = _trailing_baseline_mad(S)
        eps = 0.5  # pseudo-count floor: integer counts + often-zero baselines
        z = (row - mean) / (std + eps)
        z = np.where(nsamp >= 3, z, np.nan)
        mad_z = (row - med) / (mad + eps)
        mad_z = np.where(nsamp >= 3, mad_z, np.nan)

        for ti, t in enumerate(grid):
            cnt = row[ti]
            if cnt < cfg.min_count:
                continue
            rule_hit = cnt >= (cfg.rule_count_threshold or cfg.min_count)
            z_hit = bool(np.isfinite(z[ti]) and z[ti] >= cfg.z_threshold)
            mad_hit = bool(np.isfinite(mad_z[ti]) and mad_z[ti] >= cfg.mad_threshold)
            if not (rule_hit or z_hit or mad_hit):
                continue
            n_methods = int(rule_hit) + int(z_hit) + int(mad_hit)
            # Confidence: agreement across methods + magnitude of excess
            excess = cnt - (mean[ti] if np.isfinite(mean[ti]) else 0.0)
            conf = min(
                0.95,
                0.35 * n_methods
                + 0.25 * min(1.0, max(0.0, excess) / max(cfg.min_count, 1))
                + 0.15 * min(1.0, (z[ti] if np.isfinite(z[ti]) else 0.0) / (cfg.z_threshold * 2)),
            )
            alerts.append(
                {
                    "geo_level": geo_col,
                    "geo_value": geo,
                    "bin_start": str(t),
                    "bin_end": str(t + pd.Timedelta(hours=cfg.bin_hours)),
                    "no_power_supply_count": int(cnt),
                    "baseline_mean": round(float(mean[ti]), 3) if np.isfinite(mean[ti]) else None,
                    "baseline_std": round(float(std[ti]), 3) if np.isfinite(std[ti]) else None,
                    "baseline_samples": int(nsamp[ti]),
                    "z_score": round(float(z[ti]), 3) if np.isfinite(z[ti]) else None,
                    "mad_z_score": round(float(mad_z[ti]), 3) if np.isfinite(mad_z[ti]) else None,
                    "rule_threshold_hit": bool(rule_hit),
                    "z_score_hit": z_hit,
                    "mad_hit": mad_hit,
                    "methods_agreeing": n_methods,
                    "confidence": round(float(conf), 4),
                    "evidence": "candidate_outage_cluster_not_confirmed",
                }
            )

    out = pd.DataFrame(alerts)
    if len(out):
        out = out.sort_values(["bin_start", "confidence"], ascending=[True, False]).reset_index(drop=True)
    return out


def calibrate_rule_threshold(counts_df: pd.DataFrame, quantile: float = 0.995) -> int:
    """Pick a rule threshold from the train count distribution (nonzero cells)."""
    vals = counts_df.to_numpy().ravel()
    vals = vals[vals > 0]
    if len(vals) == 0:
        return 3
    return int(max(3, np.ceil(np.quantile(vals, quantile))))


def evaluate_outage_detection(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    geo_levels: tuple[str, ...] = ("section_name", "sub_division_name", "division_name"),
) -> dict[str, Any]:
    """Compare methods on the chronological val window (baseline uses train+val history)."""
    combined = pd.concat([train_df, val_df], ignore_index=True)
    combined["_registered_at"] = combine_date_time(combined["complaint_date"], combined["complaint_time"])
    mask = is_no_power_supply(combined)
    events = combined[mask & combined["_registered_at"].notna()].copy()
    events = events.sort_values("_registered_at")

    val_start = pd.to_datetime(val_df["complaint_date"]).min()
    val_end = events["_registered_at"].max()

    summary: dict[str, Any] = {"geo_levels": {}, "method_notes": [
        "Unsupervised detection; no outage ground truth exists -> outputs are candidate clusters for dispatch review.",
        "Baselines use only strictly-earlier same-hour-of-week history (time-safe).",
        "sklearn.ensemble unavailable (Application Control); robust MAD z-score used as the unsupervised anomaly method.",
    ]}

    # Larger geo areas naturally accumulate more complaints -> scale min_count
    geo_min_count = {"section_name": 8, "sub_division_name": 15, "division_name": 30}
    for geo in geo_levels:
        cfg = OutageConfig(
            geo_level=geo, bin_hours=1.0, min_count=geo_min_count.get(geo, 8)
        )
        counts_df, _ = _hourly_counts(events, geo, cfg.bin_hours)
        if counts_df.empty:
            continue
        thr = calibrate_rule_threshold(counts_df, quantile=0.999)
        cfg.rule_count_threshold = thr

        alerts = detect_outage_clusters(combined, cfg, nps_mask=mask)
        if len(alerts) == 0:
            summary["geo_levels"][geo] = {"rule_threshold": thr, "alerts_total": 0}
            continue
        alerts["_bin_start"] = pd.to_datetime(alerts["bin_start"])
        val_alerts = alerts[(alerts["_bin_start"] >= val_start) & (alerts["_bin_start"] <= val_end)]
        summary["geo_levels"][geo] = {
            "rule_threshold_count_per_bin": thr,
            "alerts_total_all_history": int(len(alerts)),
            "alerts_in_val_window": int(len(val_alerts)),
            "method_breakdown": {
                "rule_only": int((val_alerts["methods_agreeing"] == 1).sum()),
                "multi_method": int((val_alerts["methods_agreeing"] >= 2).sum()),
            },
            "top_alerts_val": val_alerts.head(10)[
                ["geo_value", "bin_start", "no_power_supply_count", "baseline_mean",
                 "z_score", "mad_z_score", "methods_agreeing", "confidence"]
            ].to_dict(orient="records"),
        }

    # Merge into shared evaluation JSON (preserve duplicate-detection section)
    existing: dict[str, Any] = {}
    if EVAL_JSON.exists():
        with open(EVAL_JSON, "r", encoding="utf-8") as fh:
            existing = json.load(fh)
    existing["outage_detection"] = summary
    with open(EVAL_JSON, "w", encoding="utf-8") as fh:
        json.dump(existing, fh, indent=2, default=str)
    logger.info("Updated outage detection evaluation -> %s", EVAL_JSON)
    return summary


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    from src.data_loader import load_train, load_val

    evaluate_outage_detection(load_train(), load_val())
