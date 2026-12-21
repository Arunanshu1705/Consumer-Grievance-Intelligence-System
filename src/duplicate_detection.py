"""Phase 3 Module C (part 1) — Probable duplicate complaint detection.

There is NO free-text complaint description in this dataset, so similarity is
computed ONLY from structured intake fields:

* complaint category / sub-category (sub-category used when available, i.e.
  train/val; for intake-only splits it is simply absent from the key)
* registration date+time
* circle / division / sub-division / section hierarchy
* tariff category (``category``)
* source channel

Complaints sharing a blocking key and falling inside a configurable time window
are clustered (single-linkage over consecutive in-window neighbours). Each
cluster receives a *confidence/evidence* score — nothing is labelled a confirmed
duplicate; outputs are "probable duplicate clusters" for analyst review.

All computations are point-in-time safe: clustering uses only registration
timestamps, never completion or status fields.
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

GEO_LEVELS = ["section_name", "sub_division_name", "division_name"]


@dataclass
class DuplicateConfig:
    """Configurable duplicate-detection parameters."""

    window_minutes: float = 60.0
    geo_level: str = "section_name"
    use_sub_type: bool = True
    min_cluster_size: int = 2
    # Attributes that must match for a pair to be cluster-eligible
    match_fields: tuple[str, ...] = (
        "category",
        "source",
        "segment_rural_urban",
    )
    # Fields contributing partial evidence when they differ
    evidence_fields: tuple[str, ...] = (
        "category",
        "source",
        "segment_rural_urban",
        "sub_type",
    )


def _normalise_key_col(df: pd.DataFrame, col: str) -> pd.Series:
    if col in df.columns:
        return df[col].astype("string").str.strip().fillna("<NA>")
    return pd.Series("<NA>", index=df.index, dtype="string")


def build_block_keys(df: pd.DataFrame, cfg: DuplicateConfig) -> pd.Series:
    """Blocking key: geo + category + source + (optional) sub-type + segment."""
    parts = [
        _normalise_key_col(df, cfg.geo_level),
        _normalise_key_col(df, "category"),
        _normalise_key_col(df, "source"),
        _normalise_key_col(df, "segment_rural_urban"),
    ]
    if cfg.use_sub_type and "complaint_sub_type" in df.columns:
        parts.append(_normalise_key_col(df, "complaint_sub_type"))
    return parts[0].str.cat(parts[1:], sep="||")


def _pair_confidence(gap_minutes: float, window_minutes: float) -> float:
    """Time-decay confidence in [0,1]: 1.0 at gap=0, ->0 at gap=window."""
    if gap_minutes < 0:
        return 0.0
    return float(max(0.0, 1.0 - gap_minutes / max(window_minutes, 1e-9)))


def detect_probable_duplicates(
    df: pd.DataFrame,
    cfg: Optional[DuplicateConfig] = None,
    id_col: str = "complaint_id",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cluster probable duplicates.

    Returns
    -------
    clusters : DataFrame
        One row per cluster: cluster_id, size, first/last registration,
        timespan_minutes, mean_pairwise_gap, confidence, member_count,
        geo/category/source summary, member_ids (list).
    members : DataFrame
        One row per complaint belonging to a cluster, with cluster_id and
        per-row confidence (max linkage confidence within its cluster).
    """
    cfg = cfg or DuplicateConfig()
    work = df.copy()
    work["_registered_at"] = combine_date_time(work["complaint_date"], work["complaint_time"])
    work = work[work["_registered_at"].notna()].sort_values("_registered_at").reset_index(drop=True)
    # True epoch seconds (datetime64[us] -> //1e9 would yield milliseconds!)
    work["_ts_seconds"] = (
        work["_registered_at"] - pd.Timestamp("1970-01-01")
    ).dt.total_seconds()
    work["_block_key"] = build_block_keys(work, cfg)
    if id_col not in work.columns:
        work[id_col] = [f"row_{i}" for i in range(len(work))]

    window_sec = cfg.window_minutes * 60.0
    clusters: list[dict[str, Any]] = []
    member_rows: list[dict[str, Any]] = []

    # Per-key base rates -> "surprise" evidence (common signatures are expected
    # to collide by chance; rare signatures colliding is more suspicious).
    t_min = work["_registered_at"].min()
    t_max = work["_registered_at"].max()
    span_hours = max((t_max - t_min).total_seconds() / 3600.0, 1.0)
    key_counts = work["_block_key"].value_counts()
    key_rate = (key_counts / span_hours).to_dict()  # expected events per hour

    for key, grp in work.groupby("_block_key", sort=False):
        n = len(grp)
        if n < cfg.min_cluster_size:
            continue
        times = grp["_ts_seconds"].to_numpy(dtype=np.float64)
        idx = grp.index.to_numpy()

        # Single-linkage clustering bounded by BOTH max gap AND max span:
        # consecutive events join only while the cluster still fits inside one
        # window — prevents busy periods chaining into day-long mega clusters.
        cluster_id_local = np.zeros(n, dtype=np.int32)
        cid = -1
        cluster_start = None
        prev_t = None
        for i, t in enumerate(times):
            if (
                prev_t is None
                or (t - prev_t) > window_sec
                or (t - cluster_start) > window_sec
            ):
                cid += 1
                cluster_start = t
            cluster_id_local[i] = cid
            prev_t = t

        for c in np.unique(cluster_id_local):
            members_pos = np.flatnonzero(cluster_id_local == c)
            if len(members_pos) < cfg.min_cluster_size:
                continue
            sub_idx = idx[members_pos]
            sub_times = times[members_pos]
            ids = work.loc[sub_idx, id_col].astype(str).tolist()
            timespan_min = float((sub_times.max() - sub_times.min()) / 60.0)
            # Evidence: time-tightness, size, and rarity-surprise of the signature
            rate = float(key_rate.get(key, 0.0))
            expected_in_window = rate * (cfg.window_minutes / 60.0)
            surprise = len(members_pos) / max(expected_in_window, 0.25)
            time_conf = _pair_confidence(timespan_min, cfg.window_minutes * max(len(members_pos) - 1, 1))
            size_factor = min(1.0, len(members_pos) / 5.0)
            surprise_factor = min(1.0, float(np.log1p(max(surprise - 1.0, 0.0)) / np.log1p(4.0)))
            confidence = round(
                float(0.45 * time_conf + 0.25 * size_factor + 0.30 * surprise_factor), 4
            )
            rep = work.loc[sub_idx[0]]
            # Distinguish outage-driven bursts from duplicate candidates:
            # clusters dominated by No-Power-Supply sub-types are area outage
            # signals (handled by outage_detection), not consumer duplicates.
            sub_types = work.loc[sub_idx, "complaint_sub_type"].astype(str) \
                if "complaint_sub_type" in work.columns else pd.Series([""] * len(sub_idx))
            dominant_sub = sub_types.mode().iloc[0] if len(sub_types) else ""
            nps_share = float(sub_types.str.contains("No Power Supply", case=False).mean()) \
                if len(sub_types) else 0.0
            if nps_share >= 0.6:
                cluster_type = "outage_cluster_candidate"
            else:
                cluster_type = "probable_duplicate"
            clusters.append(
                {
                    "cluster_id": f"dup_{len(clusters) + 1:06d}",
                    "cluster_type": cluster_type,
                    "nps_share": round(nps_share, 3),
                    "dominant_sub_type": str(dominant_sub),
                    "size": int(len(members_pos)),
                    "geo_level": cfg.geo_level,
                    "geo_value": str(rep.get(cfg.geo_level, "")),
                    "category": str(rep.get("category", "")),
                    "source": str(rep.get("source", "")),
                    "segment": str(rep.get("segment_rural_urban", "")),
                    "sub_type": str(rep.get("complaint_sub_type", "")) if "complaint_sub_type" in work.columns else "",
                    "first_registered": str(pd.Timestamp(sub_times.min(), unit="s")),
                    "last_registered": str(pd.Timestamp(sub_times.max(), unit="s")),
                    "timespan_minutes": round(timespan_min, 2),
                    "confidence": confidence,
                    "evidence": {
                        "window_minutes": cfg.window_minutes,
                        "matching_key": str(key)[:200],
                        "key_events_per_hour": round(rate, 4),
                        "expected_in_window": round(expected_in_window, 3),
                        "surprise_ratio": round(surprise, 3),
                        "note": "heuristic_cluster_not_confirmed; NPS-dominated clusters are outage signals, not duplicates",
                    },
                    "member_ids": ids,
                }
            )
            for pos, midx in zip(members_pos, sub_idx):
                member_rows.append(
                    {
                        "cluster_id": clusters[-1]["cluster_id"],
                        "complaint_ref": str(work.loc[midx, id_col]),
                        "registered_at": str(work.loc[midx, "_registered_at"]),
                        "cluster_confidence": confidence,
                    }
                )

    clusters_df = pd.DataFrame(clusters)
    members_df = pd.DataFrame(member_rows)
    return clusters_df, members_df


def evaluate_duplicate_detection(
    train_df: pd.DataFrame,
    val_df: Optional[pd.DataFrame] = None,
) -> dict[str, Any]:
    """Run window-sensitivity diagnostics on train (+ optional val) and save JSON."""
    results: dict[str, Any] = {"windows_minutes": {}, "notes": []}
    total = len(train_df)

    for w in [15, 30, 60, 120, 240]:
        cfg = DuplicateConfig(window_minutes=float(w), use_sub_type=True)
        clusters, members = detect_probable_duplicates(train_df, cfg)
        flagged = int(members["complaint_ref"].nunique()) if len(members) else 0
        type_counts = clusters["cluster_type"].value_counts().to_dict() if len(clusters) else {}
        results["windows_minutes"][str(w)] = {
            "clusters": int(len(clusters)),
            "complaints_in_clusters": flagged,
            "pct_of_train": round(100.0 * flagged / max(total, 1), 4),
            "max_cluster_size": int(clusters["size"].max()) if len(clusters) else 0,
            "mean_cluster_size": round(float(clusters["size"].mean()), 3) if len(clusters) else 0.0,
            "mean_confidence": round(float(clusters["confidence"].mean()), 4) if len(clusters) else 0.0,
            "cluster_type_counts": {k: int(v) for k, v in type_counts.items()},
        }

    # Representative examples at default 60-min window
    cfg = DuplicateConfig(window_minutes=60.0)
    clusters, _ = detect_probable_duplicates(train_df, cfg)
    if len(clusters):
        top = clusters.sort_values(["size", "confidence"], ascending=False).head(10)
        keep = [
            "cluster_id", "cluster_type", "nps_share", "dominant_sub_type", "size",
            "geo_value", "category", "source", "sub_type",
            "first_registered", "last_registered", "timespan_minutes", "confidence",
        ]
        results["top_clusters_60min"] = top[[c for c in keep if c in top.columns]].to_dict(orient="records")

    results["notes"] = [
        "No ground-truth duplicate labels exist; outputs are probable clusters for review, not confirmed duplicates.",
        "Blocking key uses geo+category+source+segment+(sub_type when available); identical intake signature inside the window is required.",
        "Clusters are bounded by BOTH max inter-event gap and max total span (<= window), preventing busy periods from chaining into mega-clusters.",
        "Confidence combines time-tightness, cluster size, and a rarity 'surprise' ratio (observed vs expected collisions for that signature) — heuristic, not calibrated.",
        "Test split has no sub_type, so use_sub_type must be disabled for intake-only inference.",
    ]

    # Preserve sections written by other detectors (e.g., outage_detection)
    if EVAL_JSON.exists():
        try:
            with open(EVAL_JSON, "r", encoding="utf-8") as fh:
                existing = json.load(fh)
            for k, v in existing.items():
                if k not in results:
                    results[k] = v
        except Exception:  # noqa: BLE001
            pass

    with open(EVAL_JSON, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, default=str)
    logger.info("Saved cluster detection evaluation -> %s", EVAL_JSON)
    return results


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    from src.data_loader import load_train, load_val

    tr = load_train()
    va = load_val()
    evaluate_duplicate_detection(tr, va)
