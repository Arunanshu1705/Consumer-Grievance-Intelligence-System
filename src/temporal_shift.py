"""Temporal distribution shift diagnostics between train and validation splits."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.spatial.distance import jensenshannon

from src.config import PLOTS_DIR, REPORTS_DIR, TARGET_COMPLAINT_TYPE, TARGET_OFFICE

logger = logging.getLogger(__name__)
sns.set_theme(style="whitegrid")


def _distribution_metrics(train_s: pd.Series, val_s: pd.Series) -> dict[str, Any]:
    """Compare categorical proportions via TVD, Jensen-Shannon distance, and PSI."""
    tr_pct = train_s.value_counts(normalize=True)
    va_pct = val_s.value_counts(normalize=True)
    cats = sorted(set(tr_pct.index.astype(str)) | set(va_pct.index.astype(str)))

    p = np.array([float(tr_pct.get(c, 0.0)) for c in cats], dtype=float)
    q = np.array([float(va_pct.get(c, 0.0)) for c in cats], dtype=float)

    eps = 1e-9
    p_safe = np.clip(p, eps, 1.0)
    q_safe = np.clip(q, eps, 1.0)
    p_safe /= p_safe.sum()
    q_safe /= q_safe.sum()

    tvd = float(0.5 * np.abs(p - q).sum())
    js_dist = float(jensenshannon(p_safe, q_safe, base=2))
    psi = float(np.sum((q_safe - p_safe) * np.log(q_safe / p_safe)))

    table = {
        str(c): {
            "train_pct": round(float(p[i] * 100), 3),
            "val_pct": round(float(q[i] * 100), 3),
            "diff_pp": round(float((q[i] - p[i]) * 100), 3),
            "ratio_val_to_train": round(float(q[i] / p_safe[i]), 3) if p[i] > 0 else None,
        }
        for i, c in enumerate(cats)
    }

    return {
        "tvd": round(tvd, 4),
        "js_distance": round(js_dist, 4),
        "psi": round(psi, 4),
        "categories": table,
    }


def _check_type_office_mapping(df: pd.DataFrame) -> dict[str, Any]:
    """Check whether complaint_type -> office_that_resolved_it is deterministic."""
    ct = pd.crosstab(df[TARGET_COMPLAINT_TYPE], df[TARGET_OFFICE])
    non_det = []
    mapping = {}
    for ctype, row in ct.iterrows():
        nonzero = row[row > 0]
        if len(nonzero) > 1:
            non_det.append({"complaint_type": str(ctype), "offices": nonzero.to_dict()})
        mapping[str(ctype)] = str(nonzero.idxmax())
    return {
        "is_deterministic": len(non_det) == 0,
        "mapping": mapping,
        "non_deterministic_cases": non_det,
        "crosstab": ct.to_dict(),
    }


def run_temporal_shift_analysis(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    output_dir: Path = REPORTS_DIR,
    plots_dir: Path = PLOTS_DIR,
) -> dict[str, Any]:
    """Analyze label, covariate, temporal, and conditional shifts between train and val."""
    output_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    cols_to_compare = [
        TARGET_COMPLAINT_TYPE,
        TARGET_OFFICE,
        "source",
        "segment_rural_urban",
        "circle_name",
        "division_name",
        "category",
    ]
    shift_metrics = {
        col: _distribution_metrics(train_df[col], val_df[col]) for col in cols_to_compare
    }

    # Monthly complaint type share across Apr 2025 -> Jan 2026
    comb = pd.concat(
        [
            train_df[["complaint_date", TARGET_COMPLAINT_TYPE]].assign(split="train"),
            val_df[["complaint_date", TARGET_COMPLAINT_TYPE]].assign(split="val"),
        ],
        ignore_index=True,
    )
    comb["year_month"] = pd.to_datetime(comb["complaint_date"]).dt.to_period("M").astype(str)
    monthly_total = comb.groupby("year_month").size()
    monthly_share = pd.crosstab(comb["year_month"], comb[TARGET_COMPLAINT_TYPE], normalize="index") * 100

    # Conditional shift P(complaint_type | top source)
    top_sources = train_df["source"].value_counts().head(5).index.tolist()
    conditional_shift: dict[str, dict[str, float]] = {}
    for src in top_sources:
        tr_sub = train_df[train_df["source"] == src][TARGET_COMPLAINT_TYPE]
        va_sub = val_df[val_df["source"] == src][TARGET_COMPLAINT_TYPE]
        if len(va_sub) > 0:
            dm = _distribution_metrics(tr_sub, va_sub)
            conditional_shift[src] = {
                "tvd": dm["tvd"],
                "js_distance": dm["js_distance"],
                "psi": dm["psi"],
                "train_n": int(len(tr_sub)),
                "val_n": int(len(va_sub)),
            }

    # Also compare late train (Oct-Nov 2025) vs val (Dec 2025-Jan 2026)
    tr_dt = pd.to_datetime(train_df["complaint_date"])
    late_tr = train_df[tr_dt >= "2025-10-01"]
    early_tr = train_df[tr_dt < "2025-10-01"]
    intra_shift = {
        "early_vs_val_type_tvd": _distribution_metrics(
            early_tr[TARGET_COMPLAINT_TYPE], val_df[TARGET_COMPLAINT_TYPE]
        )["tvd"],
        "late_vs_val_type_tvd": _distribution_metrics(
            late_tr[TARGET_COMPLAINT_TYPE], val_df[TARGET_COMPLAINT_TYPE]
        )["tvd"],
        "nov_vs_val_type_tvd": _distribution_metrics(
            train_df[tr_dt >= "2025-11-01"][TARGET_COMPLAINT_TYPE], val_df[TARGET_COMPLAINT_TYPE]
        )["tvd"],
    }

    report: dict[str, Any] = {
        "distribution_shifts": shift_metrics,
        "conditional_shift_by_top_source": conditional_shift,
        "recency_comparison": intra_shift,
        "monthly_total_volume": {str(k): int(v) for k, v in monthly_total.items()},
        "monthly_type_share_pct": monthly_share.round(3).to_dict(orient="index"),
        "type_to_office_train": _check_type_office_mapping(train_df),
        "type_to_office_val": _check_type_office_mapping(val_df),
    }

    with open(output_dir / "temporal_shift_report.json", "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)

    # --- Plot 1: Monthly Complaint Type Share (%) ---
    fig, ax = plt.subplots(figsize=(11.5, 5.5))
    monthly_share.plot(kind="bar", stacked=True, colormap="tab20", ax=ax, width=0.78)
    ax.axvline(x=7.5, color="black", linestyle="--", linewidth=1.6, label="Train | Val split")
    ax.set_ylabel("Share of Monthly Complaints (%)")
    ax.set_xlabel("Year-Month")
    ax.set_title("Monthly Complaint Type Composition (Apr 2025 – Jan 2026)", fontweight="bold")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8.5)
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    fig.savefig(plots_dir / "shift_monthly_type_share.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # --- Plot 2: Train vs Val Shift Summary (TVD & PSI) ---
    summary_rows = [
        {"feature": col, "TVD": vals["tvd"], "JS_distance": vals["js_distance"], "PSI": vals["psi"]}
        for col, vals in shift_metrics.items()
    ]
    sdf = pd.DataFrame(summary_rows).sort_values("PSI", ascending=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].barh(sdf["feature"], sdf["TVD"], color="#2b6cb0")
    axes[0].set_title("Total Variation Distance (Train vs Val)", fontweight="bold")
    axes[0].set_xlabel("TVD (0 = identical, 1 = disjoint)")
    axes[1].barh(sdf["feature"], sdf["PSI"], color="#c05621")
    axes[1].axvline(0.1, color="gray", linestyle="--", linewidth=1, label="Moderate (0.1)")
    axes[1].axvline(0.25, color="red", linestyle="--", linewidth=1, label="Major (0.25)")
    axes[1].set_title("Population Stability Index (Train vs Val)", fontweight="bold")
    axes[1].set_xlabel("PSI")
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    fig.savefig(plots_dir / "shift_tvd_psi_summary.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # --- Plot 3: Side-by-side label & source percentage shift (pp) ---
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for ax, col, title in [
        (axes[0], TARGET_COMPLAINT_TYPE, "Complaint Type Shift (Val − Train, pp)"),
        (axes[1], "source", "Source Channel Shift (Val − Train, pp)"),
    ]:
        items = shift_metrics[col]["categories"]
        labels = list(items.keys())
        diffs = [items[k]["diff_pp"] for k in labels]
        order = np.argsort(diffs)
        labels = [labels[i] for i in order]
        diffs = [diffs[i] for i in order]
        colors = ["#c53030" if d < 0 else "#2f855a" for d in diffs]
        ax.barh(labels, diffs, color=colors)
        ax.axvline(0, color="black", linewidth=0.9)
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Percentage-Point Change (Val % − Train %)")
    plt.tight_layout()
    fig.savefig(plots_dir / "shift_label_and_source_pp.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    logger.info("Saved temporal shift report & plots to %s", output_dir / "temporal_shift_report.json")
    return report


if __name__ == "__main__":
    from src.data_loader import load_train, load_val

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    tr = load_train()
    va = load_val()
    rep = run_temporal_shift_analysis(tr, va)
    print("\n=== Distribution Shift Summary (Train vs Val) ===")
    for k, v in rep["distribution_shifts"].items():
        print(f"  {k:<25} TVD={v['tvd']:.4f}  JS={v['js_distance']:.4f}  PSI={v['psi']:.4f}")
    print("\n=== Recency Check (Type TVD vs Val) ===")
    print(" ", rep["recency_comparison"])
    print("\n=== Type -> Office Deterministic? ===")
    print("  Train:", rep["type_to_office_train"]["is_deterministic"])
    print("  Val:  ", rep["type_to_office_val"]["is_deterministic"])
