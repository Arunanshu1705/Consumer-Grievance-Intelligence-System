"""Exploratory Data Analysis (EDA) report and plot generator (train/val only)."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.config import PLOTS_DIR, REPORTS_DIR, TARGET_COMPLAINT_TYPE, TARGET_OFFICE
from src.feature_engineering import build_intake_features
from src.preprocessing import compute_resolution_hours

logger = logging.getLogger(__name__)
sns.set_theme(style="whitegrid")


def generate_eda_reports(
    train_df: pd.DataFrame,
    val_df: Optional[pd.DataFrame] = None,
    rules_df: Optional[pd.DataFrame] = None,
    output_dir: Path = REPORTS_DIR,
    plots_dir: Path = PLOTS_DIR,
) -> dict[str, Any]:
    """Compute EDA statistics and save plots for train (and optionally val)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    train_feat = build_intake_features(train_df)
    train_res_hrs = compute_resolution_hours(train_df)

    # 1. Target distributions
    complaint_counts = train_df[TARGET_COMPLAINT_TYPE].value_counts(dropna=False)
    office_counts = train_df[TARGET_OFFICE].value_counts(dropna=False)

    # 2. Temporal volumes
    train_ym = pd.to_datetime(train_df["complaint_date"]).dt.to_period("M").astype(str)
    monthly_counts = train_ym.value_counts().sort_index()
    val_monthly_counts = None
    val_complaint_counts = None
    val_office_counts = None
    if val_df is not None:
        val_ym = pd.to_datetime(val_df["complaint_date"]).dt.to_period("M").astype(str)
        val_monthly_counts = val_ym.value_counts().sort_index()
        val_complaint_counts = val_df[TARGET_COMPLAINT_TYPE].value_counts(dropna=False)
        val_office_counts = val_df[TARGET_OFFICE].value_counts(dropna=False)

    # 3. Cross-tabs (strictly exploratory)
    source_dist = train_df["source"].value_counts(dropna=False)
    segment_dist = train_df["segment_rural_urban"].value_counts(dropna=False)
    category_dist = train_df["category"].value_counts(dropna=False)
    status_dist = train_df["complaint_status"].value_counts(dropna=False)
    sub_type_dist = train_df["complaint_sub_type"].value_counts(dropna=False)
    type_vs_office = pd.crosstab(
        train_df[TARGET_COMPLAINT_TYPE], train_df[TARGET_OFFICE]
    )

    # 4. Cardinality of geographical hierarchy
    geo_cardinality = {
        col: int(train_df[col].nunique(dropna=True))
        for col in ["circle_name", "division_name", "sub_division_name", "section_name"]
    }

    # 5. Resolution hours by complaint type (excluding negative/missing)
    valid_res_df = pd.DataFrame(
        {
            TARGET_COMPLAINT_TYPE: train_df[TARGET_COMPLAINT_TYPE],
            "resolution_hours": train_res_hrs,
        }
    )
    valid_res_df = valid_res_df[valid_res_df["resolution_hours"].notna() & (valid_res_df["resolution_hours"] >= 0)]
    res_by_type = (
        valid_res_df.groupby(TARGET_COMPLAINT_TYPE)["resolution_hours"]
        .agg(
            count="count",
            median="median",
            mean="mean",
            p90=lambda s: float(s.quantile(0.90)),
            p95=lambda s: float(s.quantile(0.95)),
            max="max",
        )
        .round(2)
    )

    summary: dict[str, Any] = {
        "train_shape": [int(train_df.shape[0]), int(train_df.shape[1])],
        "val_shape": [int(val_df.shape[0]), int(val_df.shape[1])] if val_df is not None else None,
        "train_complaint_type_counts": {str(k): int(v) for k, v in complaint_counts.items()},
        "train_complaint_type_pct": {
            str(k): round(float(v) / len(train_df) * 100, 3) for k, v in complaint_counts.items()
        },
        "val_complaint_type_counts": (
            {str(k): int(v) for k, v in val_complaint_counts.items()}
            if val_complaint_counts is not None
            else None
        ),
        "train_office_counts": {str(k): int(v) for k, v in office_counts.items()},
        "train_office_pct": {
            str(k): round(float(v) / len(train_df) * 100, 3) for k, v in office_counts.items()
        },
        "val_office_counts": (
            {str(k): int(v) for k, v in val_office_counts.items()}
            if val_office_counts is not None
            else None
        ),
        "monthly_volume_train": {str(k): int(v) for k, v in monthly_counts.items()},
        "monthly_volume_val": (
            {str(k): int(v) for k, v in val_monthly_counts.items()}
            if val_monthly_counts is not None
            else None
        ),
        "source_counts_train": {str(k): int(v) for k, v in source_dist.items()},
        "segment_counts_train": {str(k): int(v) for k, v in segment_dist.items()},
        "category_counts_train": {str(k): int(v) for k, v in category_dist.head(20).items()},
        "category_unique_count": int(train_df["category"].nunique(dropna=True)),
        "complaint_status_counts_train": {str(k): int(v) for k, v in status_dist.items()},
        "complaint_sub_type_unique_count": int(train_df["complaint_sub_type"].nunique(dropna=True)),
        "geo_cardinality_train": geo_cardinality,
        "type_vs_office_train": type_vs_office.to_dict(),
        "resolution_hours_by_type_train": res_by_type.to_dict(orient="index"),
        "response_time_rules_preview": (
            rules_df.to_dict(orient="records") if rules_df is not None else None
        ),
    }

    with open(output_dir / "eda_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    # Save CSV tables for quick inspection
    type_vs_office.to_csv(output_dir / "type_vs_office_crosstab.csv")
    res_by_type.to_csv(output_dir / "resolution_hours_by_type.csv")
    sub_type_dist.rename("count").to_csv(output_dir / "complaint_sub_type_counts.csv")

    # ---- Plot 1: Complaint Type Distribution (log scale to show rare classes) ----
    fig, ax = plt.subplots(figsize=(10, 5.5))
    order = complaint_counts.index.tolist()
    sns.barplot(x=complaint_counts.values, y=order, palette="viridis", hue=order, legend=False, ax=ax)
    ax.set_xscale("log")
    ax.set_xlabel("Number of Complaints (log scale)")
    ax.set_ylabel("Complaint Type")
    ax.set_title("Training Complaint Type Distribution (Apr–Nov 2025)", fontweight="bold")
    for i, v in enumerate(complaint_counts.values):
        pct = v / len(train_df) * 100
        ax.text(v * 1.08, i, f"{v:,} ({pct:.2f}%)", va="center", fontsize=9)
    ax.set_xlim(right=complaint_counts.max() * 4)
    plt.tight_layout()
    fig.savefig(plots_dir / "complaint_type_distribution.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---- Plot 2: Office Distribution ----
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    o_order = office_counts.index.tolist()
    sns.barplot(x=office_counts.values, y=o_order, palette="mako", hue=o_order, legend=False, ax=ax)
    ax.set_xscale("log")
    ax.set_xlabel("Number of Complaints (log scale)")
    ax.set_ylabel("Resolving Office")
    ax.set_title("Training Office Distribution (Apr–Nov 2025)", fontweight="bold")
    for i, v in enumerate(office_counts.values):
        pct = v / len(train_df) * 100
        ax.text(v * 1.08, i, f"{v:,} ({pct:.2f}%)", va="center", fontsize=9)
    ax.set_xlim(right=office_counts.max() * 4)
    plt.tight_layout()
    fig.savefig(plots_dir / "office_distribution.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---- Plot 3: Monthly Complaint Volume (Train vs Val) ----
    vol_frames = [pd.DataFrame({"month": monthly_counts.index, "count": monthly_counts.values, "split": "train"})]
    if val_monthly_counts is not None:
        vol_frames.append(pd.DataFrame({"month": val_monthly_counts.index, "count": val_monthly_counts.values, "split": "val"}))
    vol_df = pd.concat(vol_frames, ignore_index=True)

    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    sns.barplot(data=vol_df, x="month", y="count", hue="split", ax=ax, palette={"train": "#2b6cb0", "val": "#dd6b20"})
    ax.set_xlabel("Year-Month")
    ax.set_ylabel("Complaint Count")
    ax.set_title("Monthly Complaint Volume (Train vs Chronological Validation)", fontweight="bold")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    fig.savefig(plots_dir / "monthly_complaint_volume.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---- Plot 4: Hourly Registration Pattern by Complaint Type (Normalized %) ----
    hour_type = pd.crosstab(train_feat["hour"], train_df[TARGET_COMPLAINT_TYPE], normalize="columns") * 100
    fig, ax = plt.subplots(figsize=(11, 5.5))
    for col in hour_type.columns:
        ax.plot(hour_type.index, hour_type[col], marker="o", markersize=3, linewidth=1.8, label=col)
    ax.set_xlabel("Hour of Day (IST)")
    ax.set_ylabel("Share of Class Complaints (%)")
    ax.set_title("Hourly Complaint Registration Profile by Type (Training)", fontweight="bold")
    ax.set_xticks(range(0, 24))
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8.5)
    plt.tight_layout()
    fig.savefig(plots_dir / "hourly_pattern_by_type.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---- Plot 5: Source Channel vs Complaint Type (Row-Normalized %) ----
    top_sources = source_dist.head(10).index
    src_sub = train_df[train_df["source"].isin(top_sources)]
    src_ct = pd.crosstab(src_sub["source"], src_sub[TARGET_COMPLAINT_TYPE], normalize="index") * 100
    fig, ax = plt.subplots(figsize=(11.5, 5.5))
    sns.heatmap(src_ct, annot=True, fmt=".1f", cmap="YlGnBu", ax=ax, cbar_kws={"label": "% of source"})
    ax.set_title("Complaint Type Mix (%) by Source Channel (Top 10 Sources, Training)", fontweight="bold")
    ax.set_xlabel("Complaint Type")
    ax.set_ylabel("Source Channel")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    fig.savefig(plots_dir / "source_vs_complaint_type.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    logger.info("EDA summary and plots written to %s and %s", output_dir, plots_dir)
    return summary
