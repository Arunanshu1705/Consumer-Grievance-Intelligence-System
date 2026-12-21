"""Evaluation utilities for classification, routing, and future regression tasks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from src.metrics_lite import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.config import EMERGENCY_CLASS


def evaluate_multiclass(
    y_true: pd.Series | np.ndarray,
    y_pred: pd.Series | np.ndarray,
    labels: Optional[list[str]] = None,
    emergency_label: Optional[str] = EMERGENCY_CLASS,
    model_name: str = "model",
    task_name: str = "classification",
) -> dict[str, Any]:
    """Compute comprehensive multi-class evaluation metrics."""
    if labels is None:
        labels = sorted(list(set(pd.Series(y_true).dropna().unique()) | set(pd.Series(y_pred).dropna().unique())))

    metrics: dict[str, Any] = {
        "task": task_name,
        "model": model_name,
        "n_samples": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)),
        "macro_precision": float(precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "weighted_precision": float(precision_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)),
        "weighted_recall": float(recall_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)),
    }

    report_dict = classification_report(
        y_true,
        y_pred,
        labels=labels,
        output_dict=True,
        zero_division=0,
    )
    metrics["per_class"] = {
        label: {
            "precision": float(report_dict[label]["precision"]),
            "recall": float(report_dict[label]["recall"]),
            "f1": float(report_dict[label]["f1-score"]),
            "support": int(report_dict[label]["support"]),
        }
        for label in labels
        if label in report_dict
    }

    if emergency_label and emergency_label in metrics["per_class"]:
        metrics["emergency_recall"] = metrics["per_class"][emergency_label]["recall"]
        metrics["emergency_precision"] = metrics["per_class"][emergency_label]["precision"]
        metrics["emergency_f1"] = metrics["per_class"][emergency_label]["f1"]

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    metrics["labels"] = labels
    metrics["confusion_matrix"] = cm.tolist()
    metrics["classification_report_text"] = classification_report(
        y_true,
        y_pred,
        labels=labels,
        zero_division=0,
        digits=4,
    )
    return metrics


def save_confusion_matrix_plot(
    cm: np.ndarray | list[list[int]],
    labels: list[str],
    output_path: Path,
    title: str,
    normalize: bool = True,
) -> Path:
    """Save a readable confusion matrix heatmap (row-normalized by default)."""
    cm_arr = np.asarray(cm, dtype=float)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if normalize:
        row_sums = cm_arr.sum(axis=1, keepdims=True)
        plot_arr = np.divide(cm_arr, row_sums, out=np.zeros_like(cm_arr), where=row_sums != 0)
        fmt = ".2f"
        subtitle = "Row-normalized (Recall per True Class)"
    else:
        plot_arr = cm_arr
        fmt = ".0f"
        subtitle = "Raw Counts"

    fig_size = max(7, len(labels) * 1.15)
    fig, ax = plt.subplots(figsize=(fig_size, fig_size * 0.85))
    sns.heatmap(
        plot_arr,
        annot=True,
        fmt=fmt,
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        cbar=True,
        ax=ax,
        vmin=0.0 if normalize else None,
        vmax=1.0 if normalize else None,
    )
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title(f"{title}\n({subtitle})", fontsize=12, fontweight="bold")
    plt.xticks(rotation=35, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def save_metrics_json(metrics: dict[str, Any], output_path: Path) -> Path:
    """Persist evaluation metrics dict to JSON (dropping bulky raw text if needed)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)
    return output_path


def format_comparison_table(results: list[dict[str, Any]]) -> pd.DataFrame:
    """Build a concise model comparison table DataFrame."""
    rows = []
    for res in results:
        row = {
            "task": res["task"],
            "model": res["model"],
            "accuracy": round(res["accuracy"], 4),
            "macro_f1": round(res["macro_f1"], 4),
            "weighted_f1": round(res["weighted_f1"], 4),
            "macro_precision": round(res["macro_precision"], 4),
            "macro_recall": round(res["macro_recall"], 4),
        }
        if "emergency_recall" in res:
            row["emergency_recall"] = round(res["emergency_recall"], 4)
        rows.append(row)
    return pd.DataFrame(rows)
