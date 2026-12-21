"""Shared utilities for Phase 2 experiments, imbalance handling, and tracking."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from src.metrics_lite import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.utils.class_weight import compute_class_weight

from src.config import EMERGENCY_CLASS, PLOTS_DIR, REPORTS_DIR

logger = logging.getLogger(__name__)

COMPARISON_CSV = REPORTS_DIR / "phase2_model_comparison.csv"

COMPARISON_COLUMNS = [
    "task",
    "model",
    "feature_config",
    "imbalance_strategy",
    "accuracy",
    "macro_f1",
    "weighted_f1",
    "macro_precision",
    "macro_recall",
    "emergency_precision",
    "emergency_recall",
    "emergency_f1",
    "pr_auc",
    "fit_seconds",
    "predict_seconds",
    "notes",
]


def compute_sample_weights(
    y: np.ndarray | pd.Series,
    strategy: str = "none",
    power: float = 0.5,
) -> Optional[np.ndarray]:
    """Compute per-sample training weights for imbalance handling.

    Strategies:
      - "none": uniform weights (returns None)
      - "balanced": standard inverse frequency (sklearn 'balanced')
      - "tempered": inverse frequency raised to `power` (e.g., 0.5 = 1/sqrt(n_c))
    """
    if strategy == "none":
        return None
    y_arr = np.asarray(y)
    classes, counts = np.unique(y_arr, return_counts=True)
    if strategy == "balanced":
        cw = compute_class_weight(class_weight="balanced", classes=classes, y=y_arr)
        weight_map = dict(zip(classes, cw))
    elif strategy == "tempered":
        total = float(len(y_arr))
        raw = {c: (total / (len(classes) * float(cnt))) ** power for c, cnt in zip(classes, counts)}
        # Normalize mean weight to 1.0
        mean_w = float(np.mean([raw[c] for c in y_arr]))
        weight_map = {c: w / mean_w for c, w in raw.items()}
    else:
        raise ValueError(f"Unknown sample weight strategy: {strategy}")

    return np.array([weight_map[c] for c in y_arr], dtype=np.float32)


def get_class_weight_dict(
    y: np.ndarray | pd.Series,
    strategy: str = "balanced",
    power: float = 0.5,
) -> Optional[dict[Any, float]]:
    """Return a class-index/label -> weight mapping."""
    if strategy == "none":
        return None
    y_arr = np.asarray(y)
    classes, counts = np.unique(y_arr, return_counts=True)
    if strategy == "balanced":
        cw = compute_class_weight(class_weight="balanced", classes=classes, y=y_arr)
        return {c: float(w) for c, w in zip(classes, cw)}
    if strategy == "tempered":
        total = float(len(y_arr))
        raw = {c: (total / (len(classes) * float(cnt))) ** power for c, cnt in zip(classes, counts)}
        mean_w = float(np.mean([raw[c] for c in y_arr]))
        return {c: float(w / mean_w) for c, w in raw.items()}
    raise ValueError(f"Unknown class weight strategy: {strategy}")


def optimize_class_multipliers(
    probs: np.ndarray,
    y_true_idx: np.ndarray,
    n_classes: int,
    n_rounds: int = 2,
) -> np.ndarray:
    """Coordinate-ascent optimizer for per-class probability multipliers maximizing Macro-F1.

    IMPORTANT: Fit ONLY on training or an internal train-tail holdout—never on the
    official validation or test sets.
    """
    multipliers = np.ones(n_classes, dtype=np.float64)
    grid = np.geomspace(0.15, 6.0, 25)

    for _ in range(n_rounds):
        for c in range(n_classes):
            best_m = multipliers[c]
            best_score = -1.0
            scaled = probs * multipliers[None, :]
            # Compute baseline max across all OTHER classes once
            other_scaled = scaled.copy()
            other_scaled[:, c] = -1.0
            other_max = other_scaled.max(axis=1)
            other_arg = other_scaled.argmax(axis=1)
            p_c = probs[:, c]

            for m in grid:
                pred = np.where(p_c * m >= other_max, c, other_arg)
                score = f1_score(y_true_idx, pred, average="macro", zero_division=0)
                if score > best_score:
                    best_score = score
                    best_m = m
            multipliers[c] = best_m

    # Normalize geometric mean to 1 for stability
    multipliers /= np.exp(np.mean(np.log(multipliers)))
    return multipliers


def evaluate_binary_detector(
    y_true: np.ndarray | pd.Series,
    probs: np.ndarray,
    threshold: float = 0.5,
    model_name: str = "model",
    feature_config: str = "v1",
    imbalance_strategy: str = "none",
) -> dict[str, Any]:
    """Evaluate a binary Emergency detector with PR-AUC, ROC-AUC, and threshold metrics."""
    y_bin = np.asarray(y_true, dtype=int)
    y_pred = (probs >= threshold).astype(int)

    pr_auc = float(average_precision_score(y_bin, probs))
    roc_auc = float(roc_auc_score(y_bin, probs))
    cm = confusion_matrix(y_bin, y_pred, labels=[0, 1])

    prec = float(precision_score(y_bin, y_pred, zero_division=0))
    rec = float(recall_score(y_bin, y_pred, zero_division=0))
    f1 = float(f1_score(y_bin, y_pred, zero_division=0))

    # Threshold sweep for operating-point table
    sweep_thresholds = [0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90]
    sweep = []
    for th in sweep_thresholds:
        yp = (probs >= th).astype(int)
        sweep.append(
            {
                "threshold": th,
                "precision": round(float(precision_score(y_bin, yp, zero_division=0)), 4),
                "recall": round(float(recall_score(y_bin, yp, zero_division=0)), 4),
                "f1": round(float(f1_score(y_bin, yp, zero_division=0)), 4),
                "predicted_positive": int(yp.sum()),
                "true_positive": int(((yp == 1) & (y_bin == 1)).sum()),
                "false_positive": int(((yp == 1) & (y_bin == 0)).sum()),
            }
        )

    return {
        "task": "emergency_binary",
        "model": model_name,
        "feature_config": feature_config,
        "imbalance_strategy": imbalance_strategy,
        "n_samples": int(len(y_bin)),
        "positives": int(y_bin.sum()),
        "threshold": float(threshold),
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "emergency_precision": prec,
        "emergency_recall": rec,
        "emergency_f1": f1,
        "predicted_positive": int(y_pred.sum()),
        "confusion_matrix": cm.tolist(),
        "threshold_sweep": sweep,
    }


def save_pr_curve_plot(
    curves: dict[str, tuple[np.ndarray, np.ndarray, float]],
    output_path: Path,
    title: str = "Emergency Detection — Precision-Recall Curves (Validation)",
    baseline_rate: Optional[float] = None,
) -> Path:
    """Plot multiple models' Precision-Recall curves on one figure."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8.5, 6))
    for name, (y_true, probs, ap) in curves.items():
        precision, recall, _ = precision_recall_curve(y_true, probs)
        ax.plot(recall, precision, linewidth=2.0, label=f"{name} (PR-AUC={ap:.4f})")
    if baseline_rate is not None:
        ax.axhline(
            baseline_rate,
            color="gray",
            linestyle="--",
            linewidth=1.2,
            label=f"Random baseline ({baseline_rate:.4f})",
        )
    ax.set_xlabel("Recall (Emergency Sensitivity)")
    ax.set_ylabel("Precision (Emergency PPV)")
    ax.set_title(title, fontweight="bold")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.legend(loc="upper right", fontsize=9)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def upsert_comparison_rows(rows: list[dict[str, Any]], csv_path: Path = COMPARISON_CSV) -> pd.DataFrame:
    """Append or update experiment rows in `reports/phase2_model_comparison.csv`."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    new_df = pd.DataFrame(rows)
    for col in COMPARISON_COLUMNS:
        if col not in new_df.columns:
            new_df[col] = np.nan
    new_df = new_df[COMPARISON_COLUMNS]

    if csv_path.exists():
        old_df = pd.read_csv(csv_path)
        for col in COMPARISON_COLUMNS:
            if col not in old_df.columns:
                old_df[col] = np.nan
        old_df = old_df[COMPARISON_COLUMNS]
        # Replace matching (task, model, feature_config, imbalance_strategy) rows cleanly
        key_cols = ["task", "model", "feature_config", "imbalance_strategy"]
        combined = pd.concat([old_df, new_df], ignore_index=True)
        combined = combined.drop_duplicates(subset=key_cols, keep="last")
    else:
        combined = new_df

    combined.to_csv(csv_path, index=False)
    return combined


def metrics_to_comparison_row(
    metrics: dict[str, Any],
    feature_config: str,
    imbalance_strategy: str,
    notes: str = "",
) -> dict[str, Any]:
    """Convert an evaluate_multiclass or evaluate_binary_detector dict to a CSV row."""
    return {
        "task": metrics["task"],
        "model": metrics["model"],
        "feature_config": feature_config,
        "imbalance_strategy": imbalance_strategy,
        "accuracy": round(metrics["accuracy"], 4) if "accuracy" in metrics else np.nan,
        "macro_f1": round(metrics["macro_f1"], 4) if "macro_f1" in metrics else np.nan,
        "weighted_f1": round(metrics["weighted_f1"], 4) if "weighted_f1" in metrics else np.nan,
        "macro_precision": round(metrics["macro_precision"], 4) if "macro_precision" in metrics else np.nan,
        "macro_recall": round(metrics["macro_recall"], 4) if "macro_recall" in metrics else np.nan,
        "emergency_precision": round(metrics["emergency_precision"], 4) if "emergency_precision" in metrics else np.nan,
        "emergency_recall": round(metrics["emergency_recall"], 4) if "emergency_recall" in metrics else np.nan,
        "emergency_f1": round(metrics["emergency_f1"], 4) if "emergency_f1" in metrics else np.nan,
        "pr_auc": round(metrics["pr_auc"], 4) if "pr_auc" in metrics else np.nan,
        "fit_seconds": metrics.get("fit_seconds", np.nan),
        "predict_seconds": metrics.get("predict_seconds", np.nan),
        "notes": notes,
    }


def make_internal_temporal_split(
    train_df: pd.DataFrame,
    cutoff_date: str = "2025-10-15",
) -> tuple[np.ndarray, np.ndarray]:
    """Return boolean masks (fit_mask, holdout_mask) splitting train chronologically."""
    dates = pd.to_datetime(train_df["complaint_date"])
    holdout = (dates >= pd.Timestamp(cutoff_date)).to_numpy()
    fit = ~holdout
    return fit, holdout
