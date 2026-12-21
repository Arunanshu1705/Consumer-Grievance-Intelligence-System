"""Pure NumPy/Pandas metric implementations.

This environment's Windows Application Control policy blocks several scikit-learn
native binaries (`_cython_blas`, `_quad_tree`, ...), which makes `sklearn.metrics`,
`sklearn.ensemble`, `sklearn.tree`, and `sklearn.linear_model` unimportable.
These helpers replicate the exact sklearn semantics needed by the pipeline so the
existing Phase 1/2 code paths keep working without those binaries.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd


def _as_labels(y: np.ndarray | pd.Series) -> np.ndarray:
    return np.asarray(y)


def accuracy_score(y_true, y_pred) -> float:
    y_true, y_pred = _as_labels(y_true), _as_labels(y_pred)
    return float(np.mean(y_true == y_pred))


def confusion_matrix(y_true, y_pred, labels=None) -> np.ndarray:
    y_true, y_pred = _as_labels(y_true), _as_labels(y_pred)
    if labels is None:
        labels = np.union1d(np.unique(y_true), np.unique(y_pred))
    labels = np.asarray(labels)
    idx = {v: i for i, v in enumerate(labels)}
    cm = np.zeros((len(labels), len(labels)), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        if t in idx and p in idx:
            cm[idx[t], idx[p]] += 1
    return cm


def _prf_per_class(
    y_true, y_pred, labels, zero_division: float = 0.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (precision, recall, f1, support) arrays aligned with `labels`."""
    y_true, y_pred = _as_labels(y_true), _as_labels(y_pred)
    labels = np.asarray(labels)
    prec = np.full(len(labels), zero_division, dtype=np.float64)
    rec = np.full(len(labels), zero_division, dtype=np.float64)
    f1 = np.full(len(labels), zero_division, dtype=np.float64)
    sup = np.zeros(len(labels), dtype=np.int64)
    for i, lab in enumerate(labels):
        tp = int(np.sum((y_true == lab) & (y_pred == lab)))
        fp = int(np.sum((y_true != lab) & (y_pred == lab)))
        fn = int(np.sum((y_true == lab) & (y_pred != lab)))
        sup[i] = int(np.sum(y_true == lab))
        p = tp / (tp + fp) if (tp + fp) > 0 else zero_division
        r = tp / (tp + fn) if (tp + fn) > 0 else zero_division
        prec[i] = p
        rec[i] = r
        f1[i] = (2 * p * r / (p + r)) if (p + r) > 0 else zero_division
    return prec, rec, f1, sup


def _average(scores: np.ndarray, weights: Optional[np.ndarray], average: str) -> float:
    if average == "macro":
        return float(np.mean(scores))
    if average == "weighted":
        w = np.ones(len(scores)) if weights is None else weights.astype(np.float64)
        return float(np.sum(scores * w) / np.sum(w))
    if average == "micro":
        return float(np.average(scores))
    raise ValueError(f"Unknown average: {average}")


def precision_score(
    y_true,
    y_pred,
    labels=None,
    average: str = "binary",
    pos_label=1,
    zero_division: float = 0,
) -> float:
    y_true, y_pred = _as_labels(y_true), _as_labels(y_pred)
    if labels is None:
        labels = np.union1d(np.unique(y_true), np.unique(y_pred))
        if average == "binary":
            labels = np.asarray([pos_label])
    prec, _, _, sup = _prf_per_class(y_true, y_pred, labels, zero_division=float(zero_division))
    if average == "binary":
        lab = np.asarray([pos_label])
        m = np.isin(labels, lab)
        return float(prec[m][0]) if m.any() else float(zero_division)
    return _average(prec, sup, average)


def recall_score(
    y_true,
    y_pred,
    labels=None,
    average: str = "binary",
    pos_label=1,
    zero_division: float = 0,
) -> float:
    y_true, y_pred = _as_labels(y_true), _as_labels(y_pred)
    if labels is None:
        labels = np.union1d(np.unique(y_true), np.unique(y_pred))
        if average == "binary":
            labels = np.asarray([pos_label])
    _, rec, _, sup = _prf_per_class(y_true, y_pred, labels, zero_division=float(zero_division))
    if average == "binary":
        lab = np.asarray([pos_label])
        m = np.isin(labels, lab)
        return float(rec[m][0]) if m.any() else float(zero_division)
    return _average(rec, sup, average)


def f1_score(
    y_true,
    y_pred,
    labels=None,
    average: str = "binary",
    pos_label=1,
    zero_division: float = 0,
) -> float:
    y_true, y_pred = _as_labels(y_true), _as_labels(y_pred)
    if labels is None:
        labels = np.union1d(np.unique(y_true), np.unique(y_pred))
        if average == "binary":
            labels = np.asarray([pos_label])
    _, _, f1, sup = _prf_per_class(y_true, y_pred, labels, zero_division=float(zero_division))
    if average == "binary":
        lab = np.asarray([pos_label])
        m = np.isin(labels, lab)
        return float(f1[m][0]) if m.any() else float(zero_division)
    return _average(f1, sup, average)


def classification_report(
    y_true,
    y_pred,
    labels=None,
    output_dict: bool = False,
    zero_division: float = 0,
    digits: int = 4,
):
    y_true, y_pred = _as_labels(y_true), _as_labels(y_pred)
    if labels is None:
        labels = np.union1d(np.unique(y_true), np.unique(y_pred))
    labels = list(labels)
    prec, rec, f1, sup = _prf_per_class(y_true, y_pred, labels, zero_division=float(zero_division))

    acc = accuracy_score(y_true, y_pred)
    macro_p = float(np.mean(prec))
    macro_r = float(np.mean(rec))
    macro_f = float(np.mean(f1))
    wsum = sup.sum() if sup.sum() > 0 else 1.0
    w_p = float(np.sum(prec * sup) / wsum)
    w_r = float(np.sum(rec * sup) / wsum)
    w_f = float(np.sum(f1 * sup) / wsum)

    report = {
        label: {
            "precision": round(float(prec[i]), digits),
            "recall": round(float(rec[i]), digits),
            "f1-score": round(float(f1[i]), digits),
            "support": int(sup[i]),
        }
        for i, label in enumerate(labels)
    }
    report["accuracy"] = round(acc, digits)
    report["macro avg"] = {
        "precision": round(macro_p, digits),
        "recall": round(macro_r, digits),
        "f1-score": round(macro_f, digits),
        "support": int(len(y_true)),
    }
    report["weighted avg"] = {
        "precision": round(w_p, digits),
        "recall": round(w_r, digits),
        "f1-score": round(w_f, digits),
        "support": int(len(y_true)),
    }
    if output_dict:
        return report

    # Plain-text rendering mirroring sklearn's classification_report layout
    header = f"{'':>22}" + "".join(f"{h:>10}" for h in ["precision", "recall", "f1-score", "support"])
    lines = [header]
    width = max([len(str(l)) for l in labels] + [22])
    for i, label in enumerate(labels):
        lines.append(
            f"{str(label):>{width}}"
            f"{prec[i]:>10.{digits}f}{rec[i]:>10.{digits}f}{f1[i]:>10.{digits}f}{sup[i]:>10d}"
        )
    lines.append(f"{'accuracy':>{width}}{'':>10}{acc:>10.{digits}f}{'':>10}")
    lines.append(
        f"{'macro avg':>{width}}{macro_p:>10.{digits}f}{macro_r:>10.{digits}f}{macro_f:>10.{digits}f}{len(y_true):>10d}"
    )
    lines.append(
        f"{'weighted avg':>{width}}{w_p:>10.{digits}f}{w_r:>10.{digits}f}{w_f:>10.{digits}f}{len(y_true):>10d}"
    )
    return "\n".join(lines) + "\n"


def _binary_clf_curve(y_true, probs) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return fps, tps, thresholds sorted by decreasing score (sklearn semantics)."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probs, dtype=float)
    desc = np.argsort(-p, kind="mergesort")
    y_s = y[desc]
    p_s = p[desc]
    distinct = np.where(np.diff(p_s))[0]
    threshold_idxs = np.r_[distinct, y.size - 1]
    tps = np.cumsum(y_s)[threshold_idxs]
    fps = 1 + threshold_idxs - tps
    thresholds = p_s[threshold_idxs]
    return fps.astype(float), tps.astype(float), thresholds


def precision_recall_curve(y_true, probs):
    """Return (precision, recall, thresholds) matching sklearn's output.

    sklearn reverses the curve so that recall is monotonically DECREASING and
    appends a sentinel point (precision=1, recall=0).
    """
    fps, tps, thresholds = _binary_clf_curve(y_true, probs)
    tp_total = max(float(np.sum(np.asarray(y_true) == 1)), 1.0)
    precision = tps / np.maximum(tps + fps, np.finfo(float).eps)
    recall = tps / tp_total
    # Reverse so recall decreases (highest threshold last in original order)
    precision = precision[::-1]
    recall = recall[::-1]
    thresholds = thresholds[::-1]
    precision = np.r_[precision, 1.0]
    recall = np.r_[recall, 0.0]
    return precision, recall, thresholds


def average_precision_score(y_true, probs) -> float:
    """sklearn definition: AP = sum((R_n - R_{n-1}) * P_n) over the PR curve."""
    precision, recall, _ = precision_recall_curve(y_true, probs)
    return float(-np.sum(np.diff(recall) * np.asarray(precision)[:-1]))


def roc_auc_score(y_true, probs) -> float:
    """Mann-Whitney U statistic with tie-averaged ranks (handles binary y)."""
    from scipy.stats import rankdata

    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probs, dtype=float)
    n_pos = int(y.sum())
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        raise ValueError("roc_auc_score requires both classes present")
    ranks = rankdata(p, method="average")
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


# ---------------------------------------------------------------------------
# Regression metrics (Phase 3 Module A)
# ---------------------------------------------------------------------------


def mean_absolute_error(y_true, y_pred) -> float:
    return float(np.mean(np.abs(np.asarray(y_true, float) - np.asarray(y_pred, float))))


def median_absolute_error(y_true, y_pred) -> float:
    return float(np.median(np.abs(np.asarray(y_true, float) - np.asarray(y_pred, float))))


def mean_squared_error(y_true, y_pred) -> float:
    return float(np.mean((np.asarray(y_true, float) - np.asarray(y_pred, float)) ** 2))


def root_mean_squared_error(y_true, y_pred) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def r2_score(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    return float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0
