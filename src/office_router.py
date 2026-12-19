"""Phase 1 baseline office routing pipeline (3 classes).

Trains a majority-class Dummy baseline and a class-weighted Logistic Regression
baseline on strictly intake-only features, evaluated on the official
chronological validation set. Ready for Phase 2 optimization & calibration.
"""

from __future__ import annotations

import logging
import time
from typing import Any

import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.config import (
    MODELS_DIR,
    PLOTS_DIR,
    RANDOM_STATE,
    REPORTS_DIR,
    TARGET_OFFICE,
)
from src.evaluation import (
    evaluate_multiclass,
    save_confusion_matrix_plot,
    save_metrics_json,
)
from src.feature_engineering import build_linear_preprocessor

logger = logging.getLogger(__name__)


def build_office_baseline_models() -> dict[str, Pipeline]:
    """Construct Phase 1 baseline pipelines for office routing."""
    return {
        "dummy_most_frequent": Pipeline(
            steps=[
                ("preprocessor", build_linear_preprocessor()),
                ("classifier", DummyClassifier(strategy="most_frequent", random_state=RANDOM_STATE)),
            ]
        ),
        "logreg_balanced": Pipeline(
            steps=[
                ("preprocessor", build_linear_preprocessor()),
                (
                    "classifier",
                    LogisticRegression(
                        class_weight="balanced",
                        solver="lbfgs",
                        max_iter=300,
                        C=1.0,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
    }


def run_office_baselines(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    save_artifacts: bool = True,
) -> list[dict[str, Any]]:
    """Fit and evaluate baseline office routing models."""
    labels = sorted(y_train.dropna().unique().tolist())
    models = build_office_baseline_models()
    results: list[dict[str, Any]] = []

    for model_name, pipeline in models.items():
        logger.info("Training office router baseline: %s", model_name)
        t0 = time.perf_counter()
        pipeline.fit(X_train, y_train)
        fit_seconds = time.perf_counter() - t0

        t1 = time.perf_counter()
        y_pred = pipeline.predict(X_val)
        pred_seconds = time.perf_counter() - t1

        metrics = evaluate_multiclass(
            y_true=y_val,
            y_pred=y_pred,
            labels=labels,
            emergency_label=None,
            model_name=model_name,
            task_name=TARGET_OFFICE,
        )
        metrics["fit_seconds"] = round(fit_seconds, 2)
        metrics["predict_seconds"] = round(pred_seconds, 2)
        results.append(metrics)

        logger.info(
            "[%s] Val Accuracy=%.4f | Macro-F1=%.4f | Weighted-F1=%.4f (fit %.1fs)",
            model_name,
            metrics["accuracy"],
            metrics["macro_f1"],
            metrics["weighted_f1"],
            fit_seconds,
        )

        if save_artifacts:
            save_metrics_json(
                metrics, REPORTS_DIR / f"baseline_office_{model_name}.json"
            )
            save_confusion_matrix_plot(
                metrics["confusion_matrix"],
                labels=labels,
                output_path=PLOTS_DIR / f"cm_office_{model_name}.png",
                title=f"Office Routing — {model_name} (Validation)",
                normalize=True,
            )
            if model_name != "dummy_most_frequent":
                MODELS_DIR.mkdir(parents=True, exist_ok=True)
                joblib.dump(
                    pipeline, MODELS_DIR / f"baseline_office_{model_name}.joblib"
                )

    return results
