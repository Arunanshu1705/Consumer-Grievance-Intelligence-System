"""Phase 2 orchestrator: shift diagnostics, feature ablation, modeling, routing & Emergency."""

from __future__ import annotations

import argparse
import json
import logging

import pandas as pd

from src.config import REPORTS_DIR
from src.data_loader import load_train, load_val
from src.feature_engineering import (
    add_causal_past_volume_features,
    build_intake_features,
    build_intake_features_v2,
)
from src.phase2_complaint_models import (
    build_feature_variants,
    run_complaint_model_benchmark,
    run_feature_ablation,
)
from src.phase2_emergency import run_emergency_detection_experiments
from src.phase2_office_routing import run_office_routing_experiments
from src.phase2_utils import COMPARISON_CSV, upsert_comparison_rows
from src.temporal_shift import run_temporal_shift_analysis

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def _seed_phase1_baselines() -> None:
    """Include verified Phase 1 Logistic Regression results in phase2_model_comparison.csv."""
    base_rows = []
    for path, task, model, notes in [
        (REPORTS_DIR / "baseline_complaint_dummy_most_frequent.json", "complaint_type", "dummy_most_frequent", "phase1_baseline"),
        (REPORTS_DIR / "baseline_complaint_logreg_balanced.json", "complaint_type", "logreg_balanced", "phase1_baseline"),
        (REPORTS_DIR / "baseline_office_dummy_most_frequent.json", "office_that_resolved_it", "dummy_most_frequent", "phase1_baseline"),
        (REPORTS_DIR / "baseline_office_logreg_balanced.json", "office_that_resolved_it", "logreg_balanced", "phase1_baseline"),
    ]:
        if path.exists():
            with open(path, "r", encoding="utf-8") as fh:
                m = json.load(fh)
            base_rows.append(
                {
                    "task": task,
                    "model": model,
                    "feature_config": "v1_phase1",
                    "imbalance_strategy": "balanced" if "balanced" in model else "none",
                    "accuracy": round(m["accuracy"], 4),
                    "macro_f1": round(m["macro_f1"], 4),
                    "weighted_f1": round(m["weighted_f1"], 4),
                    "macro_precision": round(m["macro_precision"], 4),
                    "macro_recall": round(m["macro_recall"], 4),
                    "emergency_precision": round(m["emergency_precision"], 4) if "emergency_precision" in m else None,
                    "emergency_recall": round(m["emergency_recall"], 4) if "emergency_recall" in m else None,
                    "emergency_f1": round(m["emergency_f1"], 4) if "emergency_f1" in m else None,
                    "pr_auc": None,
                    "fit_seconds": m.get("fit_seconds"),
                    "predict_seconds": m.get("predict_seconds"),
                    "notes": notes,
                }
            )
    if base_rows:
        upsert_comparison_rows(base_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="CGIS Phase 2 Advanced ML Pipeline")
    parser.add_argument(
        "--step",
        choices=["shift", "ablation", "complaints", "office", "emergency", "all"],
        default="all",
        help="Run a specific Phase 2 stage or all stages sequentially.",
    )
    parser.add_argument(
        "--feature-config",
        choices=["auto", "v1_phase1", "v2_cyclical", "v3_past_volume"],
        default="auto",
        help="Feature configuration for modeling steps (auto selects ablation winner or v3_past_volume).",
    )
    args = parser.parse_args()

    train_df = load_train()
    val_df = load_val()
    _seed_phase1_baselines()

    if args.step in ("shift", "all"):
        logger.info("=== Step: Temporal Distribution Shift Analysis ===")
        run_temporal_shift_analysis(train_df, val_df)

    chosen_cfg = args.feature_config
    variants = None

    if args.step in ("ablation", "all"):
        logger.info("=== Step: Feature Engineering Ablation ===")
        variants = build_feature_variants(train_df, val_df)
        winner = run_feature_ablation(train_df, val_df, variants)
        if chosen_cfg == "auto":
            chosen_cfg = winner

    if chosen_cfg == "auto":
        chosen_cfg = "v3_past_volume"

    def _get_pair(cfg: str) -> tuple[pd.DataFrame, pd.DataFrame]:
        if variants is not None and cfg in variants:
            return variants[cfg]
        if cfg == "v1_phase1":
            return build_intake_features(train_df), build_intake_features(val_df)
        v2_tr = build_intake_features_v2(train_df, include_raw_month=False)
        v2_va = build_intake_features_v2(val_df, include_raw_month=False)
        if cfg == "v2_cyclical":
            return v2_tr, v2_va
        return add_causal_past_volume_features(v2_tr, train_df, v2_va, val_df)

    if args.step in ("complaints", "office", "emergency", "all"):
        X_tr_sel, X_va_sel = _get_pair(chosen_cfg)

    if args.step in ("complaints", "all"):
        logger.info("=== Step: 7-Class Complaint Model Benchmark (%s) ===", chosen_cfg)
        run_complaint_model_benchmark(train_df, val_df, X_tr_sel, X_va_sel, chosen_cfg)

    if args.step in ("office", "all"):
        logger.info("=== Step: 3-Strategy Office Routing Experiments (%s) ===", chosen_cfg)
        run_office_routing_experiments(train_df, val_df, X_tr_sel, X_va_sel, chosen_cfg)

    if args.step in ("emergency", "all"):
        logger.info("=== Step: Binary Emergency Detection Experiments (%s) ===", chosen_cfg)
        X_tr_v1, X_va_v1 = (
            variants["v1_phase1"]
            if variants is not None
            else (build_intake_features(train_df), build_intake_features(val_df))
        )
        run_emergency_detection_experiments(
            train_df, val_df, X_tr_v1, X_va_v1, X_tr_sel, X_va_sel, chosen_cfg
        )

    if COMPARISON_CSV.exists():
        df = pd.read_csv(COMPARISON_CSV)
        print("\n=== Phase 2 Experiment Summary (sorted by task & macro_f1/pr_auc) ===")
        for task in ["complaint_type", "office_that_resolved_it", "emergency_binary"]:
            sub = df[df["task"] == task].copy()
            if len(sub) == 0:
                continue
            sort_col = "pr_auc" if task == "emergency_binary" else "macro_f1"
            sub = sub.sort_values(sort_col, ascending=False)
            print(f"\n--- {task} ---")
            cols = [
                "model", "feature_config", "imbalance_strategy",
                "accuracy", "macro_f1", "weighted_f1",
                "emergency_precision", "emergency_recall", "emergency_f1", "pr_auc", "fit_seconds"
            ]
            print(sub[cols].head(15).to_string(index=False))


if __name__ == "__main__":
    main()
