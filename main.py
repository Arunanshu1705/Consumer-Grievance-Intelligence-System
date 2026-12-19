"""Phase 1 entrypoint: data caching, quality checks, EDA, and baseline models."""

from __future__ import annotations

import argparse
import json
import logging

from src.complaint_classifier import run_complaint_baselines
from src.config import (
    REPORTS_DIR,
    TARGET_COMPLAINT_TYPE,
    TARGET_OFFICE,
)
from src.data_loader import (
    download_dataset_files,
    load_response_time_rules,
    load_test,
    load_train,
    load_val,
)
from src.eda import generate_eda_reports
from src.evaluation import format_comparison_table
from src.feature_engineering import build_intake_features
from src.office_router import run_office_baselines
from src.preprocessing import run_data_quality_checks

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def run_phase1(download_missing: bool = False, skip_baselines: bool = False) -> None:
    """Execute the complete Phase 1 workflow."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    if download_missing:
        logger.info("Ensuring dataset files are cached locally in dataset/...")
        download_dataset_files(targets=["train", "val", "test", "rules", "docs"])

    logger.info("Loading local Parquet datasets...")
    train_df = load_train()
    val_df = load_val()
    test_df = load_test()
    rules_df = load_response_time_rules()

    logger.info(
        "Loaded splits | train=%s | val=%s | test=%s | rules=%s",
        train_df.shape,
        val_df.shape,
        test_df.shape,
        rules_df.shape,
    )

    # 1. Data quality checks
    logger.info("Running data quality checks...")
    dq_report = run_data_quality_checks(
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        rules_df=rules_df,
    )
    with open(REPORTS_DIR / "data_quality_report.json", "w", encoding="utf-8") as fh:
        json.dump(dq_report, fh, indent=2)
    logger.info("Saved data quality report to %s", REPORTS_DIR / "data_quality_report.json")

    # 2. Exploratory data analysis (train/val only)
    logger.info("Generating exploratory data analysis reports and plots...")
    generate_eda_reports(train_df=train_df, val_df=val_df, rules_df=rules_df)

    if skip_baselines:
        logger.info("Skipping baseline model training (--skip-baselines).")
        return

    # 3. Leakage-safe intake feature extraction
    logger.info("Building strictly intake-only features...")
    X_train = build_intake_features(train_df)
    X_val = build_intake_features(val_df)

    y_train_type = train_df[TARGET_COMPLAINT_TYPE]
    y_val_type = val_df[TARGET_COMPLAINT_TYPE]

    y_train_office = train_df[TARGET_OFFICE]
    y_val_office = val_df[TARGET_OFFICE]

    # 4. Baseline complaint classification models
    complaint_results = run_complaint_baselines(
        X_train=X_train,
        y_train=y_train_type,
        X_val=X_val,
        y_val=y_val_type,
        save_artifacts=True,
    )

    # 5. Baseline office routing models
    office_results = run_office_baselines(
        X_train=X_train,
        y_train=y_train_office,
        X_val=X_val,
        y_val=y_val_office,
        save_artifacts=True,
    )

    # 6. Summary comparison table
    all_results = complaint_results + office_results
    comparison_df = format_comparison_table(all_results)
    comparison_path = REPORTS_DIR / "baseline_comparison.csv"
    comparison_df.to_csv(comparison_path, index=False)
    logger.info("Saved baseline comparison table to %s", comparison_path)
    print("\n=== Phase 1 Baseline Comparison (Chronological Validation Set) ===")
    print(comparison_df.to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Consumer Grievance Intelligence System — Phase 1 Pipeline"
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download missing dataset Parquet files from the official manifest.",
    )
    parser.add_argument(
        "--skip-baselines",
        action="store_true",
        help="Run only data quality checks and EDA without training baselines.",
    )
    args = parser.parse_args()
    run_phase1(download_missing=args.download, skip_baselines=args.skip_baselines)


if __name__ == "__main__":
    main()
