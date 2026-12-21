"""Phase 3 orchestrator: resolution regression, SLA monitoring, cluster detection."""

from __future__ import annotations

import argparse
import logging

from src.config import REPORTS_DIR

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="CGIS Phase 3 Pipeline")
    parser.add_argument(
        "--step",
        choices=["resolution", "sla", "duplicates", "outage", "all"],
        default="all",
        help="Run a specific Phase 3 module or all of them.",
    )
    args = parser.parse_args()

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    if args.step in ("sla", "all"):
        logger.info("=== Module B: Response-time rules parsing & SLA monitoring ===")
        from src.sla_monitor import run_module_b

        run_module_b()

    if args.step in ("duplicates", "all"):
        logger.info("=== Module C1: Probable duplicate detection ===")
        from src.data_loader import load_train, load_val
        from src.duplicate_detection import evaluate_duplicate_detection

        evaluate_duplicate_detection(load_train(), load_val())

    if args.step in ("outage", "all"):
        logger.info("=== Module C2: Outage-cluster detection ===")
        from src.data_loader import load_train, load_val
        from src.outage_detection import evaluate_outage_detection

        evaluate_outage_detection(load_train(), load_val())

    if args.step in ("resolution", "all"):
        logger.info("=== Module A: Resolution-time regression ===")
        from src.resolution_regressor import run_resolution_regression

        run_resolution_regression()

    logger.info("Phase 3 step '%s' complete.", args.step)


if __name__ == "__main__":
    main()
