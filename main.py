"""
main.py — Entry point for the Redrob Ranking Challenge pipeline.

Usage:
    # Full run (100K candidates):
    python main.py

    # Sample run (first N candidates, for testing):
    python main.py --sample 500

    # Custom candidates file:
    python main.py --candidates /path/to/candidates.jsonl

    # Custom config:
    python main.py --config /path/to/settings.yaml

Phase 1: Loads, validates, normalizes, detects honeypots, and extracts
features for all candidates. Scoring and ranking (Phase 2) are not
yet implemented.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

# Ensure src/ is on the path when running from project root
sys.path.insert(0, str(Path(__file__).parent))

from src.config import load_config
from src.logger import get_logger, setup_logging
from src.pipeline import load_and_prepare


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Redrob Ranking Challenge — Phase 1: Load & Prepare"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to settings.yaml (default: configs/settings.yaml)",
    )
    parser.add_argument(
        "--candidates",
        type=Path,
        default=None,
        help="Override candidates file path",
    )
    parser.add_argument(
        "--sample",
        type=int,
        default=None,
        help="Load only first N candidates (for quick testing)",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level (default: INFO)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Bootstrap logging before config is loaded
    setup_logging(level=args.log_level)
    logger = get_logger("main")

    # Load config
    try:
        config = load_config(args.config)
    except FileNotFoundError as exc:
        logger.error("Config file not found: %s", exc)
        sys.exit(1)
    except ValueError as exc:
        logger.error("Config validation error: %s", exc)
        sys.exit(1)

    logger.info("Configuration loaded from: %s", args.config or "default")
    logger.info("Reference date: %s", config.dataset.reference_date)

    # Run Phase 1
    t0 = time.perf_counter()

    candidates = load_and_prepare(
        config=config,
        candidates_path=args.candidates,
        sample_n=args.sample,
    )

    elapsed = time.perf_counter() - t0

    # Summary report
    total = len(candidates)
    honeypots = sum(1 for c in candidates if c.is_honeypot)
    with_features = sum(1 for c in candidates if c.features)
    open_to_work = sum(1 for c in candidates if c.redrob_signals.open_to_work_flag)
    product_cos = sum(1 for c in candidates if c.derived_has_product_company)
    services_only = sum(1 for c in candidates if c.derived_services_only)
    has_ai_role = sum(1 for c in candidates if c.derived_ai_role_months > 0)

    logger.info("")
    logger.info("=" * 60)
    logger.info("Phase 1 Summary")
    logger.info("=" * 60)
    logger.info("Total candidates:      %d", total)
    logger.info("Honeypots detected:    %d (%.2f%%)", honeypots, honeypots / max(total, 1) * 100)
    logger.info("With features:         %d", with_features)
    logger.info("Open to work:          %d", open_to_work)
    logger.info("Has product company:   %d", product_cos)
    logger.info("Services-only career:  %d", services_only)
    logger.info("Has AI role months:    %d", has_ai_role)
    logger.info("Total elapsed:         %.2fs", elapsed)
    logger.info("=" * 60)
    logger.info("Phase 1 complete. Ready for Phase 2 (scoring + ranking).")


if __name__ == "__main__":
    main()
