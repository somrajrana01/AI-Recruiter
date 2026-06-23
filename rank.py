"""
rank.py — Official submission entry point.

Produces the competition submission CSV from candidates.jsonl.

Usage (as specified in submission_metadata_template.yaml):
    python rank.py --candidates ./candidates.jsonl --out ./submission.csv

Additional options:
    python rank.py --candidates ./candidates.jsonl --out ./submission.csv --weights ./configs/weights.yaml
    python rank.py --candidates ./candidates.jsonl --out ./submission.csv --sample 1000
    python rank.py --candidates ./candidates.jsonl --out ./submission.csv --no-diagnostics
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.config import load_config
from src.logger import get_logger, setup_logging


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Redrob Ranking Challenge — Full Pipeline"
    )
    parser.add_argument(
        "--candidates", type=Path, required=True,
        help="Path to candidates.jsonl (or .jsonl.gz)",
    )
    parser.add_argument(
        "--out", type=Path, required=True,
        help="Output path for submission CSV, e.g. ./submission.csv",
    )
    parser.add_argument(
        "--config", type=Path, default=None,
        help="Path to settings.yaml (default: configs/settings.yaml)",
    )
    parser.add_argument(
        "--weights", type=Path, default=None,
        help="Path to weights.yaml (default: configs/weights.yaml)",
    )
    parser.add_argument(
        "--team-id", default="team_submission",
        help="Team ID for submission filename (default: team_submission)",
    )
    parser.add_argument(
        "--sample", type=int, default=None,
        help="Load only first N candidates (for testing)",
    )
    parser.add_argument(
        "--no-diagnostics", action="store_true",
        help="Skip diagnostics report generation",
    )
    parser.add_argument(
        "--log-level", default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    setup_logging(level=args.log_level)
    logger = get_logger("rank")

    logger.info("Redrob Ranking Challenge — submission pipeline")
    logger.info("Candidates: %s", args.candidates)
    logger.info("Output:     %s", args.out)

    # Validate inputs
    if not args.candidates.exists():
        logger.error("Candidates file not found: %s", args.candidates)
        sys.exit(1)

    # Load config
    try:
        config = load_config(args.config)
    except (FileNotFoundError, ValueError) as exc:
        logger.error("Config error: %s", exc)
        sys.exit(1)

    # Determine output directory from --out path
    out_path = Path(args.out)
    out_dir = out_path.parent
    team_id = out_path.stem

    t0 = time.perf_counter()

    # Run full pipeline
    from src.pipeline import run_full_pipeline
    ranked, candidates, breakdowns, diag_path = run_full_pipeline(
        config=config,
        candidates_path=args.candidates,
        output_dir=out_dir,
        weights_path=args.weights,
        sample_n=args.sample,
        team_id=team_id,
        run_diagnostics=not args.no_diagnostics,
    )

    # The pipeline writes to {out_dir}/{team_id}.csv
    # If user specified a different filename, copy it
    pipeline_csv = out_dir / f"{team_id}.csv"
    if pipeline_csv != out_path:
        shutil.copy2(pipeline_csv, out_path)
        logger.info("Submission copied to: %s", out_path)
    else:
        logger.info("Submission at: %s", out_path)

    elapsed = time.perf_counter() - t0
    n_honeypots = sum(1 for c in candidates if c.is_honeypot)
    hp_in_top = sum(1 for rc in ranked if rc.candidate.is_honeypot)

    logger.info("=" * 60)
    logger.info("PIPELINE SUMMARY")
    logger.info("=" * 60)
    logger.info("Total candidates processed: %d", len(candidates))
    logger.info("Honeypots detected:         %d (%.2f%%)",
                n_honeypots, n_honeypots / max(len(candidates), 1) * 100)
    logger.info("Honeypots in top 100:       %d (must be 0 to pass Stage 3)", hp_in_top)
    logger.info("Top candidate:              %s | %s | %.4f",
                ranked[0].candidate_id, ranked[0].candidate.current_title, ranked[0].score)
    logger.info("Total runtime:              %.2fs", elapsed)
    if diag_path:
        logger.info("Diagnostics report:         %s", diag_path)
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
