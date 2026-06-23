"""
pipeline.py — Orchestrates the full ranking pipeline.

Stages:
  0 — Dataset loading
  1 — Data normalization (inside loader)
  2 — Honeypot detection
  3 — Candidate filtering (soft — score penalties)
  4 — Feature engineering
  5 — Scoring
  6 — Ranking
  7 — Reasoning generation
  8 — Submission generation

Phase 1: load_and_prepare()  → Stages 0–4
Phase 2: run_full_pipeline() → Stages 0–8
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from src.config import Config, load_config
from src.features.availability import AvailabilityExtractor
from src.features.base import FeatureRegistry
from src.features.behavioral import BehavioralExtractor
from src.features.career_evidence import CareerEvidenceExtractor
from src.features.consistency import ConsistencyExtractor
from src.features.experience import ExperienceExtractor
from src.features.skills import SkillsExtractor
from src.features.trust import TrustExtractor
from src.honeypot import HoneypotDetector
from src.loader import CandidateLoader
from src.logger import ProgressLogger, get_logger, setup_logging_from_config
from src.models import CandidateProfile, ParseResult

logger = get_logger(__name__)


def build_feature_registry(config: Config) -> FeatureRegistry:
    """
    Build and return the feature registry with all extractors in priority order.
    """
    registry = FeatureRegistry(config)
    registry.register(CareerEvidenceExtractor(config))
    registry.register(SkillsExtractor(config))
    registry.register(ExperienceExtractor(config))
    registry.register(BehavioralExtractor(config))
    registry.register(TrustExtractor(config))
    registry.register(AvailabilityExtractor(config))
    registry.register(ConsistencyExtractor(config))
    return registry


def load_and_prepare(
    config: Optional[Config] = None,
    candidates_path: Optional[Path] = None,
    sample_n: Optional[int] = None,
) -> List[CandidateProfile]:
    """
    Run Stages 0–4: Load → Normalize → Honeypot detect → Feature extract.

    Returns list of CandidateProfile with features populated.
    Honeypots included with is_honeypot=True (scorer zeroes them).
    """
    if config is None:
        config = load_config()
    setup_logging_from_config(config)

    t0 = time.perf_counter()
    logger.info("=" * 60)
    logger.info("Redrob Ranking Pipeline — Phase 1: Load & Prepare")
    logger.info("=" * 60)

    # Stage 0+1: Load and normalize
    logger.info("Stage 0/1: Loading and normalizing candidates...")
    loader = CandidateLoader(config)

    if sample_n is not None:
        result: ParseResult = loader.load_sample(n=sample_n, path=candidates_path)
    else:
        result = loader.load(path=candidates_path)

    candidates = result.candidates
    logger.info(
        "Loaded %d candidates (failed: %d) in %.2fs",
        result.total_parsed, result.total_failed, result.elapsed_seconds,
    )

    # Stage 2: Honeypot detection
    logger.info("Stage 2: Running honeypot detection...")
    detector = HoneypotDetector(config)
    n_honeypots = detector.detect_batch(candidates)
    logger.info("Honeypots detected: %d", n_honeypots)

    # Stage 3: Soft filter (score handles exclusion)
    logger.info("Stage 3: Soft filter — scoring will handle penalties/exclusions")

    # Stage 4: Feature engineering
    logger.info("Stage 4: Extracting features for %d candidates...", len(candidates))
    registry = build_feature_registry(config)

    progress = ProgressLogger(
        total=len(candidates),
        name="features",
        interval=config.dataset.stream_chunk_size,
        logger=get_logger("pipeline.features"),
    )
    for candidate in candidates:
        registry.extract_all(candidate)
        progress.step()
    progress.done()

    logger.info("Feature extraction complete. Extractors: %s", registry.extractor_names)
    logger.info("Phase 1 complete in %.2fs", time.perf_counter() - t0)
    logger.info("=" * 60)

    return candidates


def run_full_pipeline(
    config: Optional[Config] = None,
    candidates_path: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    weights_path: Optional[Path] = None,
    sample_n: Optional[int] = None,
    team_id: str = "team_submission",
    run_diagnostics: bool = True,
) -> tuple:
    """
    Run the complete pipeline Stages 0–8.

    Returns:
        (ranked_list, all_candidates, score_breakdowns, diagnostics_path)
    """
    # Lazy imports to avoid circular deps at module load time
    from src.scorer import CandidateScorer, load_weights
    from src.ranker import CandidateRanker

    if config is None:
        config = load_config()
    setup_logging_from_config(config)

    t_total = time.perf_counter()

    # Stages 0–4
    candidates = load_and_prepare(
        config=config,
        candidates_path=candidates_path,
        sample_n=sample_n,
    )

    # Stage 5: Scoring
    logger.info("Stage 5: Scoring %d candidates...", len(candidates))
    weights = load_weights(weights_path)
    scorer = CandidateScorer(config, weights)
    t_score = time.perf_counter()
    breakdowns_list = scorer.score_all(candidates)
    scorer.normalize_scores(candidates, breakdowns_list)
    logger.info("Scoring complete in %.2fs", time.perf_counter() - t_score)

    breakdowns_dict = scorer.get_all_breakdowns()

    # Stage 6+7: Rank + reasoning
    logger.info("Stage 6/7: Ranking and generating reasoning...")
    ranker = CandidateRanker(config)
    ranked = ranker.rank(candidates, breakdowns_dict)

    # Stage 8: Write submission CSV
    resolved_output = output_dir or config.paths.output_dir
    csv_path = ranker.write_submission(ranked, resolved_output, team_id)
    logger.info("Submission written: %s", csv_path)

    # Diagnostics
    diag_path = None
    if run_diagnostics:
        from src.diagnostics import write_diagnostics
        diag_path = write_diagnostics(ranked, candidates, breakdowns_dict, weights, resolved_output)

    total_elapsed = time.perf_counter() - t_total
    logger.info("Full pipeline complete in %.2fs", total_elapsed)

    return ranked, candidates, breakdowns_dict, diag_path
