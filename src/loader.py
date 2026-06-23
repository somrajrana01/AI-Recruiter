"""
loader.py — Dataset loader for candidates.jsonl (Stage 0).

Responsibilities:
  1. Stream 100,000 JSONL records efficiently without loading the full file.
  2. Validate each record via SchemaValidator.
  3. Parse each validated record into a CandidateProfile.
  4. Run CandidateNormalizer on each profile.
  5. Return a ParseResult with candidates + failure report.

Design decisions:
  - Uses line-by-line streaming with ijson alternative avoided for
    simplicity — stdlib json is fast enough for single-line JSON objects.
  - Supports both .jsonl (plain) and .jsonl.gz (gzipped) input.
  - Chunk-based processing for better memory locality.
  - Failures are collected, not raised — the pipeline continues.
"""

from __future__ import annotations

import gzip
import json
import time
from pathlib import Path
from typing import Generator, Iterator, List, Optional, Tuple

from src.config import Config
from src.logger import ProgressLogger, get_logger
from src.models import CandidateProfile, ParseResult
from src.normalizer import CandidateNormalizer, set_reference_date
from src.parsers import (
    parse_career_history,
    parse_certifications,
    parse_education,
    parse_languages,
    parse_redrob_signals,
    parse_skills,
)
from src.schema_validator import SchemaValidator

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Line iterator (handles both plain and gzipped JSONL)
# ---------------------------------------------------------------------------

def _iter_lines(path: Path, encoding: str = "utf-8") -> Iterator[Tuple[int, str]]:
    """
    Yield (line_number, line_text) for each non-empty line in the file.
    Supports .jsonl (plain text) and .jsonl.gz (gzip compressed).

    Args:
        path:     Path to the JSONL or JSONL.GZ file.
        encoding: File encoding.

    Yields:
        (line_number, line_string) tuples starting from 1.
    """
    if not path.exists():
        raise FileNotFoundError(f"Candidates file not found: {path}")

    opener = gzip.open if path.suffix.lower() == ".gz" else open
    mode = "rt"

    with opener(str(path), mode, encoding=encoding) as fh:  # type: ignore[call-overload]
        for line_number, line in enumerate(fh, start=1):
            stripped = line.strip()
            if stripped:
                yield line_number, stripped


# ---------------------------------------------------------------------------
# Single-record parser
# ---------------------------------------------------------------------------

def _parse_candidate_from_raw(
    raw: dict,
    config: Config,
    normalizer: CandidateNormalizer,
) -> CandidateProfile:
    """
    Convert a validated raw dict into a fully normalised CandidateProfile.

    Args:
        raw:        Validated raw dict from JSONL.
        config:     Global config for services firm set etc.
        normalizer: Shared CandidateNormalizer instance.

    Returns:
        CandidateProfile with all derived fields populated.
    """
    profile_raw = raw["profile"]
    cid = str(raw["candidate_id"])

    candidate = CandidateProfile(
        candidate_id=cid,
        headline=str(profile_raw.get("headline", "")),
        summary=str(profile_raw.get("summary", "")),
        location=str(profile_raw.get("location", "")),
        location_lower=str(profile_raw.get("location", "")).lower(),
        country=str(profile_raw.get("country", "")),
        country_lower=str(profile_raw.get("country", "")).lower(),
        years_of_experience=float(profile_raw.get("years_of_experience", 0.0)),
        current_title=str(profile_raw.get("current_title", "")),
        current_title_lower=str(profile_raw.get("current_title", "")).lower(),
        current_company=str(profile_raw.get("current_company", "")),
        current_company_lower=str(profile_raw.get("current_company", "")).lower(),
        current_company_size=str(profile_raw.get("current_company_size", "")),
        current_industry=str(profile_raw.get("current_industry", "")),
        career_history=parse_career_history(
            raw.get("career_history", []),
            config.services_firms_set,
        ),
        education=parse_education(raw.get("education", [])),
        skills=parse_skills(raw.get("skills", [])),
        certifications=parse_certifications(raw.get("certifications", [])),
        languages=parse_languages(raw.get("languages", [])),
        redrob_signals=parse_redrob_signals(raw["redrob_signals"]),
    )

    # Run normalization in-place
    normalizer.normalize(candidate)

    return candidate


# ---------------------------------------------------------------------------
# Main loader
# ---------------------------------------------------------------------------

class CandidateLoader:
    """
    Streaming loader for the candidates JSONL file.

    Validates, parses, and normalises all candidates in a single pass.
    Returns a ParseResult containing all successfully parsed CandidateProfiles.
    """

    def __init__(self, config: Config) -> None:
        """
        Args:
            config: Loaded Config instance.
        """
        self._config = config
        self._validator = SchemaValidator()
        # Set the reference date for recency calculations once at construction
        set_reference_date(config.dataset.reference_date)
        self._normalizer = CandidateNormalizer(config)

    def load(self, path: Optional[Path] = None) -> ParseResult:
        """
        Load all candidates from the configured JSONL file.

        Args:
            path: Override the candidates file path (optional).
                  Defaults to config.paths.candidates_path.

        Returns:
            ParseResult with parsed candidates and failure report.
        """
        resolved_path = path or self._config.paths.candidates_path
        logger.info("Loading candidates from: %s", resolved_path)

        start_time = time.perf_counter()
        candidates: List[CandidateProfile] = []
        failed_ids: List[str] = []
        total_raw = 0
        total_failed = 0

        expected = self._config.dataset.expected_count
        chunk_size = self._config.dataset.stream_chunk_size
        encoding = self._config.dataset.encoding

        progress = ProgressLogger(
            total=expected,
            name="loader",
            interval=chunk_size,
            logger=get_logger("loader.progress"),
        )

        for line_number, line in _iter_lines(resolved_path, encoding):
            total_raw += 1

            # 1. Parse JSON
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as exc:
                logger.warning("Line %d: JSON parse error — %s", line_number, exc)
                failed_ids.append(f"line:{line_number}")
                total_failed += 1
                progress.step()
                continue

            # 2. Validate structure
            validation = self._validator.validate(raw, line_number)
            if not validation.is_valid:
                cid_label = validation.candidate_id or f"line:{line_number}"
                logger.debug(
                    "Validation failed for %s: %s",
                    cid_label,
                    "; ".join(validation.errors),
                )
                failed_ids.append(cid_label)
                total_failed += 1
                progress.step()
                continue

            # 3. Parse + normalize
            try:
                candidate = _parse_candidate_from_raw(raw, self._config, self._normalizer)
                candidates.append(candidate)
            except Exception as exc:
                cid_label = str(raw.get("candidate_id", f"line:{line_number}"))
                logger.warning("Parse error for %s: %s", cid_label, exc)
                failed_ids.append(cid_label)
                total_failed += 1
                progress.step()
                continue

            progress.step()

        progress.done()

        elapsed = time.perf_counter() - start_time
        result = ParseResult(
            candidates=candidates,
            total_raw=total_raw,
            total_parsed=len(candidates),
            total_failed=total_failed,
            failed_ids=failed_ids,
            elapsed_seconds=elapsed,
        )

        logger.info(result.summary())

        if total_raw != expected:
            logger.warning(
                "Expected %d candidates, found %d lines",
                expected,
                total_raw,
            )

        return result

    def load_sample(self, n: int = 50, path: Optional[Path] = None) -> ParseResult:
        """
        Load only the first N candidates. Useful for quick testing.

        Args:
            n:    Number of candidates to load.
            path: Optional path override.

        Returns:
            ParseResult containing at most n candidates.
        """
        resolved_path = path or self._config.paths.candidates_path
        logger.info("Loading sample of %d candidates from: %s", n, resolved_path)

        start_time = time.perf_counter()
        candidates: List[CandidateProfile] = []
        failed_ids: List[str] = []
        total_raw = 0
        total_failed = 0

        encoding = self._config.dataset.encoding

        for line_number, line in _iter_lines(resolved_path, encoding):
            if len(candidates) >= n:
                break

            total_raw += 1

            try:
                raw = json.loads(line)
            except json.JSONDecodeError as exc:
                failed_ids.append(f"line:{line_number}")
                total_failed += 1
                continue

            validation = self._validator.validate(raw, line_number)
            if not validation.is_valid:
                failed_ids.append(validation.candidate_id or f"line:{line_number}")
                total_failed += 1
                continue

            try:
                candidate = _parse_candidate_from_raw(raw, self._config, self._normalizer)
                candidates.append(candidate)
            except Exception as exc:
                logger.warning("Parse error line %d: %s", line_number, exc)
                total_failed += 1
                continue

        elapsed = time.perf_counter() - start_time
        result = ParseResult(
            candidates=candidates,
            total_raw=total_raw,
            total_parsed=len(candidates),
            total_failed=total_failed,
            failed_ids=failed_ids,
            elapsed_seconds=elapsed,
        )
        logger.info(result.summary())
        return result
