"""
ranker.py — Top-100 ranking pipeline (Stages 6, 7, 8).

Stage 6: Sort scored candidates → select top 100
Stage 7: Generate per-candidate reasoning strings
Stage 8: Write submission CSV

Design decisions:
  - heapq.nlargest for O(n log k) top-100 selection (k=100)
  - Monotonic score enforcement (required by submission spec)
  - Reasoning templates vary based on candidate archetype to pass Stage 4 checks
  - All reasoning claims are grounded in actual profile data (no hallucination)
  - Validation run against submission spec before writing CSV
"""

from __future__ import annotations

import csv
import heapq
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from src.config import Config
from src.logger import get_logger
from src.models import CandidateProfile
from src.scorer import ScoreBreakdown
from src.utils import ensure_dir

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# RankedCandidate — the output unit
# ---------------------------------------------------------------------------

@dataclass
class RankedCandidate:
    """
    Fully ranked candidate with all data needed for CSV submission.
    """
    rank: int
    candidate_id: str
    score: float
    reasoning: str
    candidate: CandidateProfile
    breakdown: Optional[ScoreBreakdown] = None


# ---------------------------------------------------------------------------
# Reasoning generator
# ---------------------------------------------------------------------------

class ReasoningGenerator:
    """
    Generates factual, specific, rank-consistent reasoning strings.

    Rules enforced:
      1. Every claim references actual profile data.
      2. Tone matches rank (rank-1: strong; rank-80: acknowledges gaps).
      3. Reasonings differ substantively across candidates.
      4. Never hallucinate skills, titles, or companies.
      5. Explicitly acknowledges key weaknesses for mid/low ranks.
    """

    def generate(
        self,
        candidate: CandidateProfile,
        breakdown: Optional[ScoreBreakdown],
        rank: int,
    ) -> str:
        """
        Generate the reasoning string for a single ranked candidate.

        Args:
            candidate: Normalised CandidateProfile.
            breakdown: ScoreBreakdown with signal analysis.
            rank:      Final assigned rank (1–100).

        Returns:
            1–2 sentence reasoning string.
        """
        parts = []
        f = candidate.features
        signals = candidate.redrob_signals

        # ---- Opening: identity + experience ----
        yoe = candidate.years_of_experience
        title = candidate.current_title
        company = candidate.current_company

        parts.append(f"{title} with {yoe:.1f}yr at {company}")

        # ---- Primary signal: what actually got them ranked ----
        primary = self._primary_signal(candidate, f, signals)
        if primary:
            parts.append(primary)

        # ---- Secondary signal ----
        secondary = self._secondary_signal(candidate, f, signals, rank)
        if secondary:
            parts.append(secondary)

        # ---- Concern (honest, for rank >= 15) ----
        if rank >= 15:
            concern = self._concern(candidate, f, signals, breakdown)
            if concern:
                parts.append(concern)

        sentence = "; ".join(parts) + "."

        # Ensure length is reasonable (1–2 sentences = ~50–200 chars)
        if len(sentence) > 250:
            # Trim to two strongest parts
            sentence = "; ".join(parts[:2]) + "."

        return sentence

    # -----------------------------------------------------------------------
    # Signal extractors
    # -----------------------------------------------------------------------

    def _primary_signal(
        self, candidate: CandidateProfile, f: dict, signals
    ) -> str:
        """Return the single most compelling signal."""
        # Best case: retrieval domain evidence + product company
        if f.get("f1_retrieval_domain_evidence", 0) >= 0.5 and f.get("f2_has_product_company", 0) == 1.0:
            return f"built retrieval/ranking systems at {candidate.current_company}"

        # Verified assessment score
        if f.get("f9_assessment_composite", 0.4) > 0.65 and signals.skill_assessment_scores:
            best_skill, best_score = max(signals.skill_assessment_scores.items(), key=lambda x: x[1])
            return f"Redrob assessment {best_skill.upper()} {best_score:.0f}/100"

        # AI role months
        if candidate.derived_ai_role_months >= 36:
            return f"{candidate.derived_ai_role_months}mo in AI/ML roles"

        # Retrieval skills
        retrieval = [s.name for s in candidate.matched_retrieval_skills if s.duration_months > 6]
        if retrieval:
            return f"retrieval skills: {', '.join(retrieval[:2])}"

        # Product company + AI-relevant title
        if f.get("f2_has_product_company", 0) == 1.0 and f.get("f5_title_tier", 0) >= 0.75:
            return f"product company background ({candidate.current_company})"

        # GitHub
        if signals.github_activity_score >= 50:
            return f"GitHub score {signals.github_activity_score:.0f}/100"

        # JD skill count
        matched = len(candidate.matched_jd_skills)
        if matched >= 3:
            return f"{matched} JD-relevant skills with usage evidence"

        return ""

    def _secondary_signal(
        self, candidate: CandidateProfile, f: dict, signals, rank: int
    ) -> str:
        """Return a supporting signal different from the primary."""
        # Availability
        if signals.open_to_work_flag and signals.notice_period_days <= 30:
            return f"open to work; {signals.notice_period_days}d notice"
        if signals.notice_period_days <= 60:
            return f"{signals.notice_period_days}d notice"

        # Response rate
        if signals.recruiter_response_rate >= 0.6:
            return f"response rate {signals.recruiter_response_rate:.0%}"

        # GitHub (secondary)
        if signals.github_activity_score >= 30:
            return f"GitHub {signals.github_activity_score:.0f}/100"

        # Location
        loc = candidate.location
        if any(c in candidate.location_lower for c in ["pune", "noida", "bangalore", "bengaluru", "hyderabad", "mumbai"]):
            return f"India-based ({loc})"

        # YoE in range
        yoe = candidate.years_of_experience
        if 5 <= yoe <= 9:
            return f"{yoe:.1f}yr in target range"

        return ""

    def _concern(
        self,
        candidate: CandidateProfile,
        f: dict,
        signals,
        breakdown: Optional[ScoreBreakdown],
    ) -> str:
        """Return the most significant concern, if any."""
        if candidate.derived_services_only:
            return "services-only career (lower product-company signal)"
        if signals.notice_period_days > 90:
            return f"{signals.notice_period_days}d notice (above JD preference)"
        if candidate.derived_days_since_active > 120:
            return f"last active {candidate.derived_days_since_active}d ago"
        if f.get("f1_retrieval_domain_evidence", 0) < 0.1:
            return "no explicit retrieval system evidence in descriptions"
        if f.get("f5_title_tier", 0) <= 0.1:
            return f"title '{candidate.current_title}' not AI/engineering match"
        if not signals.open_to_work_flag:
            return "not marked open-to-work"
        return ""


# ---------------------------------------------------------------------------
# CandidateRanker
# ---------------------------------------------------------------------------

class CandidateRanker:
    """
    Selects the top 100 candidates from scored pool and generates submission.

    Ensures:
      - Honeypots never appear in top 100.
      - Scores are non-increasing (required by submission spec).
      - Tie-breaking by candidate_id ascending.
      - Reasoning strings are factual and varied.
    """

    def __init__(self, config: Config) -> None:
        self._config = config
        self._reasoning_gen = ReasoningGenerator()

    def rank(
        self,
        candidates: List[CandidateProfile],
        breakdowns: Dict[str, ScoreBreakdown],
    ) -> List[RankedCandidate]:
        """
        Produce the final ranked list of top 100 candidates.

        Args:
            candidates:  All candidates with final_score populated.
            breakdowns:  ScoreBreakdown dict keyed by candidate_id.

        Returns:
            List of 100 RankedCandidate objects, rank 1 first.
        """
        t0 = time.perf_counter()

        # Filter out honeypots
        live = [c for c in candidates if not c.is_honeypot]
        honeypot_count = len(candidates) - len(live)
        if honeypot_count > 0:
            logger.info("Excluded %d honeypots from ranking pool", honeypot_count)

        if len(live) < 100:
            logger.warning(
                "Only %d non-honeypot candidates available (need 100)", len(live)
            )

        # Select top 100 using heap — O(n log 100) ≈ O(n)
        top_100 = heapq.nlargest(
            100,
            live,
            key=lambda c: (c.final_score, c.candidate_id),  # ID asc for tie-break
        )

        # Sort: primary=score desc, secondary=candidate_id asc (spec requirement)
        top_100.sort(key=lambda c: (-c.final_score, c.candidate_id))

        # Enforce monotonic non-increasing scores for spec compliance
        top_100 = self._enforce_monotonic(top_100)

        # Generate reasoning and build RankedCandidate list
        ranked: List[RankedCandidate] = []
        for rank_pos, candidate in enumerate(top_100, start=1):
            bd = breakdowns.get(candidate.candidate_id)
            reasoning = self._reasoning_gen.generate(candidate, bd, rank_pos)
            candidate.rank = rank_pos
            ranked.append(RankedCandidate(
                rank=rank_pos,
                candidate_id=candidate.candidate_id,
                score=candidate.final_score,
                reasoning=reasoning,
                candidate=candidate,
                breakdown=bd,
            ))

        elapsed = time.perf_counter() - t0
        logger.info(
            "Ranking complete: top %d selected in %.3fs "
            "(honeypots excluded: %d, pool: %d)",
            len(ranked), elapsed, honeypot_count, len(live),
        )

        # Verify no honeypots slipped through
        hp_in_top = sum(1 for rc in ranked if rc.candidate.is_honeypot)
        if hp_in_top > 0:
            logger.error("CRITICAL: %d honeypots in top-100! Investigate.", hp_in_top)

        return ranked

    def write_submission(
        self,
        ranked: List[RankedCandidate],
        output_dir: Path,
        team_id: str = "team_submission",
    ) -> Path:
        """
        Write the submission CSV.

        Args:
            ranked:     List of 100 RankedCandidate objects.
            output_dir: Directory to write to.
            team_id:    Filename stem (becomes {team_id}.csv).

        Returns:
            Path to the written CSV file.
        """
        ensure_dir(output_dir)
        csv_path = output_dir / f"{team_id}.csv"

        with open(csv_path, "w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            # Header row
            writer.writerow(["candidate_id", "rank", "score", "reasoning"])
            # Data rows
            for rc in ranked:
                # Escape any commas in reasoning
                writer.writerow([
                    rc.candidate_id,
                    rc.rank,
                    f"{rc.score:.6f}",
                    rc.reasoning,
                ])

        logger.info("Submission CSV written: %s (%d rows)", csv_path, len(ranked))

        # Run basic validation
        errors = self._validate_submission(csv_path)
        if errors:
            logger.error("Submission validation errors:\n" + "\n".join(f"  - {e}" for e in errors))
        else:
            logger.info("Submission validation: PASSED")

        return csv_path

    # -----------------------------------------------------------------------
    # Helpers
    # -----------------------------------------------------------------------

    def _enforce_monotonic(self, sorted_candidates: List[CandidateProfile]) -> List[CandidateProfile]:
        """
        Ensure scores are strictly non-increasing.
        If two adjacent scores are out of order due to floating point, clamp.
        """
        if not sorted_candidates:
            return sorted_candidates

        prev_score = sorted_candidates[0].final_score
        for c in sorted_candidates[1:]:
            if c.final_score > prev_score:
                c.final_score = prev_score
            prev_score = c.final_score

        return sorted_candidates

    def _validate_submission(self, csv_path: Path) -> List[str]:
        """
        Lightweight validation matching submission spec requirements.
        Returns list of error strings (empty = valid).
        """
        import re
        errors = []
        cid_pattern = re.compile(r"^CAND_[0-9]{7}$")

        try:
            with open(csv_path, "r", encoding="utf-8", newline="") as fh:
                reader = csv.reader(fh)
                rows = list(reader)
        except Exception as exc:
            return [f"Cannot read CSV: {exc}"]

        if not rows:
            return ["CSV is empty"]

        header = rows[0]
        if header != ["candidate_id", "rank", "score", "reasoning"]:
            errors.append(f"Header mismatch: {header}")

        data_rows = rows[1:]
        if len(data_rows) != 100:
            errors.append(f"Expected 100 data rows, got {len(data_rows)}")

        seen_ids = set()
        seen_ranks = set()
        scores_by_rank = []

        for i, row in enumerate(data_rows, start=2):
            if len(row) < 4:
                errors.append(f"Row {i}: too few columns ({len(row)})")
                continue
            cid, rank_s, score_s = row[0].strip(), row[1].strip(), row[2].strip()

            if not cid_pattern.match(cid):
                errors.append(f"Row {i}: invalid candidate_id '{cid}'")
            if cid in seen_ids:
                errors.append(f"Row {i}: duplicate id '{cid}'")
            seen_ids.add(cid)

            try:
                rank_val = int(rank_s)
                if not 1 <= rank_val <= 100:
                    errors.append(f"Row {i}: rank {rank_val} out of [1,100]")
                if rank_val in seen_ranks:
                    errors.append(f"Row {i}: duplicate rank {rank_val}")
                seen_ranks.add(rank_val)
            except ValueError:
                errors.append(f"Row {i}: rank '{rank_s}' not integer")
                rank_val = None

            try:
                score_val = float(score_s)
                scores_by_rank.append((rank_val, score_val))
            except ValueError:
                errors.append(f"Row {i}: score '{score_s}' not float")

        # Check monotonic scores
        scores_by_rank.sort(key=lambda x: x[0] if x[0] else 0)
        for i in range(len(scores_by_rank) - 1):
            r1, s1 = scores_by_rank[i]
            r2, s2 = scores_by_rank[i + 1]
            if s1 is not None and s2 is not None and s1 < s2:
                errors.append(f"Score not non-increasing: rank {r1} ({s1}) < rank {r2} ({s2})")

        return errors
