"""
honeypot.py — Honeypot detection engine (Stage 2).

Detects candidates with fabricated or impossible profiles and marks
them with is_honeypot=True. These candidates receive a score of 0
and are ranked at the bottom.

Detection rules are cumulative flag-scoring:
  - Multiple independent anomalies → higher confidence
  - Single strong anomaly can exceed threshold alone
  - All flags and their scores are logged for auditability

~80 honeypots are expected in the 100K dataset. Our conservative
threshold ensures we don't accidentally exclude real candidates.
"""

from __future__ import annotations

from typing import List

from src.config import Config, HoneypotConfig
from src.logger import get_logger
from src.models import CandidateProfile

logger = get_logger(__name__)


class HoneypotDetector:
    """
    Evaluates each candidate for honeypot signals and sets:
      - candidate.honeypot_flag_score
      - candidate.is_honeypot
      - candidate.honeypot_reasons

    All detection rules are independent; scores are additive.
    A candidate is flagged when total score >= config threshold.
    """

    def __init__(self, config: Config) -> None:
        self._cfg: HoneypotConfig = config.honeypot

    def detect(self, candidate: CandidateProfile) -> None:
        """
        Run all detection rules on a single candidate.
        Mutates candidate in-place.

        Args:
            candidate: Normalised CandidateProfile.
        """
        flag_score = 0.0
        reasons: List[str] = []

        # --- Rule 1: Expert skill with zero duration months ---
        expert_zero = [
            s.name for s in candidate.skills
            if s.proficiency == "expert" and s.duration_months == 0
        ]
        if expert_zero:
            flag_score += self._cfg.expert_zero_duration_flag_score
            reasons.append(
                f"Expert-proficiency skill(s) with 0 months usage: {expert_zero[:3]}"
            )

        # --- Rule 2: YoE discrepancy > threshold ---
        discrepancy = candidate.derived_yoe_discrepancy
        if discrepancy > self._cfg.yoe_discrepancy_years:
            flag_score += self._cfg.yoe_discrepancy_flag_score
            reasons.append(
                f"YoE discrepancy: stated={candidate.years_of_experience:.1f}, "
                f"derived={candidate.derived_yoe_from_history:.1f}, "
                f"gap={discrepancy:.1f}yr"
            )

        # --- Rule 3: Salary range inversion (min > max) ---
        if self._cfg.check_salary_inversion:
            salary = candidate.redrob_signals.expected_salary_range_inr_lpa
            if salary.is_inverted:
                flag_score += self._cfg.salary_inversion_flag_score
                reasons.append(
                    f"Salary range inverted: min={salary.min_lpa} > max={salary.max_lpa}"
                )

        # --- Rule 4: Endorsements >> connections with low network ---
        connections = candidate.redrob_signals.connection_count
        if connections < self._cfg.endorsement_min_connections:
            max_endorsements = max(
                (s.endorsements for s in candidate.skills), default=0
            )
            if connections > 0:
                ratio = max_endorsements / connections
                if ratio > self._cfg.endorsement_ratio_threshold:
                    flag_score += self._cfg.endorsement_flag_score
                    reasons.append(
                        f"Endorsements ({max_endorsements}) >> connections ({connections}), "
                        f"ratio={ratio:.1f}"
                    )
            elif max_endorsements > 10:
                # No connections at all but has endorsements
                flag_score += self._cfg.endorsement_flag_score
                reasons.append(
                    f"Endorsements ({max_endorsements}) with 0 connections"
                )

        # --- Rule 5: Many expert skills (≥ 5) — suspicious combination ---
        expert_count = sum(1 for s in candidate.skills if s.proficiency == "expert")
        if expert_count >= 5:
            flag_score += 1.0
            reasons.append(f"Unusually many expert-level skills: {expert_count}")

        # --- Rule 6: Career history has no plausible dates ---
        # (All roles start before 2000 or future dates)
        from datetime import date
        suspicious_dates = [
            r for r in candidate.career_history
            if r.start_date.year < 1990 or r.start_date > date(2026, 12, 31)
        ]
        if suspicious_dates:
            flag_score += 1.5
            reasons.append(
                f"Suspicious career dates: {[str(r.start_date) for r in suspicious_dates[:2]]}"
            )

        # --- Verdict ---
        candidate.honeypot_flag_score = flag_score
        candidate.honeypot_reasons = reasons

        if flag_score >= self._cfg.exclusion_threshold:
            candidate.is_honeypot = True
            logger.debug(
                "Honeypot detected: %s (score=%.1f) — %s",
                candidate.candidate_id,
                flag_score,
                "; ".join(reasons),
            )

    def detect_batch(self, candidates: List[CandidateProfile]) -> int:
        """
        Run honeypot detection on all candidates.

        Args:
            candidates: List of CandidateProfile instances.

        Returns:
            Count of candidates flagged as honeypots.
        """
        flagged = 0
        for candidate in candidates:
            self.detect(candidate)
            if candidate.is_honeypot:
                flagged += 1

        logger.info(
            "Honeypot detection complete: %d flagged out of %d (%.2f%%)",
            flagged,
            len(candidates),
            (flagged / max(len(candidates), 1)) * 100,
        )
        return flagged
