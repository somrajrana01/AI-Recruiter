"""
features/experience.py — Experience-based feature extractor.

Features computed:
  - F12: yoe_fit_score
  - F13: ai_yoe_focused
  - F14: tenure_stability
"""

from __future__ import annotations

from src.config import Config
from src.features.base import FeatureExtractor
from src.models import CandidateProfile


class ExperienceExtractor(FeatureExtractor):
    """Extracts experience-related features."""

    name = "experience"

    def __init__(self, config: Config) -> None:
        super().__init__(config)

    def extract(self, candidate: CandidateProfile) -> None:
        yoe = candidate.years_of_experience

        self._set(candidate, "f12_yoe_fit", self._yoe_fit(yoe))
        self._set(candidate, "f13_ai_yoe_focused", self._ai_yoe_focused(candidate, yoe))
        self._set(candidate, "f14_tenure_stability", self._tenure_stability(candidate))

    # -----------------------------------------------------------------------
    # F12: YoE fit — peaked at 6.5 years
    # -----------------------------------------------------------------------

    def _yoe_fit(self, yoe: float) -> float:
        """
        JD target: 5–9 years, ideal ~6.5.
        Graded scoring with soft boundaries.
        """
        if yoe < 0:
            return 0.0
        elif yoe <= 3.0:
            return 0.2
        elif yoe <= 5.0:
            return 0.5 + 0.1 * (yoe - 3.0)        # 0.5 → 0.7
        elif yoe <= 9.0:
            # Gaussian-ish: peak at 6.5, width 3.5
            deviation = abs(yoe - 6.5) / 3.5
            return 0.7 + 0.3 * (1.0 - deviation)   # 0.7 → 1.0 → 0.7
        elif yoe <= 12.0:
            return 0.7
        elif yoe <= 15.0:
            return 0.5
        else:
            return 0.3

    # -----------------------------------------------------------------------
    # F13: AI-focused YoE ratio
    # -----------------------------------------------------------------------

    def _ai_yoe_focused(self, candidate: CandidateProfile, yoe: float) -> float:
        """
        Fraction of total career spent in AI-relevant roles.
        """
        if yoe <= 0:
            return 0.0
        total_months = yoe * 12.0
        ai_months = float(candidate.derived_ai_role_months)
        return min(ai_months / max(total_months, 1.0), 1.0)

    # -----------------------------------------------------------------------
    # F14: Tenure stability
    # -----------------------------------------------------------------------

    def _tenure_stability(self, candidate: CandidateProfile) -> float:
        """
        Mean tenure per role in months. JD wants 3+ year commitment.
        >36 months mean = 1.0; <12 months mean = 0.3.
        """
        if not candidate.career_history:
            return 0.5

        durations = [r.duration_months for r in candidate.career_history if r.duration_months > 0]
        if not durations:
            return 0.5

        mean_tenure = sum(durations) / len(durations)

        if mean_tenure < 12:
            return 0.3
        elif mean_tenure < 24:
            return 0.6
        elif mean_tenure < 36:
            return 0.85
        else:
            return 1.0
