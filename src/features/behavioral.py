"""
features/behavioral.py — Behavioral signal feature extractor.

Features computed:
  - F15: availability_composite
  - F16: response_reliability_score
  - F17: platform_engagement_score
"""

from __future__ import annotations

from src.config import Config
from src.features.base import FeatureExtractor
from src.models import CandidateProfile


class BehavioralExtractor(FeatureExtractor):
    """Extracts behavioral signal features from redrob_signals."""

    name = "behavioral"

    def __init__(self, config: Config) -> None:
        super().__init__(config)

    def extract(self, candidate: CandidateProfile) -> None:
        signals = candidate.redrob_signals
        days_since = candidate.derived_days_since_active

        self._set(candidate, "f15_availability",
                  self._availability(signals.open_to_work_flag, days_since))
        self._set(candidate, "f16_response_reliability",
                  self._response_reliability(signals))
        self._set(candidate, "f17_platform_engagement",
                  self._platform_engagement(signals))

    # -----------------------------------------------------------------------
    # F15: Availability composite
    # -----------------------------------------------------------------------

    def _availability(self, open_to_work: bool, days_since_active: int) -> float:
        """
        Combine open_to_work flag (weight 0.5) with recency score (weight 0.5).
        """
        open_weight = 1.0 if open_to_work else 0.0

        if days_since_active <= 30:
            recency = 1.0
        elif days_since_active <= 60:
            recency = 0.8
        elif days_since_active <= 90:
            recency = 0.6
        elif days_since_active <= 180:
            recency = 0.4
        else:
            recency = 0.2

        return open_weight * 0.5 + recency * 0.5

    # -----------------------------------------------------------------------
    # F16: Response reliability
    # -----------------------------------------------------------------------

    def _response_reliability(self, signals) -> float:
        """
        Combines recruiter_response_rate, avg_response_time (capped at 1 week),
        and interview_completion_rate.
        """
        # Response rate: 0–1
        rr = float(signals.recruiter_response_rate)

        # Response time: 0 hrs = 1.0, 168 hrs (1 week) = 0.0
        rt_hours = float(signals.avg_response_time_hours)
        rt_score = max(1.0 - rt_hours / 168.0, 0.0)

        # Interview completion
        icr = float(signals.interview_completion_rate)

        return rr * 0.6 + rt_score * 0.2 + icr * 0.2

    # -----------------------------------------------------------------------
    # F17: Platform engagement
    # -----------------------------------------------------------------------

    def _platform_engagement(self, signals) -> float:
        """
        Combines profile completeness and saved_by_recruiters as a proxy
        for market validation.
        """
        completeness = signals.profile_completeness_score / 100.0
        saved = min(signals.saved_by_recruiters_30d / 10.0, 1.0)

        return completeness * 0.5 + saved * 0.5
