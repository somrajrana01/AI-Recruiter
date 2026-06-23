"""
features/availability.py — Availability and geography feature extractors.

Features computed:
  - F19: notice_period_score
  - F20: geography_fit_score
"""

from __future__ import annotations

from src.config import Config
from src.features.base import FeatureExtractor
from src.models import CandidateProfile


class AvailabilityExtractor(FeatureExtractor):
    """Extracts notice period and geography features."""

    name = "availability"

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        self._preferred_cities = config.geography.preferred_cities_set
        self._good_cities = config.geography.good_cities_set

    def extract(self, candidate: CandidateProfile) -> None:
        self._set(candidate, "f19_notice_period",
                  self._notice_period_score(candidate.redrob_signals.notice_period_days))
        self._set(candidate, "f20_geography_fit",
                  self._geography_fit(candidate))

    # -----------------------------------------------------------------------
    # F19: Notice period
    # -----------------------------------------------------------------------

    def _notice_period_score(self, notice_days: int) -> float:
        """
        JD: loves sub-30 day notice. Can buy out 30 days.
        >90 days = bar gets higher.
        """
        if notice_days == 0:
            return 1.0
        elif notice_days <= 30:
            return 0.9
        elif notice_days <= 60:
            return 0.7
        elif notice_days <= 90:
            return 0.5
        elif notice_days <= 120:
            return 0.35
        else:
            return 0.2

    # -----------------------------------------------------------------------
    # F20: Geography fit
    # -----------------------------------------------------------------------

    def _geography_fit(self, candidate: CandidateProfile) -> float:
        """
        Pune/Noida = best. Major Indian cities = good. Overseas with relocation = ok.
        Remote preference caps score.
        """
        location_lower = candidate.location_lower
        country_lower = candidate.country_lower
        willing_to_relocate = candidate.redrob_signals.willing_to_relocate
        work_mode = candidate.redrob_signals.preferred_work_mode

        # Check preferred cities
        in_preferred = any(city in location_lower for city in self._preferred_cities)
        in_good = any(city in location_lower for city in self._good_cities)
        is_india = "india" in country_lower

        if in_preferred:
            score = 1.0
        elif in_good and is_india:
            score = 0.85
        elif is_india and willing_to_relocate:
            score = 0.7
        elif is_india:
            score = 0.5
        elif willing_to_relocate:
            score = 0.45
        else:
            score = 0.2

        # Remote preference cap
        if work_mode == "remote":
            score = min(score, 0.6)

        return score
