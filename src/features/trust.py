"""
features/trust.py — Trust and external validation feature extractor.

Features computed:
  - F18: external_validation_score
"""

from __future__ import annotations

from src.config import Config
from src.features.base import FeatureExtractor
from src.models import CandidateProfile


class TrustExtractor(FeatureExtractor):
    """Extracts trust and external validation features."""

    name = "trust"

    def __init__(self, config: Config) -> None:
        super().__init__(config)

    def extract(self, candidate: CandidateProfile) -> None:
        self._set(candidate, "f18_external_validation",
                  self._external_validation(candidate))

    # -----------------------------------------------------------------------
    # F18: External validation composite
    # -----------------------------------------------------------------------

    def _external_validation(self, candidate: CandidateProfile) -> float:
        """
        GitHub (60%) + Identity verification (40%).
        github_activity_score: -1 → 0, 0–100 → 0.0–1.0.
        verification: verified_email (0.4), verified_phone (0.3), linkedin (0.3).
        """
        signals = candidate.redrob_signals

        # GitHub component
        github = signals.github_score_normalised  # Already normalised in parsers

        # Verification component
        verification = (
            (0.4 if signals.verified_email else 0.0)
            + (0.3 if signals.verified_phone else 0.0)
            + (0.3 if signals.linkedin_connected else 0.0)
        )

        return github * 0.6 + verification * 0.4
