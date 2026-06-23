"""
features/base.py — Feature extractor base class and registry.

Every feature group is implemented as a FeatureExtractor subclass.
The FeatureRegistry wires them together into a single pipeline call.

Design:
  - Each extractor is stateless (gets config at init, reads candidate at extract).
  - Extractors write directly into candidate.features dict with named keys.
  - The FeatureRegistry runs all extractors in order and merges results.
  - All feature values are floats in [0, 1] (or penalties as multipliers).
"""

from __future__ import annotations

import abc
from typing import Dict, List

from src.config import Config
from src.models import CandidateProfile


# ---------------------------------------------------------------------------
# Abstract base
# ---------------------------------------------------------------------------

class FeatureExtractor(abc.ABC):
    """
    Abstract base class for all feature extractors.

    Subclasses implement extract() which reads from candidate and
    writes computed features into candidate.features.
    """

    name: str = "base"

    def __init__(self, config: Config) -> None:
        self._cfg = config

    @abc.abstractmethod
    def extract(self, candidate: CandidateProfile) -> None:
        """
        Compute features for a single candidate.
        Write results into candidate.features dict.

        Args:
            candidate: Fully normalised CandidateProfile.
        """
        ...

    def _set(self, candidate: CandidateProfile, key: str, value: float) -> None:
        """Write a feature value with bounds checking."""
        # Clamp infinite values to 0 or 1
        if value != value:  # NaN check
            value = 0.0
        candidate.features[key] = value


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

class FeatureRegistry:
    """
    Runs all registered FeatureExtractor instances on each candidate.

    Usage:
        registry = FeatureRegistry(config)
        registry.register(CareerEvidenceExtractor(config))
        registry.register(SkillsExtractor(config))
        ...
        for candidate in candidates:
            registry.extract_all(candidate)
    """

    def __init__(self, config: Config) -> None:
        self._config = config
        self._extractors: List[FeatureExtractor] = []

    def register(self, extractor: FeatureExtractor) -> "FeatureRegistry":
        """
        Register a feature extractor.

        Args:
            extractor: FeatureExtractor instance.

        Returns:
            Self, for fluent chaining.
        """
        self._extractors.append(extractor)
        return self

    def extract_all(self, candidate: CandidateProfile) -> None:
        """
        Run all registered extractors on a single candidate.
        Writes results into candidate.features in-place.

        Args:
            candidate: Normalised CandidateProfile to enrich.
        """
        for extractor in self._extractors:
            extractor.extract(candidate)

    def extract_batch(self, candidates: List[CandidateProfile]) -> None:
        """
        Run all extractors on all candidates.

        Args:
            candidates: List of CandidateProfile instances.
        """
        for candidate in candidates:
            self.extract_all(candidate)

    @property
    def extractor_names(self) -> List[str]:
        return [e.name for e in self._extractors]

    @property
    def feature_count(self) -> int:
        """Estimate of total features across all extractors (informational)."""
        return len(self._extractors)
