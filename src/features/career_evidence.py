"""
features/career_evidence.py — Career evidence feature extractor.

Features computed:
  - F1: retrieval_domain_evidence_score
  - F2: has_product_company (binary)
  - F3: ai_role_months_score
  - F4: services_only_penalty (multiplier)
  - F5: current_title_tier_score
  - F6: career_trajectory_score
  - F7: production_deployment_evidence
"""

from __future__ import annotations

from typing import Dict

from src.config import Config
from src.features.base import FeatureExtractor
from src.models import CandidateProfile

# ---------------------------------------------------------------------------
# Title tier mapping — built once at class level from config
# ---------------------------------------------------------------------------

def _build_tier_map(config: Config) -> Dict[str, float]:
    """Build a flat title → score map from the config title_tiers dict."""
    tiers = config.jd.title_tiers
    tier_map: Dict[str, float] = {}
    scores = {"tier_a": 1.0, "tier_b": 0.75, "tier_c": 0.5, "tier_d": 0.1}
    for tier_key, score in scores.items():
        for title in tiers.get(tier_key, []):
            tier_map[title.lower()] = score
    return tier_map


class CareerEvidenceExtractor(FeatureExtractor):
    """Extracts all career-evidence-related features."""

    name = "career_evidence"

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        self._tier_map = _build_tier_map(config)
        self._domain_keywords = list(config.jd.domain_evidence_set)
        self._production_keywords = list(config.jd.production_set)
        self._ownership_verbs = list(config.jd.ownership_set)
        self._ai_title_keywords = [kw.lower() for kw in config.jd.ai_title_keywords]

    def extract(self, candidate: CandidateProfile) -> None:
        desc = candidate.all_descriptions_lower

        self._set(candidate, "f1_retrieval_domain_evidence",
                  self._retrieval_domain_evidence(desc))
        self._set(candidate, "f2_has_product_company",
                  1.0 if candidate.derived_has_product_company else 0.0)
        self._set(candidate, "f3_ai_role_months",
                  self._ai_role_months_score(candidate.derived_ai_role_months))
        self._set(candidate, "f4_services_only_penalty",
                  1.0 if candidate.derived_services_only else 0.0)
        self._set(candidate, "f5_title_tier",
                  self._title_tier_score(candidate.current_title_lower))
        self._set(candidate, "f6_career_trajectory",
                  self._career_trajectory(candidate))
        self._set(candidate, "f7_production_deployment",
                  self._production_evidence(desc))

    # -----------------------------------------------------------------------
    # F1: Retrieval domain evidence
    # -----------------------------------------------------------------------

    def _retrieval_domain_evidence(self, desc: str) -> float:
        """
        Count unique domain keywords present in concatenated descriptions.
        Boost if ownership verbs co-occur.
        """
        matched_keywords = sum(1 for kw in self._domain_keywords if kw in desc)
        base_score = min(matched_keywords / 6.0, 1.0)

        # Boost if ownership verbs also present (indicates built, not just used)
        ownership_present = any(verb in desc for verb in self._ownership_verbs)
        if ownership_present and base_score > 0:
            base_score = min(base_score * 1.4, 1.0)

        return base_score

    # -----------------------------------------------------------------------
    # F3: AI role months
    # -----------------------------------------------------------------------

    def _ai_role_months_score(self, ai_months: int) -> float:
        """
        Normalize total AI role months. 60 months (5 years) = 1.0.
        """
        return min(ai_months / 60.0, 1.0)

    # -----------------------------------------------------------------------
    # F5: Title tier
    # -----------------------------------------------------------------------

    def _title_tier_score(self, title_lower: str) -> float:
        """
        Map current_title to a score from the tier map.
        Falls back to partial matching if exact title not found.
        """
        # Exact match first
        if title_lower in self._tier_map:
            return self._tier_map[title_lower]

        # Partial match: check if any tier title is a substring of the candidate title
        best_score = 0.0
        for tier_title, score in self._tier_map.items():
            if tier_title in title_lower or title_lower in tier_title:
                best_score = max(best_score, score)

        # If no match at all, check if title contains any AI keyword (Tier B fallback)
        if best_score == 0.0:
            has_ai_kw = any(kw in title_lower for kw in self._ai_title_keywords)
            if has_ai_kw:
                return 0.6  # Unrecognized AI title → Tier B fallback

        return best_score

    # -----------------------------------------------------------------------
    # F6: Career trajectory
    # -----------------------------------------------------------------------

    def _career_trajectory(self, candidate: CandidateProfile) -> float:
        """
        Assess whether career is trending toward or away from AI.
        Sorted by recency (most recent first).
        """
        history = sorted(
            candidate.career_history,
            key=lambda r: r.start_date,
            reverse=True,  # Most recent first
        )

        if not history:
            return 0.0

        # Check recency of AI-relevant role
        for i, role in enumerate(history):
            if role.is_ai_relevant_title:
                if i == 0:
                    return 1.0   # Current role is AI
                elif i == 1:
                    return 0.75  # Second most recent
                elif i == 2:
                    return 0.5   # Third most recent
                else:
                    return 0.2   # AI was a long time ago

        # No AI role found — check if current title has any AI signal via tier
        tier = self._title_tier_score(candidate.current_title_lower)
        if tier >= 0.75:
            return 0.6   # Strong tech title even if not explicitly AI
        return 0.1

    # -----------------------------------------------------------------------
    # F7: Production deployment evidence
    # -----------------------------------------------------------------------

    def _production_evidence(self, desc: str) -> float:
        """
        Count production-deployment keywords in descriptions.
        4+ unique = full score.
        """
        matched = sum(1 for kw in self._production_keywords if kw in desc)
        return min(matched / 4.0, 1.0)
