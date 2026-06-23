"""
features/consistency.py — Consistency / honeypot-related feature extractor.

Features computed (used both for scoring penalties and honeypot detection):
  - F21: yoe_consistency_score (multiplier on final score)
  - F22: skill_credibility_multiplier (multiplier on skill scores)
  - F23: seniority_signal

FIX-3 (audit): Removed non-technical leadership/management terms from
_SENIORITY_TERMS. These terms ("manager", "director", "vp", "managed team",
"owned roadmap") are more common in non-technical profiles (Operations
Managers, HR Directors) than in specialist ML engineers, causing the signal
to be INVERTED — top-100 AI engineers averaged 0.27 vs 0.48 in the full pool.
Now only technical leadership terms are included.
"""

from __future__ import annotations

from src.config import Config
from src.features.base import FeatureExtractor
from src.models import CandidateProfile

# FIX-3: Removed management hierarchy terms that were anti-predictive.
# Kept only terms that indicate TECHNICAL seniority within an engineering career.
# Removed: "manager", "director", "vp", "managed team", "owned roadmap"
# These appear far more in Tier-D titles (Ops Manager, HR Director) than ML engineers.
_SENIORITY_TERMS = frozenset([
    "senior",             # Direct engineering seniority indicator
    "lead",               # Technical lead / lead engineer
    "staff",              # Staff engineer level (Google/Meta/Stripe ladder)
    "principal",          # Principal engineer / principal scientist
    "tech lead",          # Technical leadership without management
    "engineering manager", # Retained: explicitly a technical org-level role
    "head of engineering", # Retained: technical leadership specifically
    "mentored",           # Evidence of technical mentorship in descriptions
    "architected",        # Architectural ownership — strong engineering signal
    "designed system",    # System design ownership in descriptions
])


class ConsistencyExtractor(FeatureExtractor):
    """Extracts consistency and seniority features."""

    name = "consistency"

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        self._yoe_threshold = config.honeypot.yoe_discrepancy_years

    def extract(self, candidate: CandidateProfile) -> None:
        self._set(candidate, "f21_yoe_consistency",
                  self._yoe_consistency(candidate.derived_yoe_discrepancy))
        self._set(candidate, "f22_skill_credibility",
                  self._skill_credibility(candidate))
        self._set(candidate, "f23_seniority_signal",
                  self._seniority_signal(candidate))

    # -----------------------------------------------------------------------
    # F21: YoE consistency
    # -----------------------------------------------------------------------

    def _yoe_consistency(self, discrepancy: float) -> float:
        """
        Penalise large gaps between stated and career-history-derived YoE.
        0 discrepancy = 1.0; 5+ year discrepancy = 0.5 (partial trust).
        """
        return max(1.0 - discrepancy / 5.0, 0.5)

    # -----------------------------------------------------------------------
    # F22: Skill credibility multiplier
    # -----------------------------------------------------------------------

    def _skill_credibility(self, candidate: CandidateProfile) -> float:
        """
        Penalise "expert" skills with zero usage months.
        Each such skill reduces multiplier by 0.15, floor at 0.4.
        """
        suspect_count = sum(
            1 for s in candidate.skills
            if s.proficiency == "expert" and s.duration_months == 0
        )
        return max(1.0 - 0.15 * suspect_count, 0.4)

    # -----------------------------------------------------------------------
    # F23: Seniority signal
    # -----------------------------------------------------------------------

    def _seniority_signal(self, candidate: CandidateProfile) -> float:
        """
        Detect seniority indicators in title and descriptions.
        3+ indicators = 1.0.
        """
        text = (
            candidate.current_title_lower + " " + candidate.all_descriptions_lower
        )
        count = sum(1 for term in _SENIORITY_TERMS if term in text)
        return min(count / 3.0, 1.0)
