"""
features/skills.py — Skill-based feature extractor.

Features computed:
  - F8:  core_skill_duration_score
  - F9:  skill_assessment_composite
  - F10: retrieval_skill_depth
  - F11: skill_trust_score
"""

from __future__ import annotations

from typing import Dict, List

from src.config import Config
from src.features.base import FeatureExtractor
from src.models import CandidateProfile, SkillRecord

# Skill-to-relevance-tier weight for assessment scoring
_ASSESSMENT_WEIGHT_RETRIEVAL = 2.0
_ASSESSMENT_WEIGHT_CORE_AI = 1.0
_ASSESSMENT_WEIGHT_SUPPORTING = 0.5


class SkillsExtractor(FeatureExtractor):
    """Extracts all skill-related features."""

    name = "skills"

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        self._retrieval_set = config.jd.retrieval_skills_set
        self._core_ai_set = config.jd.core_ai_skills_set
        self._supporting_set = config.jd.supporting_skills_set

    def extract(self, candidate: CandidateProfile) -> None:
        self._set(candidate, "f8_skill_duration_score",
                  self._skill_duration_score(candidate))
        self._set(candidate, "f9_assessment_composite",
                  self._assessment_composite(candidate))
        self._set(candidate, "f10_retrieval_skill_depth",
                  self._retrieval_skill_depth(candidate))
        self._set(candidate, "f11_skill_trust",
                  self._skill_trust(candidate))

    # -----------------------------------------------------------------------
    # F8: Duration-weighted skill score
    # -----------------------------------------------------------------------

    def _skill_duration_score(self, candidate: CandidateProfile) -> float:
        """
        For each JD-matched skill, compute: duration_months × proficiency_weight.
        Normalize by dividing by 200.

        The constant 200 represents a strong candidate with ~2–3 core skills
        at advanced level (weight=3) for ~25 months each: 3 × 3 × 25 = 225 ≈ 200.
        """
        total = 0.0
        for skill in candidate.matched_jd_skills:
            total += skill.duration_months * skill.proficiency_weight
        return min(total / 200.0, 1.0)

    # -----------------------------------------------------------------------
    # F9: Assessment composite
    # -----------------------------------------------------------------------

    def _assessment_composite(self, candidate: CandidateProfile) -> float:
        """
        Weighted mean of Redrob assessment scores for JD-relevant skills.
        Retrieval skills weighted 2x, core AI 1x.

        FIX-4 (audit): Neutral fallback lowered from 0.40 → 0.25.
        The 0.40 floor was too generous — it gave candidates without any
        verified assessment a free 0.036 score (weight 0.090 × 0.40).
        At 0.25, the gap between "no assessments" and "verified skills at 80+"
        becomes 0.90 - 0.25 = 0.65 wide instead of 0.50, making verified
        assessments more meaningfully decisive (especially for ranks 14–25).
        """
        assessments = candidate.redrob_signals.skill_assessment_scores
        if not assessments:
            return 0.25  # FIX-4: was 0.40 — lower floor gives assessment holders more credit

        weighted_sum = 0.0
        weight_total = 0.0

        for skill_name_lower, score in assessments.items():
            if skill_name_lower in self._retrieval_set:
                w = _ASSESSMENT_WEIGHT_RETRIEVAL
            elif skill_name_lower in self._core_ai_set:
                w = _ASSESSMENT_WEIGHT_CORE_AI
            elif skill_name_lower in self._supporting_set:
                w = _ASSESSMENT_WEIGHT_SUPPORTING
            else:
                w = 0.3  # Irrelevant skill — count but low weight

            weighted_sum += score * w
            weight_total += w

        if weight_total == 0:
            return 0.25  # FIX-4: was 0.4

        return min((weighted_sum / weight_total) / 100.0, 1.0)

    # -----------------------------------------------------------------------
    # F10: Retrieval skill depth
    # -----------------------------------------------------------------------

    def _retrieval_skill_depth(self, candidate: CandidateProfile) -> float:
        """
        Count high-proficiency retrieval-specific skills with >6 months duration.
        3 or more = full score.
        """
        count = 0
        for skill in candidate.matched_retrieval_skills:
            is_high_prof = skill.proficiency in ("advanced", "expert")
            has_duration = skill.duration_months > 6
            if is_high_prof and has_duration:
                count += 1
        return min(count / 3.0, 1.0)

    # -----------------------------------------------------------------------
    # F11: Skill trust
    # -----------------------------------------------------------------------

    def _skill_trust(self, candidate: CandidateProfile) -> float:
        """
        For each skill with endorsements, check endorsement/connection ratio.
        Average plausibility across endorsed skills.
        """
        connections = max(candidate.redrob_signals.connection_count, 1)
        endorsed_skills = [s for s in candidate.skills if s.endorsements > 0]

        if not endorsed_skills:
            return 0.5  # Neutral — no endorsements, no penalty

        trust_scores = []
        for skill in endorsed_skills:
            # A trust ratio >1.0 means more endorsements than connections — suspicious
            ratio = skill.endorsements / connections
            trust = min(1.0, 1.0 / max(ratio, 0.1))
            trust_scores.append(trust)

        return sum(trust_scores) / len(trust_scores)
