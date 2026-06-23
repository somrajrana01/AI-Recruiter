"""
normalizer.py — Candidate normalization pipeline (Stage 1).

Responsibilities:
  1. Build derived fields on CandidateProfile after initial parsing.
  2. Tag career roles with is_ai_relevant_title.
  3. Compute derived_ai_role_months, derived_has_product_company,
     derived_services_only.
  4. Build skills_by_name lookup dict.
  5. Build matched_jd_skills, matched_retrieval_skills, matched_core_ai_skills.
  6. Compute derived_yoe_from_history and derived_yoe_discrepancy.
  7. Build all_descriptions_lower for text scanning.
  8. Compute derived_days_since_active from the configured reference date.

This is a pure computation stage — no I/O, no side effects.
"""

from __future__ import annotations

from datetime import date, datetime
from typing import List

from src.config import Config
from src.models import CandidateProfile, CareerRole, SkillRecord

# Reference date parsed once at module load (overridden per Config)
_REFERENCE_DATE: date = date(2026, 6, 20)


def set_reference_date(reference_date_str: str) -> None:
    """
    Set the module-level reference date for recency calculations.
    Call once at startup from main.py with config.dataset.reference_date.

    Args:
        reference_date_str: ISO date string, e.g. "2026-06-20".
    """
    global _REFERENCE_DATE
    _REFERENCE_DATE = datetime.strptime(reference_date_str, "%Y-%m-%d").date()


class CandidateNormalizer:
    """
    Stateless normalizer that enriches a CandidateProfile with derived fields.

    Usage:
        normalizer = CandidateNormalizer(config)
        for candidate in candidates:
            normalizer.normalize(candidate)
    """

    def __init__(self, config: Config) -> None:
        self._cfg = config
        self._services_firms = config.services_firms_set
        self._ai_keywords = [kw.lower() for kw in config.jd.ai_title_keywords]
        self._retrieval_set = config.jd.retrieval_skills_set
        self._core_ai_set = config.jd.core_ai_skills_set
        self._supporting_set = config.jd.supporting_skills_set
        self._all_jd_set = config.jd.all_jd_skills_set

    def normalize(self, candidate: CandidateProfile) -> None:
        """
        In-place normalization of a CandidateProfile.
        Mutates candidate by setting all derived_ fields and lookup structures.

        Args:
            candidate: A CandidateProfile freshly parsed by the loader.
        """
        self._tag_career_roles(candidate)
        self._compute_career_aggregates(candidate)
        self._build_skills_lookups(candidate)
        self._compute_yoe_derived(candidate)
        self._compute_recency(candidate)
        self._build_descriptions_text(candidate)

    # -----------------------------------------------------------------------
    # Career role tagging
    # -----------------------------------------------------------------------

    def _tag_career_roles(self, candidate: CandidateProfile) -> None:
        """
        Tag each CareerRole with is_ai_relevant_title based on JD ai_title_keywords.
        """
        for role in candidate.career_history:
            role.is_ai_relevant_title = self._is_ai_title(role.title_lower)

    def _is_ai_title(self, title_lower: str) -> bool:
        """Return True if title contains any AI-relevant keyword."""
        return any(kw in title_lower for kw in self._ai_keywords)

    # -----------------------------------------------------------------------
    # Career aggregates
    # -----------------------------------------------------------------------

    def _compute_career_aggregates(self, candidate: CandidateProfile) -> None:
        """
        Compute:
          - derived_ai_role_months: total months in AI-relevant roles
          - derived_has_product_company: any non-services company in history
          - derived_services_only: all companies are services firms
        """
        ai_months = 0
        has_product = False
        all_services = True

        for role in candidate.career_history:
            if role.is_ai_relevant_title:
                ai_months += role.duration_months

            if not role.is_services_firm:
                has_product = True
                all_services = False
            # If at least one role is NOT services, all_services becomes False
            # We need to track: is every company a services firm?

        # Re-compute all_services correctly
        if candidate.career_history:
            all_services = all(role.is_services_firm for role in candidate.career_history)
        else:
            all_services = False

        candidate.derived_ai_role_months = ai_months
        candidate.derived_has_product_company = has_product
        candidate.derived_services_only = all_services

    # -----------------------------------------------------------------------
    # Skills lookups
    # -----------------------------------------------------------------------

    def _build_skills_lookups(self, candidate: CandidateProfile) -> None:
        """
        Build:
          - skills_by_name: O(1) name → SkillRecord lookup
          - matched_jd_skills: skills in any JD tier
          - matched_retrieval_skills: skills in retrieval tier
          - matched_core_ai_skills: skills in core AI tier
        """
        by_name = {}
        matched_jd = []
        matched_retrieval = []
        matched_core_ai = []

        for skill in candidate.skills:
            name_lower = skill.name_lower
            by_name[name_lower] = skill

            in_retrieval = name_lower in self._retrieval_set
            in_core_ai = name_lower in self._core_ai_set
            in_supporting = name_lower in self._supporting_set

            if in_retrieval:
                matched_retrieval.append(skill)
                matched_jd.append(skill)
            elif in_core_ai:
                matched_core_ai.append(skill)
                matched_jd.append(skill)
            elif in_supporting:
                matched_jd.append(skill)

        candidate.skills_by_name = by_name
        candidate.matched_jd_skills = matched_jd
        candidate.matched_retrieval_skills = matched_retrieval
        candidate.matched_core_ai_skills = matched_core_ai

    # -----------------------------------------------------------------------
    # YoE derived
    # -----------------------------------------------------------------------

    def _compute_yoe_derived(self, candidate: CandidateProfile) -> None:
        """
        Compute derived YoE from oldest career history start date.
        Compute discrepancy vs stated years_of_experience.
        """
        if not candidate.career_history:
            candidate.derived_yoe_from_history = candidate.years_of_experience
            candidate.derived_yoe_discrepancy = 0.0
            return

        oldest_start = min(role.start_date for role in candidate.career_history)
        delta_days = (_REFERENCE_DATE - oldest_start).days
        derived_yoe = max(delta_days / 365.25, 0.0)

        candidate.derived_yoe_from_history = round(derived_yoe, 2)
        candidate.derived_yoe_discrepancy = abs(candidate.years_of_experience - derived_yoe)

    # -----------------------------------------------------------------------
    # Recency
    # -----------------------------------------------------------------------

    def _compute_recency(self, candidate: CandidateProfile) -> None:
        """
        Compute days_since_active from reference date.
        """
        delta = _REFERENCE_DATE - candidate.redrob_signals.last_active_date
        candidate.derived_days_since_active = max(delta.days, 0)

    # -----------------------------------------------------------------------
    # Descriptions text
    # -----------------------------------------------------------------------

    def _build_descriptions_text(self, candidate: CandidateProfile) -> None:
        """
        Concatenate all career role descriptions (lowercased) for bulk scanning.
        Also includes the headline and summary.
        """
        parts = [candidate.headline.lower(), candidate.summary.lower()]
        for role in candidate.career_history:
            parts.append(role.description_lower)
        candidate.all_descriptions_lower = " ".join(parts)
