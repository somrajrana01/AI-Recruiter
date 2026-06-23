"""
parsers.py — Section-level parsers for candidate data.

Each parser converts a validated raw dict section into the corresponding
typed dataclass from models.py. Parsers are responsible for:
  - Type coercion (string dates → datetime.date)
  - Derived field computation on raw values
  - Handling optional / null fields gracefully

Parsers do NOT validate — that is SchemaValidator's job.
Parsers assume input is structurally valid.
"""

from __future__ import annotations

import re
from datetime import date, datetime
from typing import Any, Dict, List, Optional

from src.models import (
    CareerRole,
    CertificationRecord,
    EducationRecord,
    LanguageRecord,
    RedrobSignals,
    SalaryRange,
    SkillRecord,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_PROFICIENCY_WEIGHTS: Dict[str, float] = {
    "beginner": 0.5,
    "intermediate": 2.0,
    "advanced": 3.0,
    "expert": 4.0,
}

_DATE_FMT = "%Y-%m-%d"


# ---------------------------------------------------------------------------
# Date parsing
# ---------------------------------------------------------------------------

def parse_date(value: Optional[str]) -> Optional[date]:
    """
    Parse an ISO date string to datetime.date.

    Args:
        value: Date string in YYYY-MM-DD format, or None.

    Returns:
        datetime.date instance, or None if value is None.

    Raises:
        ValueError: If string is not parseable.
    """
    if value is None:
        return None
    try:
        return datetime.strptime(value, _DATE_FMT).date()
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Cannot parse date '{value}': {exc}") from exc


# ---------------------------------------------------------------------------
# Career history parser
# ---------------------------------------------------------------------------

def parse_career_role(raw_role: Dict[str, Any], services_firms_set: frozenset) -> CareerRole:
    """
    Parse a single career role dict into a CareerRole dataclass.

    Args:
        raw_role:          Raw role dict from JSONL.
        services_firms_set: Frozenset of lowercased services firm names.

    Returns:
        CareerRole instance with derived flags set.
    """
    company = str(raw_role.get("company", ""))
    company_lower = company.lower()
    title = str(raw_role.get("title", ""))
    title_lower = title.lower()
    description = str(raw_role.get("description", ""))

    start_date = parse_date(raw_role.get("start_date"))
    end_date = parse_date(raw_role.get("end_date"))

    # Default start_date to epoch if unparseable (shouldn't happen post-validation)
    if start_date is None:
        start_date = date(1970, 1, 1)

    # Detect if this company is a known services firm
    is_services = any(firm in company_lower for firm in services_firms_set)

    return CareerRole(
        company=company,
        company_lower=company_lower,
        title=title,
        title_lower=title_lower,
        start_date=start_date,
        end_date=end_date,
        duration_months=int(raw_role.get("duration_months", 0)),
        is_current=bool(raw_role.get("is_current", False)),
        industry=str(raw_role.get("industry", "")),
        company_size=str(raw_role.get("company_size", "")),
        description=description,
        description_lower=description.lower(),
        is_services_firm=is_services,
        is_ai_relevant_title=False,  # Set by normalizer using config
    )


def parse_career_history(
    raw_history: List[Dict[str, Any]],
    services_firms_set: frozenset,
) -> List[CareerRole]:
    """
    Parse the full career_history array.

    Args:
        raw_history:       Raw list from JSONL.
        services_firms_set: Set of services firm name substrings.

    Returns:
        List of CareerRole instances.
    """
    roles = []
    for raw_role in raw_history:
        try:
            roles.append(parse_career_role(raw_role, services_firms_set))
        except Exception:
            # If one role fails to parse, skip it (degraded but don't crash)
            pass
    return roles


# ---------------------------------------------------------------------------
# Education parser
# ---------------------------------------------------------------------------

def parse_education(raw_list: List[Dict[str, Any]]) -> List[EducationRecord]:
    """
    Parse the education array.

    Args:
        raw_list: Raw education list from JSONL.

    Returns:
        List of EducationRecord instances.
    """
    records = []
    for raw_edu in raw_list:
        try:
            records.append(EducationRecord(
                institution=str(raw_edu.get("institution", "")),
                degree=str(raw_edu.get("degree", "")),
                field_of_study=str(raw_edu.get("field_of_study", "")),
                start_year=int(raw_edu.get("start_year", 0)),
                end_year=int(raw_edu.get("end_year", 0)),
                grade=raw_edu.get("grade"),  # May be None
                tier=str(raw_edu.get("tier", "unknown")),
            ))
        except Exception:
            pass
    return records


# ---------------------------------------------------------------------------
# Skills parser
# ---------------------------------------------------------------------------

def parse_skill(raw_skill: Dict[str, Any]) -> SkillRecord:
    """
    Parse a single skill dict into a SkillRecord.

    Args:
        raw_skill: Raw skill dict.

    Returns:
        SkillRecord with proficiency_weight set.
    """
    name = str(raw_skill.get("name", ""))
    proficiency = str(raw_skill.get("proficiency", "beginner"))
    endorsements = int(raw_skill.get("endorsements", 0))
    duration_months = int(raw_skill.get("duration_months", 0))

    return SkillRecord(
        name=name,
        name_lower=name.lower(),
        proficiency=proficiency,
        endorsements=endorsements,
        duration_months=duration_months,
        proficiency_weight=_PROFICIENCY_WEIGHTS.get(proficiency, 1.0),
    )


def parse_skills(raw_list: List[Dict[str, Any]]) -> List[SkillRecord]:
    """
    Parse the skills array.

    Args:
        raw_list: Raw skills list from JSONL.

    Returns:
        List of SkillRecord instances.
    """
    skills = []
    for raw_skill in raw_list:
        try:
            skills.append(parse_skill(raw_skill))
        except Exception:
            pass
    return skills


# ---------------------------------------------------------------------------
# Certifications parser
# ---------------------------------------------------------------------------

def parse_certifications(raw_list: List[Dict[str, Any]]) -> List[CertificationRecord]:
    """
    Parse the certifications array.

    Args:
        raw_list: Raw certifications list (may be absent = empty list).

    Returns:
        List of CertificationRecord instances.
    """
    records = []
    for raw_cert in raw_list or []:
        try:
            records.append(CertificationRecord(
                name=str(raw_cert.get("name", "")),
                issuer=str(raw_cert.get("issuer", "")),
                year=int(raw_cert.get("year", 0)),
            ))
        except Exception:
            pass
    return records


# ---------------------------------------------------------------------------
# Languages parser
# ---------------------------------------------------------------------------

def parse_languages(raw_list: List[Dict[str, Any]]) -> List[LanguageRecord]:
    """
    Parse the languages array.

    Args:
        raw_list: Raw languages list (may be absent).

    Returns:
        List of LanguageRecord instances.
    """
    records = []
    for raw_lang in raw_list or []:
        try:
            records.append(LanguageRecord(
                language=str(raw_lang.get("language", "")),
                proficiency=str(raw_lang.get("proficiency", "conversational")),
            ))
        except Exception:
            pass
    return records


# ---------------------------------------------------------------------------
# Redrob signals parser
# ---------------------------------------------------------------------------

def parse_redrob_signals(raw_signals: Dict[str, Any]) -> RedrobSignals:
    """
    Parse the redrob_signals object into a RedrobSignals dataclass.

    Handles:
      - Date strings → datetime.date
      - github_activity_score = -1 → normalised to 0.0
      - offer_acceptance_rate = -1 → normalised to 0.5 (neutral)
      - skill_assessment_scores dict (may be empty)
      - salary range with potential min > max (honeypot signal — preserved as-is)

    Args:
        raw_signals: Raw redrob_signals dict from JSONL.

    Returns:
        RedrobSignals instance with derived normalisations.
    """
    # Parse dates
    signup_date = parse_date(raw_signals.get("signup_date"))
    last_active_date = parse_date(raw_signals.get("last_active_date"))
    if signup_date is None:
        signup_date = date(2020, 1, 1)
    if last_active_date is None:
        last_active_date = date(2020, 1, 1)

    # Salary range
    raw_salary = raw_signals.get("expected_salary_range_inr_lpa", {})
    salary_range = SalaryRange(
        min_lpa=float(raw_salary.get("min", 0.0)),
        max_lpa=float(raw_salary.get("max", 0.0)),
    )

    # Skill assessments: ensure all keys are lowercased strings
    raw_assessments = raw_signals.get("skill_assessment_scores", {})
    assessments: Dict[str, float] = {}
    if isinstance(raw_assessments, dict):
        for k, v in raw_assessments.items():
            try:
                assessments[str(k).lower()] = float(v)
            except (ValueError, TypeError):
                pass

    github_raw = float(raw_signals.get("github_activity_score", -1))
    offer_raw = float(raw_signals.get("offer_acceptance_rate", -1))

    signals = RedrobSignals(
        profile_completeness_score=float(raw_signals.get("profile_completeness_score", 0.0)),
        signup_date=signup_date,
        last_active_date=last_active_date,
        open_to_work_flag=bool(raw_signals.get("open_to_work_flag", False)),
        profile_views_received_30d=int(raw_signals.get("profile_views_received_30d", 0)),
        applications_submitted_30d=int(raw_signals.get("applications_submitted_30d", 0)),
        recruiter_response_rate=float(raw_signals.get("recruiter_response_rate", 0.0)),
        avg_response_time_hours=float(raw_signals.get("avg_response_time_hours", 168.0)),
        skill_assessment_scores=assessments,
        connection_count=int(raw_signals.get("connection_count", 0)),
        endorsements_received=int(raw_signals.get("endorsements_received", 0)),
        notice_period_days=int(raw_signals.get("notice_period_days", 90)),
        expected_salary_range_inr_lpa=salary_range,
        preferred_work_mode=str(raw_signals.get("preferred_work_mode", "flexible")),
        willing_to_relocate=bool(raw_signals.get("willing_to_relocate", False)),
        github_activity_score=github_raw,
        search_appearance_30d=int(raw_signals.get("search_appearance_30d", 0)),
        saved_by_recruiters_30d=int(raw_signals.get("saved_by_recruiters_30d", 0)),
        interview_completion_rate=float(raw_signals.get("interview_completion_rate", 0.5)),
        offer_acceptance_rate=offer_raw,
        verified_email=bool(raw_signals.get("verified_email", False)),
        verified_phone=bool(raw_signals.get("verified_phone", False)),
        linkedin_connected=bool(raw_signals.get("linkedin_connected", False)),
        # Derived normalised values
        github_score_normalised=max(github_raw, 0.0) / 100.0,
        offer_rate_normalised=0.5 if offer_raw < 0 else offer_raw,
    )
    return signals
