"""
tests/test_parsers.py — Unit tests for individual parsers.

Run with: pytest tests/test_parsers.py -v
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from datetime import date
from src.parsers import (
    parse_date,
    parse_career_role,
    parse_skills,
    parse_redrob_signals,
    parse_education,
)

_SERVICES_FIRMS = frozenset(["tcs", "wipro", "infosys"])


# ---------------------------------------------------------------------------
# Date parser
# ---------------------------------------------------------------------------

def test_parse_date_valid():
    d = parse_date("2022-06-15")
    assert d == date(2022, 6, 15)


def test_parse_date_none():
    assert parse_date(None) is None


def test_parse_date_invalid():
    try:
        parse_date("not-a-date")
        assert False, "Should have raised ValueError"
    except ValueError:
        pass


# ---------------------------------------------------------------------------
# Career role parser
# ---------------------------------------------------------------------------

def test_parse_career_role_services_firm():
    raw = {
        "company": "Wipro Technologies",
        "title": "Software Engineer",
        "start_date": "2020-01-01",
        "end_date": None,
        "duration_months": 30,
        "is_current": True,
        "industry": "IT Services",
        "company_size": "10001+",
        "description": "Built backend systems.",
    }
    role = parse_career_role(raw, _SERVICES_FIRMS)
    assert role.is_services_firm is True
    assert role.is_current is True
    assert role.end_date is None


def test_parse_career_role_product_company():
    raw = {
        "company": "Razorpay",
        "title": "ML Engineer",
        "start_date": "2021-06-01",
        "end_date": "2023-06-01",
        "duration_months": 24,
        "is_current": False,
        "industry": "Fintech",
        "company_size": "1001-5000",
        "description": "Built recommendation system.",
    }
    role = parse_career_role(raw, _SERVICES_FIRMS)
    assert role.is_services_firm is False
    assert role.end_date == date(2023, 6, 1)


# ---------------------------------------------------------------------------
# Skills parser
# ---------------------------------------------------------------------------

def test_parse_skills_proficiency_weights():
    raw_skills = [
        {"name": "FAISS", "proficiency": "expert", "endorsements": 10, "duration_months": 24},
        {"name": "Python", "proficiency": "beginner", "endorsements": 1, "duration_months": 6},
        {"name": "NLP", "proficiency": "advanced", "endorsements": 20, "duration_months": 36},
    ]
    skills = parse_skills(raw_skills)
    assert len(skills) == 3
    assert skills[0].proficiency_weight == 4.0   # expert
    assert skills[1].proficiency_weight == 0.5   # beginner
    assert skills[2].proficiency_weight == 3.0   # advanced
    assert skills[0].name_lower == "faiss"


def test_parse_skills_empty():
    skills = parse_skills([])
    assert skills == []


# ---------------------------------------------------------------------------
# Education parser
# ---------------------------------------------------------------------------

def test_parse_education():
    raw = [
        {
            "institution": "IIT Bombay",
            "degree": "B.Tech",
            "field_of_study": "CSE",
            "start_year": 2015,
            "end_year": 2019,
            "grade": "8.5",
            "tier": "tier_1",
        }
    ]
    edu = parse_education(raw)
    assert len(edu) == 1
    assert edu[0].tier == "tier_1"
    assert edu[0].institution == "IIT Bombay"


# ---------------------------------------------------------------------------
# Redrob signals parser
# ---------------------------------------------------------------------------

def test_parse_signals_github_normalised():
    raw = {
        "profile_completeness_score": 85.0,
        "signup_date": "2025-01-01",
        "last_active_date": "2026-05-01",
        "open_to_work_flag": True,
        "profile_views_received_30d": 10,
        "applications_submitted_30d": 2,
        "recruiter_response_rate": 0.7,
        "avg_response_time_hours": 12.0,
        "skill_assessment_scores": {"nlp": 80.0, "faiss": 90.0},
        "connection_count": 200,
        "endorsements_received": 40,
        "notice_period_days": 30,
        "expected_salary_range_inr_lpa": {"min": 20.0, "max": 40.0},
        "preferred_work_mode": "hybrid",
        "willing_to_relocate": True,
        "github_activity_score": 75.0,
        "search_appearance_30d": 30,
        "saved_by_recruiters_30d": 5,
        "interview_completion_rate": 0.85,
        "offer_acceptance_rate": 0.7,
        "verified_email": True,
        "verified_phone": True,
        "linkedin_connected": True,
    }
    signals = parse_redrob_signals(raw)
    assert signals.github_score_normalised == 0.75
    assert signals.offer_rate_normalised == 0.7
    assert signals.skill_assessment_scores["nlp"] == 80.0


def test_parse_signals_github_minus1():
    """github_activity_score=-1 should normalize to 0."""
    raw = {
        "profile_completeness_score": 50.0,
        "signup_date": "2025-01-01",
        "last_active_date": "2025-06-01",
        "open_to_work_flag": False,
        "profile_views_received_30d": 0,
        "applications_submitted_30d": 0,
        "recruiter_response_rate": 0.3,
        "avg_response_time_hours": 48.0,
        "skill_assessment_scores": {},
        "connection_count": 100,
        "endorsements_received": 5,
        "notice_period_days": 60,
        "expected_salary_range_inr_lpa": {"min": 10.0, "max": 20.0},
        "preferred_work_mode": "remote",
        "willing_to_relocate": False,
        "github_activity_score": -1,
        "search_appearance_30d": 5,
        "saved_by_recruiters_30d": 0,
        "interview_completion_rate": 0.5,
        "offer_acceptance_rate": -1,
        "verified_email": False,
        "verified_phone": False,
        "linkedin_connected": False,
    }
    signals = parse_redrob_signals(raw)
    assert signals.github_score_normalised == 0.0
    assert signals.offer_rate_normalised == 0.5  # -1 → neutral 0.5


def test_parse_signals_salary_inversion():
    raw = {
        "profile_completeness_score": 50.0,
        "signup_date": "2025-01-01",
        "last_active_date": "2025-06-01",
        "open_to_work_flag": False,
        "profile_views_received_30d": 0,
        "applications_submitted_30d": 0,
        "recruiter_response_rate": 0.3,
        "avg_response_time_hours": 48.0,
        "skill_assessment_scores": {},
        "connection_count": 10,
        "endorsements_received": 2,
        "notice_period_days": 60,
        "expected_salary_range_inr_lpa": {"min": 20.0, "max": 10.0},  # Inverted!
        "preferred_work_mode": "remote",
        "willing_to_relocate": False,
        "github_activity_score": -1,
        "search_appearance_30d": 5,
        "saved_by_recruiters_30d": 0,
        "interview_completion_rate": 0.5,
        "offer_acceptance_rate": -1,
        "verified_email": False,
        "verified_phone": False,
        "linkedin_connected": False,
    }
    signals = parse_redrob_signals(raw)
    assert signals.expected_salary_range_inr_lpa.is_inverted is True


if __name__ == "__main__":
    test_parse_date_valid()
    test_parse_date_none()
    test_parse_date_invalid()
    test_parse_career_role_services_firm()
    test_parse_career_role_product_company()
    test_parse_skills_proficiency_weights()
    test_parse_skills_empty()
    test_parse_education()
    test_parse_signals_github_normalised()
    test_parse_signals_github_minus1()
    test_parse_signals_salary_inversion()
    print("All parser tests passed.")
