"""
tests/test_normalizer.py — Unit tests for CandidateNormalizer.

Run with: pytest tests/test_normalizer.py -v
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from datetime import date

from src.config import load_config
from src.normalizer import CandidateNormalizer, set_reference_date
from src.parsers import (
    parse_career_history,
    parse_education,
    parse_redrob_signals,
    parse_skills,
)
from src.models import CandidateProfile


def _make_candidate(config, overrides=None):
    """Helper to build a minimal CandidateProfile for testing."""
    set_reference_date("2026-06-20")

    career_raw = [
        {
            "company": "Razorpay",
            "title": "ML Engineer",
            "start_date": "2021-01-01",
            "end_date": None,
            "duration_months": 66,
            "is_current": True,
            "industry": "Fintech",
            "company_size": "1001-5000",
            "description": "Built vector search and ranking systems for recommendation engine deployed to millions of users.",
        },
        {
            "company": "Wipro",
            "title": "Software Engineer",
            "start_date": "2019-01-01",
            "end_date": "2020-12-31",
            "duration_months": 24,
            "is_current": False,
            "industry": "IT Services",
            "company_size": "10001+",
            "description": "General backend work.",
        },
    ]
    signals_raw = {
        "profile_completeness_score": 80.0,
        "signup_date": "2025-01-01",
        "last_active_date": "2026-06-10",
        "open_to_work_flag": True,
        "profile_views_received_30d": 10,
        "applications_submitted_30d": 2,
        "recruiter_response_rate": 0.7,
        "avg_response_time_hours": 20.0,
        "skill_assessment_scores": {"faiss": 85.0},
        "connection_count": 250,
        "endorsements_received": 30,
        "notice_period_days": 30,
        "expected_salary_range_inr_lpa": {"min": 25.0, "max": 45.0},
        "preferred_work_mode": "hybrid",
        "willing_to_relocate": True,
        "github_activity_score": 60.0,
        "search_appearance_30d": 20,
        "saved_by_recruiters_30d": 3,
        "interview_completion_rate": 0.85,
        "offer_acceptance_rate": 0.7,
        "verified_email": True,
        "verified_phone": True,
        "linkedin_connected": True,
    }

    candidate = CandidateProfile(
        candidate_id="CAND_TEST001",
        headline="ML Engineer | Search & Ranking",
        summary="Built vector search for production systems.",
        location="Pune",
        location_lower="pune",
        country="India",
        country_lower="india",
        years_of_experience=5.5,
        current_title="ML Engineer",
        current_title_lower="ml engineer",
        current_company="Razorpay",
        current_company_lower="razorpay",
        current_company_size="1001-5000",
        current_industry="Fintech",
        career_history=parse_career_history(career_raw, config.services_firms_set),
        education=parse_education([]),
        skills=parse_skills([
            {"name": "FAISS", "proficiency": "advanced", "endorsements": 15, "duration_months": 30},
            {"name": "NLP", "proficiency": "intermediate", "endorsements": 10, "duration_months": 20},
            {"name": "Python", "proficiency": "expert", "endorsements": 50, "duration_months": 72},
        ]),
        certifications=[],
        languages=[],
        redrob_signals=parse_redrob_signals(signals_raw),
    )

    if overrides:
        for k, v in overrides.items():
            setattr(candidate, k, v)

    return candidate


def test_has_product_company():
    config = load_config()
    normalizer = CandidateNormalizer(config)
    candidate = _make_candidate(config)
    normalizer.normalize(candidate)
    # Razorpay is not a services firm
    assert candidate.derived_has_product_company is True
    assert candidate.derived_services_only is False


def test_services_only_detection():
    config = load_config()
    normalizer = CandidateNormalizer(config)

    # Build a candidate with only TCS
    career_raw = [
        {
            "company": "TCS",
            "title": "Software Engineer",
            "start_date": "2019-01-01",
            "end_date": None,
            "duration_months": 90,
            "is_current": True,
            "industry": "IT Services",
            "company_size": "10001+",
            "description": "Backend work.",
        }
    ]
    signals_raw = {
        "profile_completeness_score": 60.0,
        "signup_date": "2025-01-01",
        "last_active_date": "2026-01-01",
        "open_to_work_flag": True,
        "profile_views_received_30d": 5,
        "applications_submitted_30d": 1,
        "recruiter_response_rate": 0.4,
        "avg_response_time_hours": 48.0,
        "skill_assessment_scores": {},
        "connection_count": 100,
        "endorsements_received": 10,
        "notice_period_days": 60,
        "expected_salary_range_inr_lpa": {"min": 15.0, "max": 25.0},
        "preferred_work_mode": "hybrid",
        "willing_to_relocate": False,
        "github_activity_score": -1,
        "search_appearance_30d": 10,
        "saved_by_recruiters_30d": 1,
        "interview_completion_rate": 0.6,
        "offer_acceptance_rate": -1,
        "verified_email": True,
        "verified_phone": False,
        "linkedin_connected": False,
    }
    from src.parsers import parse_career_history, parse_redrob_signals
    candidate = CandidateProfile(
        candidate_id="CAND_TEST002",
        headline="Software Engineer",
        summary="Backend dev.",
        location="Chennai",
        location_lower="chennai",
        country="India",
        country_lower="india",
        years_of_experience=7.5,
        current_title="Software Engineer",
        current_title_lower="software engineer",
        current_company="TCS",
        current_company_lower="tcs",
        current_company_size="10001+",
        current_industry="IT Services",
        career_history=parse_career_history(career_raw, config.services_firms_set),
        education=[],
        skills=[],
        certifications=[],
        languages=[],
        redrob_signals=parse_redrob_signals(signals_raw),
    )
    normalizer.normalize(candidate)
    assert candidate.derived_services_only is True
    assert candidate.derived_has_product_company is False


def test_ai_role_months():
    config = load_config()
    normalizer = CandidateNormalizer(config)
    candidate = _make_candidate(config)
    normalizer.normalize(candidate)
    # ML Engineer for 66 months should count
    assert candidate.derived_ai_role_months >= 60


def test_skill_lookups():
    config = load_config()
    normalizer = CandidateNormalizer(config)
    candidate = _make_candidate(config)
    normalizer.normalize(candidate)

    # faiss is in retrieval_skills
    assert "faiss" in candidate.skills_by_name
    assert len(candidate.matched_retrieval_skills) >= 1
    assert any(s.name_lower == "faiss" for s in candidate.matched_retrieval_skills)


def test_recency():
    config = load_config()
    set_reference_date("2026-06-20")
    normalizer = CandidateNormalizer(config)
    candidate = _make_candidate(config)
    normalizer.normalize(candidate)
    # last_active = 2026-06-10, reference = 2026-06-20 → 10 days
    assert candidate.derived_days_since_active == 10


def test_descriptions_text():
    config = load_config()
    normalizer = CandidateNormalizer(config)
    candidate = _make_candidate(config)
    normalizer.normalize(candidate)
    assert "vector search" in candidate.all_descriptions_lower
    assert "ranking" in candidate.all_descriptions_lower


if __name__ == "__main__":
    test_has_product_company()
    test_services_only_detection()
    test_ai_role_months()
    test_skill_lookups()
    test_recency()
    test_descriptions_text()
    print("All normalizer tests passed.")
