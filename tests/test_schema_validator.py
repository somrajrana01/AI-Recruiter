"""
tests/test_schema_validator.py — Unit tests for SchemaValidator.

Run with: pytest tests/test_schema_validator.py -v
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.schema_validator import SchemaValidator

validator = SchemaValidator()

_VALID_CANDIDATE = {
    "candidate_id": "CAND_0000001",
    "profile": {
        "anonymized_name": "Test User",
        "headline": "ML Engineer",
        "summary": "A good engineer",
        "location": "Pune",
        "country": "India",
        "years_of_experience": 6.0,
        "current_title": "ML Engineer",
        "current_company": "Acme AI",
        "current_company_size": "51-200",
        "current_industry": "AI/ML",
    },
    "career_history": [
        {
            "company": "Acme AI",
            "title": "ML Engineer",
            "start_date": "2020-01-01",
            "end_date": None,
            "duration_months": 54,
            "is_current": True,
            "industry": "AI/ML",
            "company_size": "51-200",
            "description": "Built vector search systems.",
        }
    ],
    "education": [
        {
            "institution": "IIT Bombay",
            "degree": "B.Tech",
            "field_of_study": "Computer Science",
            "start_year": 2015,
            "end_year": 2019,
            "grade": "8.5",
            "tier": "tier_1",
        }
    ],
    "skills": [
        {"name": "FAISS", "proficiency": "advanced", "endorsements": 10, "duration_months": 24},
        {"name": "Python", "proficiency": "expert", "endorsements": 50, "duration_months": 72},
    ],
    "redrob_signals": {
        "profile_completeness_score": 90.0,
        "signup_date": "2025-01-01",
        "last_active_date": "2026-06-01",
        "open_to_work_flag": True,
        "profile_views_received_30d": 15,
        "applications_submitted_30d": 2,
        "recruiter_response_rate": 0.8,
        "avg_response_time_hours": 12.0,
        "skill_assessment_scores": {"FAISS": 85.0},
        "connection_count": 300,
        "endorsements_received": 60,
        "notice_period_days": 30,
        "expected_salary_range_inr_lpa": {"min": 30.0, "max": 50.0},
        "preferred_work_mode": "hybrid",
        "willing_to_relocate": True,
        "github_activity_score": 75.0,
        "search_appearance_30d": 50,
        "saved_by_recruiters_30d": 5,
        "interview_completion_rate": 0.9,
        "offer_acceptance_rate": 0.8,
        "verified_email": True,
        "verified_phone": True,
        "linkedin_connected": True,
    },
}


def test_valid_candidate_passes():
    result = validator.validate(_VALID_CANDIDATE, line_number=1)
    assert result.is_valid, f"Expected valid, got errors: {result.errors}"
    assert result.candidate_id == "CAND_0000001"


def test_missing_top_level_field():
    bad = {k: v for k, v in _VALID_CANDIDATE.items() if k != "career_history"}
    result = validator.validate(bad, line_number=2)
    assert not result.is_valid
    assert any("career_history" in e for e in result.errors)


def test_invalid_candidate_id_format():
    bad = dict(_VALID_CANDIDATE)
    bad["candidate_id"] = "CAND_123"  # Too short
    result = validator.validate(bad, line_number=3)
    assert not result.is_valid
    assert any("candidate_id" in e for e in result.errors)


def test_invalid_proficiency():
    import copy
    bad = copy.deepcopy(_VALID_CANDIDATE)
    bad["skills"][0]["proficiency"] = "godlike"
    result = validator.validate(bad, line_number=4)
    assert not result.is_valid
    assert any("proficiency" in e for e in result.errors)


def test_invalid_yoe_range():
    import copy
    bad = copy.deepcopy(_VALID_CANDIDATE)
    bad["profile"]["years_of_experience"] = 60.0  # > max 50
    result = validator.validate(bad, line_number=5)
    assert not result.is_valid


def test_invalid_work_mode():
    import copy
    bad = copy.deepcopy(_VALID_CANDIDATE)
    bad["redrob_signals"]["preferred_work_mode"] = "moon"
    result = validator.validate(bad, line_number=6)
    assert not result.is_valid


def test_invalid_github_score():
    import copy
    bad = copy.deepcopy(_VALID_CANDIDATE)
    bad["redrob_signals"]["github_activity_score"] = 200.0  # > 100
    result = validator.validate(bad, line_number=7)
    assert not result.is_valid


def test_not_a_dict():
    result = validator.validate("just a string", line_number=8)
    assert not result.is_valid
    assert result.candidate_id is None


if __name__ == "__main__":
    test_valid_candidate_passes()
    test_missing_top_level_field()
    test_invalid_candidate_id_format()
    test_invalid_proficiency()
    test_invalid_yoe_range()
    test_invalid_work_mode()
    test_invalid_github_score()
    test_not_a_dict()
    print("All schema validator tests passed.")
