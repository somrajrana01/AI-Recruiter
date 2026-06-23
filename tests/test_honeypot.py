"""
tests/test_honeypot.py — Unit tests for HoneypotDetector.

Run with: pytest tests/test_honeypot.py -v
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.config import load_config
from src.honeypot import HoneypotDetector
from src.models import CandidateProfile, SalaryRange, RedrobSignals, SkillRecord
from src.parsers import parse_redrob_signals
from datetime import date


def _minimal_signals():
    return parse_redrob_signals({
        "profile_completeness_score": 70.0,
        "signup_date": "2025-01-01",
        "last_active_date": "2026-05-01",
        "open_to_work_flag": True,
        "profile_views_received_30d": 5,
        "applications_submitted_30d": 1,
        "recruiter_response_rate": 0.5,
        "avg_response_time_hours": 24.0,
        "skill_assessment_scores": {},
        "connection_count": 100,
        "endorsements_received": 10,
        "notice_period_days": 30,
        "expected_salary_range_inr_lpa": {"min": 20.0, "max": 40.0},
        "preferred_work_mode": "hybrid",
        "willing_to_relocate": True,
        "github_activity_score": 50.0,
        "search_appearance_30d": 10,
        "saved_by_recruiters_30d": 2,
        "interview_completion_rate": 0.8,
        "offer_acceptance_rate": 0.7,
        "verified_email": True,
        "verified_phone": True,
        "linkedin_connected": True,
    })


def _make_candidate(cid, yoe, skills, signals=None):
    return CandidateProfile(
        candidate_id=cid,
        headline="Test",
        summary="Test",
        location="Pune",
        location_lower="pune",
        country="India",
        country_lower="india",
        years_of_experience=yoe,
        current_title="ML Engineer",
        current_title_lower="ml engineer",
        current_company="Acme",
        current_company_lower="acme",
        current_company_size="51-200",
        current_industry="AI",
        career_history=[],
        education=[],
        skills=skills,
        certifications=[],
        languages=[],
        redrob_signals=signals or _minimal_signals(),
        derived_yoe_from_history=yoe,
        derived_yoe_discrepancy=0.0,
    )


def test_clean_candidate_not_honeypot():
    config = load_config()
    detector = HoneypotDetector(config)
    skills = [
        SkillRecord("FAISS", "faiss", "advanced", 10, 24, 3.0),
    ]
    candidate = _make_candidate("CAND_T001", 6.0, skills)
    detector.detect(candidate)
    assert not candidate.is_honeypot
    assert candidate.honeypot_flag_score < config.honeypot.exclusion_threshold


def test_expert_zero_duration_flagged():
    config = load_config()
    detector = HoneypotDetector(config)
    skills = [
        SkillRecord("FAISS", "faiss", "expert", 10, 0, 4.0),  # expert + 0 months
    ]
    candidate = _make_candidate("CAND_T002", 5.0, skills)
    detector.detect(candidate)
    # expert_zero_duration_flag_score = 3.0, threshold = 2.0 → should be honeypot
    assert candidate.is_honeypot
    assert "Expert-proficiency" in candidate.honeypot_reasons[0]


def test_yoe_discrepancy_flagged():
    config = load_config()
    detector = HoneypotDetector(config)
    candidate = _make_candidate("CAND_T003", 15.0, [])
    candidate.derived_yoe_from_history = 5.0
    candidate.derived_yoe_discrepancy = 10.0   # 10 year discrepancy
    detector.detect(candidate)
    assert candidate.is_honeypot
    assert any("YoE discrepancy" in r for r in candidate.honeypot_reasons)


def test_salary_inversion_alone_not_enough():
    """Salary inversion alone scores 1.0, threshold is 2.0 — should NOT be honeypot alone."""
    config = load_config()
    detector = HoneypotDetector(config)
    signals = _minimal_signals()
    # Manually set salary inversion
    from src.models import SalaryRange
    signals.expected_salary_range_inr_lpa = SalaryRange(min_lpa=25.0, max_lpa=10.0)
    candidate = _make_candidate("CAND_T004", 6.0, [], signals)
    detector.detect(candidate)
    # Score should be 1.0, below threshold of 2.0
    assert not candidate.is_honeypot
    assert candidate.honeypot_flag_score < config.honeypot.exclusion_threshold


def test_salary_inversion_plus_endorsements_flagged():
    """Salary inversion (1.0) + endorsements anomaly (1.0) = 2.0 → honeypot."""
    config = load_config()
    detector = HoneypotDetector(config)

    signals = _minimal_signals()
    signals.expected_salary_range_inr_lpa = SalaryRange(min_lpa=25.0, max_lpa=10.0)
    signals.connection_count = 5  # Very low connections

    skills = [
        SkillRecord("Python", "python", "intermediate", 100, 24, 2.0),  # 100 endorsements, 5 connections
    ]
    candidate = _make_candidate("CAND_T005", 6.0, skills, signals)
    detector.detect(candidate)
    assert candidate.honeypot_flag_score >= config.honeypot.exclusion_threshold


if __name__ == "__main__":
    test_clean_candidate_not_honeypot()
    test_expert_zero_duration_flagged()
    test_yoe_discrepancy_flagged()
    test_salary_inversion_alone_not_enough()
    test_salary_inversion_plus_endorsements_flagged()
    print("All honeypot tests passed.")
