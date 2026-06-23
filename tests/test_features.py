"""
tests/test_features.py — Unit tests for feature extractors.

Run with: pytest tests/test_features.py -v
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.config import load_config
from src.features.career_evidence import CareerEvidenceExtractor
from src.features.skills import SkillsExtractor
from src.features.experience import ExperienceExtractor
from src.features.behavioral import BehavioralExtractor
from src.features.availability import AvailabilityExtractor
from src.models import CandidateProfile, SkillRecord
from src.parsers import parse_redrob_signals
from src.normalizer import CandidateNormalizer, set_reference_date


def _signals():
    return parse_redrob_signals({
        "profile_completeness_score": 85.0,
        "signup_date": "2025-01-01",
        "last_active_date": "2026-06-15",
        "open_to_work_flag": True,
        "profile_views_received_30d": 10,
        "applications_submitted_30d": 2,
        "recruiter_response_rate": 0.8,
        "avg_response_time_hours": 10.0,
        "skill_assessment_scores": {"faiss": 85.0, "nlp": 75.0},
        "connection_count": 300,
        "endorsements_received": 40,
        "notice_period_days": 30,
        "expected_salary_range_inr_lpa": {"min": 25.0, "max": 45.0},
        "preferred_work_mode": "hybrid",
        "willing_to_relocate": True,
        "github_activity_score": 70.0,
        "search_appearance_30d": 25,
        "saved_by_recruiters_30d": 4,
        "interview_completion_rate": 0.9,
        "offer_acceptance_rate": 0.8,
        "verified_email": True,
        "verified_phone": True,
        "linkedin_connected": True,
    })


def _make_strong_candidate(config):
    """An ideal AI engineer candidate."""
    set_reference_date("2026-06-20")

    from src.parsers import parse_career_history, parse_skills
    career_raw = [
        {
            "company": "Krutrim",
            "title": "ML Engineer",
            "start_date": "2021-01-01",
            "end_date": None,
            "duration_months": 66,
            "is_current": True,
            "industry": "AI/ML",
            "company_size": "51-200",
            "description": "Built vector search and ranking systems. Deployed embedding retrieval to production serving 1M users. Designed hybrid search with BM25 and dense embeddings.",
        }
    ]
    candidate = CandidateProfile(
        candidate_id="CAND_STRONG",
        headline="ML Engineer | Retrieval Systems",
        summary="Built production vector search and ranking systems.",
        location="Pune, Maharashtra",
        location_lower="pune, maharashtra",
        country="India",
        country_lower="india",
        years_of_experience=7.0,
        current_title="ML Engineer",
        current_title_lower="ml engineer",
        current_company="Krutrim",
        current_company_lower="krutrim",
        current_company_size="51-200",
        current_industry="AI/ML",
        career_history=parse_career_history(career_raw, config.services_firms_set),
        education=[],
        skills=parse_skills([
            {"name": "FAISS", "proficiency": "advanced", "endorsements": 15, "duration_months": 36},
            {"name": "RAG", "proficiency": "advanced", "endorsements": 12, "duration_months": 24},
            {"name": "NLP", "proficiency": "intermediate", "endorsements": 20, "duration_months": 30},
            {"name": "Python", "proficiency": "expert", "endorsements": 60, "duration_months": 84},
        ]),
        certifications=[],
        languages=[],
        redrob_signals=_signals(),
    )
    CandidateNormalizer(config).normalize(candidate)
    return candidate


def test_career_evidence_strong_candidate():
    config = load_config()
    extractor = CareerEvidenceExtractor(config)
    candidate = _make_strong_candidate(config)
    extractor.extract(candidate)

    # Strong retrieval domain evidence
    assert candidate.features["f1_retrieval_domain_evidence"] >= 0.5
    # Has product company (Krutrim is not services)
    assert candidate.features["f2_has_product_company"] == 1.0
    # AI role months should be high
    assert candidate.features["f3_ai_role_months"] >= 0.8
    # Not services only
    assert candidate.features["f4_services_only_penalty"] == 0.0
    # Title tier: ML Engineer = tier_a = 1.0
    assert candidate.features["f5_title_tier"] == 1.0


def test_skills_strong_candidate():
    config = load_config()
    extractor = SkillsExtractor(config)
    candidate = _make_strong_candidate(config)
    extractor.extract(candidate)

    # Assessment composite (FAISS and NLP assessments present)
    assert candidate.features["f9_assessment_composite"] > 0.4
    # Retrieval skill depth (FAISS + RAG, both advanced with >6 months)
    assert candidate.features["f10_retrieval_skill_depth"] > 0.5


def test_experience_yoe_fit():
    config = load_config()
    extractor = ExperienceExtractor(config)
    candidate = _make_strong_candidate(config)
    extractor.extract(candidate)

    # 7 years is in the 5-9 range, should get high score
    score = candidate.features["f12_yoe_fit"]
    assert score >= 0.7, f"Expected >=0.7 for 7yr YoE, got {score}"


def test_behavioral_availability():
    config = load_config()
    extractor = BehavioralExtractor(config)
    candidate = _make_strong_candidate(config)
    # last_active 2026-06-15, reference 2026-06-20 → 5 days → recency=1.0
    # open_to_work = True
    extractor.extract(candidate)

    score = candidate.features["f15_availability"]
    assert score >= 0.9, f"Expected high availability, got {score}"


def test_geography_pune():
    config = load_config()
    extractor = AvailabilityExtractor(config)
    candidate = _make_strong_candidate(config)
    extractor.extract(candidate)

    # Pune is preferred city
    geo = candidate.features["f20_geography_fit"]
    assert geo == 1.0, f"Expected 1.0 for Pune, got {geo}"


def test_features_all_in_range():
    """All feature values should be in [0, 1]."""
    from src.features.base import FeatureRegistry
    from src.features.trust import TrustExtractor
    from src.features.consistency import ConsistencyExtractor

    config = load_config()
    registry = FeatureRegistry(config)
    registry.register(CareerEvidenceExtractor(config))
    registry.register(SkillsExtractor(config))
    registry.register(ExperienceExtractor(config))
    registry.register(BehavioralExtractor(config))
    registry.register(TrustExtractor(config))
    registry.register(AvailabilityExtractor(config))
    registry.register(ConsistencyExtractor(config))

    candidate = _make_strong_candidate(config)
    registry.extract_all(candidate)

    for k, v in candidate.features.items():
        assert 0.0 <= v <= 1.0, f"Feature {k} = {v} out of [0,1]"


if __name__ == "__main__":
    test_career_evidence_strong_candidate()
    test_skills_strong_candidate()
    test_experience_yoe_fit()
    test_behavioral_availability()
    test_geography_pune()
    test_features_all_in_range()
    print("All feature tests passed.")
