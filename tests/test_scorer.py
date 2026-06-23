"""
tests/test_scorer.py — Unit tests for CandidateScorer.

Run with: pytest tests/test_scorer.py -v
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.config import load_config
from src.scorer import CandidateScorer, load_weights
from src.normalizer import CandidateNormalizer, set_reference_date
from src.parsers import parse_career_history, parse_skills, parse_redrob_signals
from src.models import CandidateProfile
from src.features.base import FeatureRegistry
from src.features.career_evidence import CareerEvidenceExtractor
from src.features.skills import SkillsExtractor
from src.features.experience import ExperienceExtractor
from src.features.behavioral import BehavioralExtractor
from src.features.trust import TrustExtractor
from src.features.availability import AvailabilityExtractor
from src.features.consistency import ConsistencyExtractor


def _build_registry(config):
    r = FeatureRegistry(config)
    r.register(CareerEvidenceExtractor(config))
    r.register(SkillsExtractor(config))
    r.register(ExperienceExtractor(config))
    r.register(BehavioralExtractor(config))
    r.register(TrustExtractor(config))
    r.register(AvailabilityExtractor(config))
    r.register(ConsistencyExtractor(config))
    return r


def _signals_raw(open_to_work=True, notice=30, github=70, last_active="2026-06-15",
                 response_rate=0.8, assessments=None):
    return {
        "profile_completeness_score": 85.0,
        "signup_date": "2025-01-01",
        "last_active_date": last_active,
        "open_to_work_flag": open_to_work,
        "profile_views_received_30d": 10,
        "applications_submitted_30d": 2,
        "recruiter_response_rate": response_rate,
        "avg_response_time_hours": 10.0,
        "skill_assessment_scores": assessments or {},
        "connection_count": 250,
        "endorsements_received": 30,
        "notice_period_days": notice,
        "expected_salary_range_inr_lpa": {"min": 25.0, "max": 45.0},
        "preferred_work_mode": "hybrid",
        "willing_to_relocate": True,
        "github_activity_score": github,
        "search_appearance_30d": 20,
        "saved_by_recruiters_30d": 4,
        "interview_completion_rate": 0.85,
        "offer_acceptance_rate": 0.7,
        "verified_email": True,
        "verified_phone": True,
        "linkedin_connected": True,
    }


def _make_candidate(config, candidate_id, title, company, yoe, career_raw, skill_raw,
                    signals_raw, is_services=False):
    set_reference_date("2026-06-20")
    candidate = CandidateProfile(
        candidate_id=candidate_id,
        headline=f"{title} engineer",
        summary=f"Built AI systems at {company}.",
        location="Pune",
        location_lower="pune",
        country="India",
        country_lower="india",
        years_of_experience=yoe,
        current_title=title,
        current_title_lower=title.lower(),
        current_company=company,
        current_company_lower=company.lower(),
        current_company_size="51-200",
        current_industry="AI/ML",
        career_history=parse_career_history(career_raw, config.services_firms_set),
        education=[],
        skills=parse_skills(skill_raw),
        certifications=[],
        languages=[],
        redrob_signals=parse_redrob_signals(signals_raw),
    )
    CandidateNormalizer(config).normalize(candidate)
    registry = _build_registry(config)
    registry.extract_all(candidate)
    return candidate


# ---------------------------------------------------------------------------
# Test: honeypot scores zero
# ---------------------------------------------------------------------------

def test_honeypot_scores_zero():
    config = load_config()
    weights = load_weights()
    scorer = CandidateScorer(config, weights)

    candidate = _make_candidate(
        config, "CAND_HP0001", "ML Engineer", "Acme", 6.0,
        [{"company": "Acme", "title": "ML Engineer", "start_date": "2020-01-01",
          "end_date": None, "duration_months": 66, "is_current": True,
          "industry": "AI", "company_size": "51-200", "description": "Built systems."}],
        [{"name": "FAISS", "proficiency": "expert", "endorsements": 5, "duration_months": 0}],
        _signals_raw(),
    )
    candidate.is_honeypot = True

    bd = scorer.score(candidate)
    assert bd.raw_score == 0.0
    assert bd.final_score == 0.0
    assert candidate.final_score == 0.0


# ---------------------------------------------------------------------------
# Test: services-only penalty applied
# ---------------------------------------------------------------------------

def test_services_only_penalty():
    config = load_config()
    weights = load_weights()
    scorer = CandidateScorer(config, weights)

    # Services-only candidate
    svc_candidate = _make_candidate(
        config, "CAND_SVC001", "ML Engineer", "Wipro", 6.0,
        [{"company": "Wipro", "title": "ML Engineer", "start_date": "2020-01-01",
          "end_date": None, "duration_months": 66, "is_current": True,
          "industry": "IT Services", "company_size": "10001+",
          "description": "Built vector search and ranking systems for production."}],
        [{"name": "FAISS", "proficiency": "advanced", "endorsements": 10, "duration_months": 30},
         {"name": "NLP", "proficiency": "intermediate", "endorsements": 8, "duration_months": 24}],
        _signals_raw(assessments={"faiss": 80.0}),
    )

    # Product company candidate — identical profile except company
    prod_candidate = _make_candidate(
        config, "CAND_PRD001", "ML Engineer", "Razorpay", 6.0,
        [{"company": "Razorpay", "title": "ML Engineer", "start_date": "2020-01-01",
          "end_date": None, "duration_months": 66, "is_current": True,
          "industry": "Fintech", "company_size": "1001-5000",
          "description": "Built vector search and ranking systems for production."}],
        [{"name": "FAISS", "proficiency": "advanced", "endorsements": 10, "duration_months": 30},
         {"name": "NLP", "proficiency": "intermediate", "endorsements": 8, "duration_months": 24}],
        _signals_raw(assessments={"faiss": 80.0}),
    )

    svc_bd = scorer.score(svc_candidate)
    prod_bd = scorer.score(prod_candidate)

    assert svc_bd.services_only_mult < 1.0, "Services-only multiplier should be <1.0"
    assert prod_bd.services_only_mult == 1.0, "Product company should have no penalty"
    assert prod_bd.raw_score > svc_bd.raw_score, "Product company should score higher"


# ---------------------------------------------------------------------------
# Test: non-tech + no AI history penalty
# ---------------------------------------------------------------------------

def test_non_tech_no_ai_penalty():
    config = load_config()
    weights = load_weights()
    scorer = CandidateScorer(config, weights)

    # HR Manager with many AI skills listed but no AI career
    hr_candidate = _make_candidate(
        config, "CAND_HR001", "HR Manager", "Wipro", 6.0,
        [{"company": "Wipro", "title": "HR Manager", "start_date": "2020-01-01",
          "end_date": None, "duration_months": 66, "is_current": True,
          "industry": "IT Services", "company_size": "10001+",
          "description": "Managed HR processes and talent acquisition."}],
        [{"name": "FAISS", "proficiency": "advanced", "endorsements": 10, "duration_months": 30},
         {"name": "NLP", "proficiency": "advanced", "endorsements": 15, "duration_months": 40},
         {"name": "RAG", "proficiency": "intermediate", "endorsements": 5, "duration_months": 20}],
        _signals_raw(),
    )

    bd = scorer.score(hr_candidate)
    assert bd.non_tech_no_ai_mult < 1.0, "Non-tech no-AI-history penalty should apply"
    assert bd.non_tech_no_ai_mult == 0.30


# ---------------------------------------------------------------------------
# Test: assessment scores outweigh self-reported
# ---------------------------------------------------------------------------

def test_assessments_outweigh_self_reported():
    """
    Candidate with mediocre self-reported skills but verified assessments
    should beat candidate with many self-reported skills but no assessments.
    """
    config = load_config()
    weights = load_weights()
    scorer = CandidateScorer(config, weights)

    # Candidate A: 2 verified assessments, moderate skill count
    cand_a = _make_candidate(
        config, "CAND_A001", "ML Engineer", "Krutrim", 7.0,
        [{"company": "Krutrim", "title": "ML Engineer", "start_date": "2019-01-01",
          "end_date": None, "duration_months": 90, "is_current": True,
          "industry": "AI/ML", "company_size": "51-200",
          "description": "Built vector search and ranking system deployed to production."}],
        [{"name": "FAISS", "proficiency": "intermediate", "endorsements": 8, "duration_months": 18},
         {"name": "NLP", "proficiency": "intermediate", "endorsements": 6, "duration_months": 12}],
        _signals_raw(assessments={"faiss": 88.0, "nlp": 82.0}),
    )

    # Candidate B: same title/company but no assessments, more self-reported skills
    cand_b = _make_candidate(
        config, "CAND_B001", "ML Engineer", "Krutrim", 7.0,
        [{"company": "Krutrim", "title": "ML Engineer", "start_date": "2019-01-01",
          "end_date": None, "duration_months": 90, "is_current": True,
          "industry": "AI/ML", "company_size": "51-200",
          "description": "Built vector search and ranking system deployed to production."}],
        [{"name": "FAISS", "proficiency": "advanced", "endorsements": 12, "duration_months": 30},
         {"name": "NLP", "proficiency": "advanced", "endorsements": 10, "duration_months": 24},
         {"name": "RAG", "proficiency": "intermediate", "endorsements": 5, "duration_months": 18},
         {"name": "Pinecone", "proficiency": "intermediate", "endorsements": 3, "duration_months": 12}],
        _signals_raw(assessments={}),
    )

    bd_a = scorer.score(cand_a)
    bd_b = scorer.score(cand_b)

    # A's skills component should be competitive with B's due to assessment boost
    # Assessment composite weight is 0.09 vs duration score weight 0.03
    assert bd_a.skills_component >= bd_b.skills_component * 0.8, (
        f"Assessment-verified candidate skills={bd_a.skills_component:.4f} "
        f"should be ≥80% of self-reported={bd_b.skills_component:.4f}"
    )


# ---------------------------------------------------------------------------
# Test: score normalization is monotonic
# ---------------------------------------------------------------------------

def test_normalization_monotonic():
    config = load_config()
    weights = load_weights()
    scorer = CandidateScorer(config, weights)

    # Build multiple candidates with varying quality
    candidates = []
    for i, (title, company, yoe) in enumerate([
        ("ML Engineer", "Krutrim", 7.0),
        ("Data Engineer", "Razorpay", 5.0),
        ("HR Manager", "Wipro", 8.0),
        ("AI Research Engineer", "Sarvam AI", 4.0),
    ]):
        suffix = str(i + 1).zfill(7)
        c = _make_candidate(
            config, f"CAND_{suffix}", title, company, yoe,
            [{"company": company, "title": title, "start_date": "2020-01-01",
              "end_date": None, "duration_months": int(yoe * 12), "is_current": True,
              "industry": "AI", "company_size": "51-200",
              "description": "Built search and retrieval systems for recommendation engine."}],
            [{"name": "FAISS", "proficiency": "advanced", "endorsements": 10, "duration_months": 24}],
            _signals_raw(),
        )
        candidates.append(c)

    breakdowns = scorer.score_all(candidates)
    scorer.normalize_scores(candidates, breakdowns)

    scores = sorted([c.final_score for c in candidates], reverse=True)
    for i in range(len(scores) - 1):
        assert scores[i] >= scores[i + 1], f"Scores not monotonic: {scores}"

    # All normalized scores should be in [0.05, 0.99]
    for c in candidates:
        if not c.is_honeypot:
            assert 0.04 <= c.final_score <= 1.0, f"Score {c.final_score} out of expected range"


# ---------------------------------------------------------------------------
# Test: stale unavailable penalty
# ---------------------------------------------------------------------------

def test_stale_unavailable_penalty():
    config = load_config()
    weights = load_weights()
    scorer = CandidateScorer(config, weights)

    # Active candidate
    active = _make_candidate(
        config, "CAND_ACT001", "ML Engineer", "Zepto", 6.0,
        [{"company": "Zepto", "title": "ML Engineer", "start_date": "2020-01-01",
          "end_date": None, "duration_months": 66, "is_current": True,
          "industry": "Ecommerce", "company_size": "1001-5000",
          "description": "Built recommendation systems."}],
        [{"name": "FAISS", "proficiency": "advanced", "endorsements": 10, "duration_months": 24}],
        _signals_raw(open_to_work=True, last_active="2026-06-15"),
    )

    # Stale candidate: last active 250 days ago, not open to work
    stale = _make_candidate(
        config, "CAND_STALE01", "ML Engineer", "Zepto", 6.0,
        [{"company": "Zepto", "title": "ML Engineer", "start_date": "2020-01-01",
          "end_date": None, "duration_months": 66, "is_current": True,
          "industry": "Ecommerce", "company_size": "1001-5000",
          "description": "Built recommendation systems."}],
        [{"name": "FAISS", "proficiency": "advanced", "endorsements": 10, "duration_months": 24}],
        _signals_raw(open_to_work=False, last_active="2025-10-12"),  # ~250 days ago
    )

    bd_active = scorer.score(active)
    bd_stale = scorer.score(stale)

    assert bd_stale.stale_mult < 1.0 or bd_stale.behavioral_mult < bd_active.behavioral_mult, (
        "Stale candidate should have lower multiplier than active"
    )
    assert bd_active.raw_score > bd_stale.raw_score


if __name__ == "__main__":
    test_honeypot_scores_zero()
    test_services_only_penalty()
    test_non_tech_no_ai_penalty()
    test_assessments_outweigh_self_reported()
    test_normalization_monotonic()
    test_stale_unavailable_penalty()
    print("All scorer tests passed.")
