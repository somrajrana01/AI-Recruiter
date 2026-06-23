"""
tests/test_ranker.py — Unit tests for CandidateRanker and ReasoningGenerator.

Run with: pytest tests/test_ranker.py -v
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.config import load_config
from src.ranker import CandidateRanker, ReasoningGenerator
from src.scorer import CandidateScorer, ScoreBreakdown, load_weights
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


def _setup(config):
    registry = FeatureRegistry(config)
    for cls in [CareerEvidenceExtractor, SkillsExtractor, ExperienceExtractor,
                BehavioralExtractor, TrustExtractor, AvailabilityExtractor, ConsistencyExtractor]:
        registry.register(cls(config))
    return registry


def _signals(open_to_work=True, notice=30, github=60, last_active="2026-06-10"):
    return {
        "profile_completeness_score": 80.0,
        "signup_date": "2025-01-01",
        "last_active_date": last_active,
        "open_to_work_flag": open_to_work,
        "profile_views_received_30d": 8,
        "applications_submitted_30d": 2,
        "recruiter_response_rate": 0.7,
        "avg_response_time_hours": 15.0,
        "skill_assessment_scores": {"faiss": 82.0},
        "connection_count": 200,
        "endorsements_received": 25,
        "notice_period_days": notice,
        "expected_salary_range_inr_lpa": {"min": 20.0, "max": 40.0},
        "preferred_work_mode": "hybrid",
        "willing_to_relocate": True,
        "github_activity_score": github,
        "search_appearance_30d": 15,
        "saved_by_recruiters_30d": 3,
        "interview_completion_rate": 0.8,
        "offer_acceptance_rate": 0.7,
        "verified_email": True,
        "verified_phone": True,
        "linkedin_connected": True,
    }


def _make_cand(config, cid, title, company, score_override=None):
    set_reference_date("2026-06-20")
    raw_career = [{
        "company": company,
        "title": title,
        "start_date": "2020-01-01",
        "end_date": None,
        "duration_months": 66,
        "is_current": True,
        "industry": "AI/ML",
        "company_size": "51-200",
        "description": "Built vector search and ranking recommendation systems deployed to production.",
    }]
    c = CandidateProfile(
        candidate_id=cid,
        headline=f"{title} at {company}",
        summary="Expert in retrieval systems.",
        location="Pune",
        location_lower="pune",
        country="India",
        country_lower="india",
        years_of_experience=7.0,
        current_title=title,
        current_title_lower=title.lower(),
        current_company=company,
        current_company_lower=company.lower(),
        current_company_size="51-200",
        current_industry="AI/ML",
        career_history=parse_career_history(raw_career, config.services_firms_set),
        education=[],
        skills=parse_skills([
            {"name": "FAISS", "proficiency": "advanced", "endorsements": 10, "duration_months": 36},
        ]),
        certifications=[],
        languages=[],
        redrob_signals=parse_redrob_signals(_signals()),
    )
    CandidateNormalizer(config).normalize(c)
    registry = _setup(config)
    registry.extract_all(c)

    if score_override is not None:
        c.final_score = score_override
    return c


def test_top_100_selected():
    """Ranker selects exactly 100 non-honeypot candidates."""
    config = load_config()
    weights = load_weights()
    scorer = CandidateScorer(config, weights)
    ranker = CandidateRanker(config)

    candidates = []
    for i in range(150):
        cid = f"CAND_{str(i+1).zfill(7)}"
        c = _make_cand(config, cid, "ML Engineer", "Acme")
        candidates.append(c)

    bds = scorer.score_all(candidates)
    scorer.normalize_scores(candidates, bds)
    bd_dict = scorer.get_all_breakdowns()
    ranked = ranker.rank(candidates, bd_dict)

    assert len(ranked) == 100
    for rc in ranked:
        assert not rc.candidate.is_honeypot


def test_honeypots_excluded_from_ranking():
    """Candidates marked is_honeypot never appear in top 100."""
    config = load_config()
    weights = load_weights()
    scorer = CandidateScorer(config, weights)
    ranker = CandidateRanker(config)

    candidates = []
    for i in range(110):
        cid = f"CAND_{str(i+1).zfill(7)}"
        c = _make_cand(config, cid, "ML Engineer", "Acme")
        if i < 10:
            c.is_honeypot = True  # First 10 are honeypots
        candidates.append(c)

    bds = scorer.score_all(candidates)
    scorer.normalize_scores(candidates, bds)
    bd_dict = scorer.get_all_breakdowns()
    ranked = ranker.rank(candidates, bd_dict)

    hp_ids = {f"CAND_{str(i+1).zfill(7)}" for i in range(10)}
    for rc in ranked:
        assert rc.candidate_id not in hp_ids, f"Honeypot {rc.candidate_id} in top 100!"


def test_scores_monotonic_in_submission():
    """Submission CSV scores must be non-increasing by rank."""
    import tempfile, csv
    from pathlib import Path

    config = load_config()
    weights = load_weights()
    scorer = CandidateScorer(config, weights)
    ranker = CandidateRanker(config)

    candidates = []
    for i in range(120):
        cid = f"CAND_{str(i+1).zfill(7)}"
        c = _make_cand(config, cid, "ML Engineer", "Acme")
        candidates.append(c)

    bds = scorer.score_all(candidates)
    scorer.normalize_scores(candidates, bds)
    bd_dict = scorer.get_all_breakdowns()
    ranked = ranker.rank(candidates, bd_dict)

    with tempfile.TemporaryDirectory() as tmp:
        csv_path = ranker.write_submission(ranked, Path(tmp), "test_sub")
        assert csv_path.exists()

        with open(csv_path, "r") as f:
            reader = csv.DictReader(f)
            rows = list(reader)

        assert len(rows) == 100

        scores = [float(r["score"]) for r in rows]
        for i in range(len(scores) - 1):
            assert scores[i] >= scores[i+1], f"Score not monotonic at rank {i+1}"


def test_reasoning_no_hallucination():
    """Reasoning strings must reference actual profile data."""
    config = load_config()
    gen = ReasoningGenerator()
    c = _make_cand(config, "CAND_0000001", "ML Engineer", "Krutrim")
    bd = ScoreBreakdown(
        candidate_id="CAND_0000001",
        primary_strength="built retrieval systems at Krutrim",
        primary_weakness="",
    )
    reasoning = gen.generate(c, bd, rank=1)

    # Must mention actual title or company
    assert "ML Engineer" in reasoning or "Krutrim" in reasoning, (
        f"Reasoning doesn't reference actual profile: '{reasoning}'"
    )
    # Must not be empty
    assert len(reasoning) > 20


def test_rank_1_beats_rank_2():
    """Rank 1 must have score >= rank 2."""
    config = load_config()
    weights = load_weights()
    scorer = CandidateScorer(config, weights)
    ranker = CandidateRanker(config)

    candidates = []
    for i in range(110):
        cid = f"CAND_{str(i+1).zfill(7)}"
        c = _make_cand(config, cid, "ML Engineer", "Acme")
        candidates.append(c)

    bds = scorer.score_all(candidates)
    scorer.normalize_scores(candidates, bds)
    bd_dict = scorer.get_all_breakdowns()
    ranked = ranker.rank(candidates, bd_dict)

    assert ranked[0].score >= ranked[1].score


if __name__ == "__main__":
    test_top_100_selected()
    test_honeypots_excluded_from_ranking()
    test_scores_monotonic_in_submission()
    test_reasoning_no_hallucination()
    test_rank_1_beats_rank_2()
    print("All ranker tests passed.")
