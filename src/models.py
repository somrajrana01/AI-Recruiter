"""
models.py — Typed data models (dataclasses) for the ranking pipeline.

These are the canonical in-memory representations of each candidate
after parsing and normalization. All downstream stages (feature
engineering, scoring, ranking) operate on these models.

Design decisions:
  - Pure dataclasses with no external dependencies (no Pydantic).
  - Optional fields use None, never empty strings, to distinguish
    "field was absent" from "field was present but empty".
  - Dates are stored as datetime.date objects for arithmetic.
  - Derived/computed fields are prefixed with derived_.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Dict, List, Optional


# ---------------------------------------------------------------------------
# Sub-models
# ---------------------------------------------------------------------------

@dataclass
class SkillRecord:
    """A single skill entry from the candidate's skills array."""
    name: str                       # Original casing preserved
    name_lower: str                 # Lowercased for matching
    proficiency: str                # beginner | intermediate | advanced | expert
    endorsements: int               # Number of endorsements
    duration_months: int            # Months of usage (0 = not specified)

    # Derived proficiency weight (set during normalization)
    proficiency_weight: float = 0.0


@dataclass
class CareerRole:
    """A single role in the candidate's career history."""
    company: str
    company_lower: str              # Lowercased for matching
    title: str
    title_lower: str                # Lowercased for matching
    start_date: date
    end_date: Optional[date]        # None if is_current=True
    duration_months: int
    is_current: bool
    industry: str
    company_size: str
    description: str
    description_lower: str          # Lowercased for text scanning

    # Derived flags (set during normalization)
    is_services_firm: bool = False
    is_ai_relevant_title: bool = False


@dataclass
class EducationRecord:
    """A single education entry."""
    institution: str
    degree: str
    field_of_study: str
    start_year: int
    end_year: int
    grade: Optional[str]
    tier: str                       # tier_1 | tier_2 | tier_3 | tier_4 | unknown


@dataclass
class CertificationRecord:
    """A certification entry."""
    name: str
    issuer: str
    year: int


@dataclass
class LanguageRecord:
    """A language proficiency entry."""
    language: str
    proficiency: str                # basic | conversational | professional | native


@dataclass
class SalaryRange:
    """Expected salary range in INR LPA."""
    min_lpa: float
    max_lpa: float

    @property
    def is_inverted(self) -> bool:
        """True if min > max — a honeypot signal."""
        return self.min_lpa > self.max_lpa


@dataclass
class RedrobSignals:
    """
    All 23 Redrob behavioral signals, parsed and typed.
    Signal names match the JSON schema exactly.
    """
    profile_completeness_score: float
    signup_date: date
    last_active_date: date
    open_to_work_flag: bool
    profile_views_received_30d: int
    applications_submitted_30d: int
    recruiter_response_rate: float
    avg_response_time_hours: float
    skill_assessment_scores: Dict[str, float]   # skill_name → score 0–100
    connection_count: int
    endorsements_received: int
    notice_period_days: int
    expected_salary_range_inr_lpa: SalaryRange
    preferred_work_mode: str                    # remote | hybrid | onsite | flexible
    willing_to_relocate: bool
    github_activity_score: float                # -1 if no GitHub linked
    search_appearance_30d: int
    saved_by_recruiters_30d: int
    interview_completion_rate: float
    offer_acceptance_rate: float                # -1 if no offer history
    verified_email: bool
    verified_phone: bool
    linkedin_connected: bool

    # Derived / normalised signals
    github_score_normalised: float = 0.0        # github_activity_score, -1 → 0
    offer_rate_normalised: float = 0.5          # offer_acceptance_rate, -1 → 0.5


# ---------------------------------------------------------------------------
# Core Candidate Model
# ---------------------------------------------------------------------------

@dataclass
class CandidateProfile:
    """
    Normalized in-memory representation of a candidate.

    This is the primary data structure passed between pipeline stages.
    All field names match the JSON schema keys for traceability.
    """

    # --- Identity ---
    candidate_id: str

    # --- Profile ---
    headline: str
    summary: str
    location: str
    location_lower: str
    country: str
    country_lower: str
    years_of_experience: float
    current_title: str
    current_title_lower: str
    current_company: str
    current_company_lower: str
    current_company_size: str
    current_industry: str

    # --- Structured data ---
    career_history: List[CareerRole]
    education: List[EducationRecord]
    skills: List[SkillRecord]
    certifications: List[CertificationRecord]
    languages: List[LanguageRecord]
    redrob_signals: RedrobSignals

    # --- Derived: career ---
    # Concatenated text of all role descriptions, lowercased
    all_descriptions_lower: str = ""
    # Total months in AI-relevant roles across entire career
    derived_ai_role_months: int = 0
    # True if at least one role is at a non-services company
    derived_has_product_company: bool = False
    # True if EVERY role is at a services-only firm
    derived_services_only: bool = False
    # Number of days since last_active_date (from reference date)
    derived_days_since_active: int = 0
    # Derived YoE from career history start dates
    derived_yoe_from_history: float = 0.0
    # Discrepancy between stated and derived YoE
    derived_yoe_discrepancy: float = 0.0

    # --- Derived: skills ---
    # Lowercased skill name → SkillRecord, for O(1) lookup
    skills_by_name: Dict[str, SkillRecord] = field(default_factory=dict)
    # Skills in the JD's all_jd_skills_set
    matched_jd_skills: List[SkillRecord] = field(default_factory=list)
    # Skills in the JD's retrieval_skills_set
    matched_retrieval_skills: List[SkillRecord] = field(default_factory=list)
    # Skills in the JD's core_ai_skills_set
    matched_core_ai_skills: List[SkillRecord] = field(default_factory=list)

    # --- Honeypot detection ---
    honeypot_flag_score: float = 0.0
    is_honeypot: bool = False
    honeypot_reasons: List[str] = field(default_factory=list)

    # --- Features (populated by FeatureExtractor) ---
    features: Dict[str, float] = field(default_factory=dict)

    # --- Final score and rank (populated by Scorer/Ranker) ---
    final_score: float = 0.0
    rank: Optional[int] = None

    def __repr__(self) -> str:
        return (
            f"CandidateProfile("
            f"id={self.candidate_id}, "
            f"title='{self.current_title}', "
            f"yoe={self.years_of_experience}, "
            f"score={self.final_score:.4f})"
        )


# ---------------------------------------------------------------------------
# Parse result container
# ---------------------------------------------------------------------------

@dataclass
class ParseResult:
    """
    Container returned by the dataset loader.
    Separates successfully parsed candidates from failures.
    """
    candidates: List[CandidateProfile]
    total_raw: int                              # Lines attempted
    total_parsed: int                           # Successfully parsed
    total_failed: int                           # Failed validation/parse
    failed_ids: List[str]                       # IDs that failed (or line numbers)
    elapsed_seconds: float

    def summary(self) -> str:
        return (
            f"ParseResult: {self.total_parsed}/{self.total_raw} parsed "
            f"({self.total_failed} failed) in {self.elapsed_seconds:.2f}s"
        )
