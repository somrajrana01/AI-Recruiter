"""
schema_validator.py — Fast structural validation of raw candidate dicts.

Validates that each raw JSONL record has the required fields and types
BEFORE passing to the parser. Validation errors are collected and
returned (not raised) so the loader can continue processing and
accumulate a failure report.

Design choices:
  - No external libraries (no jsonschema, no pydantic) — keeps it fast.
  - Returns ValidationResult (valid + error messages) for each record.
  - Checks required fields, type safety, enum validity, and range bounds.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Constants matching candidate_schema.json
# ---------------------------------------------------------------------------

_REQUIRED_TOP_LEVEL = frozenset([
    "candidate_id", "profile", "career_history", "education", "skills", "redrob_signals"
])

_REQUIRED_PROFILE_FIELDS = frozenset([
    "anonymized_name", "headline", "summary", "location", "country",
    "years_of_experience", "current_title", "current_company",
    "current_company_size", "current_industry",
])

_VALID_COMPANY_SIZES = frozenset([
    "1-10", "11-50", "51-200", "201-500", "501-1000", "1001-5000",
    "5001-10000", "10001+",
])

_REQUIRED_CAREER_ROLE_FIELDS = frozenset([
    "company", "title", "start_date", "end_date", "duration_months",
    "is_current", "industry", "company_size", "description",
])

_REQUIRED_EDUCATION_FIELDS = frozenset([
    "institution", "degree", "field_of_study", "start_year", "end_year",
])

_VALID_EDUCATION_TIERS = frozenset(["tier_1", "tier_2", "tier_3", "tier_4", "unknown"])

_REQUIRED_SKILL_FIELDS = frozenset(["name", "proficiency", "endorsements"])
_VALID_PROFICIENCY = frozenset(["beginner", "intermediate", "advanced", "expert"])

_REQUIRED_SIGNALS_FIELDS = frozenset([
    "profile_completeness_score", "signup_date", "last_active_date",
    "open_to_work_flag", "profile_views_received_30d", "applications_submitted_30d",
    "recruiter_response_rate", "avg_response_time_hours", "skill_assessment_scores",
    "connection_count", "endorsements_received", "notice_period_days",
    "expected_salary_range_inr_lpa", "preferred_work_mode", "willing_to_relocate",
    "github_activity_score", "search_appearance_30d", "saved_by_recruiters_30d",
    "interview_completion_rate", "offer_acceptance_rate",
    "verified_email", "verified_phone", "linkedin_connected",
])

_VALID_WORK_MODES = frozenset(["remote", "hybrid", "onsite", "flexible"])
_CANDIDATE_ID_PREFIX = "CAND_"


# ---------------------------------------------------------------------------
# Result model
# ---------------------------------------------------------------------------

@dataclass
class ValidationResult:
    """Outcome of validating a single raw record."""
    is_valid: bool
    candidate_id: Optional[str]
    errors: List[str] = field(default_factory=list)

    def add_error(self, msg: str) -> None:
        self.is_valid = False
        self.errors.append(msg)


# ---------------------------------------------------------------------------
# Validator
# ---------------------------------------------------------------------------

class SchemaValidator:
    """
    Fast structural validator for raw candidate JSONL records.

    Does not re-implement the full JSON Schema spec. Instead it checks:
      1. Required fields are present.
      2. Field types are correct (str, int, float, bool, list, dict).
      3. Enum values are valid.
      4. Numeric bounds are respected.
      5. Candidate ID format is correct.

    Designed for high throughput: no external dependencies, minimal
    object allocation, early-exit on fatal errors.
    """

    def validate(self, raw: Any, line_number: int = 0) -> ValidationResult:
        """
        Validate a single raw record (already parsed from JSON).

        Args:
            raw:         The parsed dict from one JSONL line.
            line_number: Source line number for error messages.

        Returns:
            ValidationResult with is_valid flag and list of error strings.
        """
        prefix = f"Line {line_number}"

        if not isinstance(raw, dict):
            return ValidationResult(
                is_valid=False,
                candidate_id=None,
                errors=[f"{prefix}: Record is not a JSON object, got {type(raw).__name__}"],
            )

        result = ValidationResult(is_valid=True, candidate_id=None)

        # --- Top-level required fields ---
        missing_top = _REQUIRED_TOP_LEVEL - set(raw.keys())
        if missing_top:
            result.add_error(f"{prefix}: Missing top-level fields: {sorted(missing_top)}")
            # Cannot proceed without these, return immediately
            return result

        # --- candidate_id ---
        cid = raw.get("candidate_id")
        if not isinstance(cid, str):
            result.add_error(f"{prefix}: candidate_id must be a string")
        else:
            suffix = cid[len(_CANDIDATE_ID_PREFIX):]
            if (
                not cid.startswith(_CANDIDATE_ID_PREFIX)
                or not suffix.isdigit()
                or len(suffix) != 7
            ):
                result.add_error(
                    f"{prefix}: candidate_id format invalid: '{cid}'. "
                    f"Expected CAND_XXXXXXX (exactly 7 digits)"
                )
            else:
                result.candidate_id = cid

        prefix = f"[{cid or f'line {line_number}'}]"

        # --- Profile ---
        self._validate_profile(raw["profile"], prefix, result)

        # --- Career history ---
        self._validate_career_history(raw["career_history"], prefix, result)

        # --- Education ---
        self._validate_education(raw["education"], prefix, result)

        # --- Skills ---
        self._validate_skills(raw["skills"], prefix, result)

        # --- Redrob signals ---
        self._validate_signals(raw["redrob_signals"], prefix, result)

        return result

    # -----------------------------------------------------------------------
    # Section validators
    # -----------------------------------------------------------------------

    def _validate_profile(self, profile: Any, prefix: str, result: ValidationResult) -> None:
        if not isinstance(profile, dict):
            result.add_error(f"{prefix} profile: must be an object")
            return

        missing = _REQUIRED_PROFILE_FIELDS - set(profile.keys())
        if missing:
            result.add_error(f"{prefix} profile: missing fields: {sorted(missing)}")

        yoe = profile.get("years_of_experience")
        if yoe is not None and not isinstance(yoe, (int, float)):
            result.add_error(f"{prefix} profile.years_of_experience: must be numeric, got {type(yoe).__name__}")
        elif yoe is not None and (yoe < 0 or yoe > 50):
            result.add_error(f"{prefix} profile.years_of_experience: out of range [0, 50]: {yoe}")

        size = profile.get("current_company_size")
        if size is not None and size not in _VALID_COMPANY_SIZES:
            result.add_error(f"{prefix} profile.current_company_size: invalid value '{size}'")

        for str_field in ("headline", "summary", "location", "country", "current_title",
                          "current_company", "current_industry"):
            val = profile.get(str_field)
            if val is not None and not isinstance(val, str):
                result.add_error(f"{prefix} profile.{str_field}: must be a string")

    def _validate_career_history(self, history: Any, prefix: str, result: ValidationResult) -> None:
        if not isinstance(history, list):
            result.add_error(f"{prefix} career_history: must be an array")
            return
        if len(history) < 1:
            result.add_error(f"{prefix} career_history: must have at least 1 role")
            return
        if len(history) > 10:
            result.add_error(f"{prefix} career_history: max 10 roles, got {len(history)}")

        for i, role in enumerate(history):
            if not isinstance(role, dict):
                result.add_error(f"{prefix} career_history[{i}]: must be an object")
                continue
            missing = _REQUIRED_CAREER_ROLE_FIELDS - set(role.keys())
            if missing:
                result.add_error(f"{prefix} career_history[{i}]: missing fields: {sorted(missing)}")

            dur = role.get("duration_months")
            if dur is not None and (not isinstance(dur, int) or dur < 0):
                result.add_error(f"{prefix} career_history[{i}].duration_months: must be non-negative int")

            is_cur = role.get("is_current")
            if is_cur is not None and not isinstance(is_cur, bool):
                result.add_error(f"{prefix} career_history[{i}].is_current: must be bool")

            size = role.get("company_size")
            if size is not None and size not in _VALID_COMPANY_SIZES:
                result.add_error(f"{prefix} career_history[{i}].company_size: invalid value '{size}'")

    def _validate_education(self, education: Any, prefix: str, result: ValidationResult) -> None:
        if not isinstance(education, list):
            result.add_error(f"{prefix} education: must be an array")
            return
        if len(education) > 5:
            result.add_error(f"{prefix} education: max 5 entries, got {len(education)}")

        for i, edu in enumerate(education):
            if not isinstance(edu, dict):
                result.add_error(f"{prefix} education[{i}]: must be an object")
                continue
            missing = _REQUIRED_EDUCATION_FIELDS - set(edu.keys())
            if missing:
                result.add_error(f"{prefix} education[{i}]: missing fields: {sorted(missing)}")

            tier = edu.get("tier")
            if tier is not None and tier not in _VALID_EDUCATION_TIERS:
                result.add_error(f"{prefix} education[{i}].tier: invalid value '{tier}'")

    def _validate_skills(self, skills: Any, prefix: str, result: ValidationResult) -> None:
        if not isinstance(skills, list):
            result.add_error(f"{prefix} skills: must be an array")
            return

        for i, skill in enumerate(skills):
            if not isinstance(skill, dict):
                result.add_error(f"{prefix} skills[{i}]: must be an object")
                continue
            missing = _REQUIRED_SKILL_FIELDS - set(skill.keys())
            if missing:
                result.add_error(f"{prefix} skills[{i}]: missing fields: {sorted(missing)}")

            prof = skill.get("proficiency")
            if prof is not None and prof not in _VALID_PROFICIENCY:
                result.add_error(f"{prefix} skills[{i}].proficiency: invalid value '{prof}'")

            end = skill.get("endorsements")
            if end is not None and (not isinstance(end, int) or end < 0):
                result.add_error(f"{prefix} skills[{i}].endorsements: must be non-negative int")

    def _validate_signals(self, signals: Any, prefix: str, result: ValidationResult) -> None:
        if not isinstance(signals, dict):
            result.add_error(f"{prefix} redrob_signals: must be an object")
            return

        missing = _REQUIRED_SIGNALS_FIELDS - set(signals.keys())
        if missing:
            result.add_error(f"{prefix} redrob_signals: missing fields: {sorted(missing)}")

        # Numeric range checks
        _check_float_range(signals, "profile_completeness_score", 0, 100, prefix, result)
        _check_float_range(signals, "recruiter_response_rate", 0, 1, prefix, result)
        _check_float_range(signals, "interview_completion_rate", 0, 1, prefix, result)
        _check_float_range(signals, "offer_acceptance_rate", -1, 1, prefix, result)
        _check_float_range(signals, "github_activity_score", -1, 100, prefix, result)
        _check_int_range(signals, "notice_period_days", 0, 180, prefix, result)

        work_mode = signals.get("preferred_work_mode")
        if work_mode is not None and work_mode not in _VALID_WORK_MODES:
            result.add_error(f"{prefix} redrob_signals.preferred_work_mode: invalid value '{work_mode}'")

        salary = signals.get("expected_salary_range_inr_lpa")
        if salary is not None:
            if not isinstance(salary, dict):
                result.add_error(f"{prefix} redrob_signals.expected_salary_range_inr_lpa: must be object")
            else:
                if "min" not in salary or "max" not in salary:
                    result.add_error(
                        f"{prefix} redrob_signals.expected_salary_range_inr_lpa: must have min and max"
                    )

        assessment = signals.get("skill_assessment_scores")
        if assessment is not None and not isinstance(assessment, dict):
            result.add_error(
                f"{prefix} redrob_signals.skill_assessment_scores: must be an object"
            )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _check_float_range(
    d: dict,
    key: str,
    lo: float,
    hi: float,
    prefix: str,
    result: ValidationResult,
) -> None:
    val = d.get(key)
    if val is not None:
        if not isinstance(val, (int, float)):
            result.add_error(f"{prefix} redrob_signals.{key}: must be numeric")
        elif val < lo or val > hi:
            result.add_error(f"{prefix} redrob_signals.{key}: out of range [{lo}, {hi}]: {val}")


def _check_int_range(
    d: dict,
    key: str,
    lo: int,
    hi: int,
    prefix: str,
    result: ValidationResult,
) -> None:
    val = d.get(key)
    if val is not None:
        if not isinstance(val, int):
            result.add_error(f"{prefix} redrob_signals.{key}: must be an integer")
        elif val < lo or val > hi:
            result.add_error(f"{prefix} redrob_signals.{key}: out of range [{lo}, {hi}]: {val}")
