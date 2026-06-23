"""
scorer.py — Final scoring engine (Stage 5).

Implements the complete scoring formula derived from the approved blueprint:

    raw_score = career_evidence_component
              + skills_component
              + experience_component
              + behavioral_component
              + trust_component
              + availability_component
              + seniority_additive

    Then apply multipliers:
      × career_trajectory_clamp(f6)
      × yoe_consistency (f21)       ← honeypot protection
      × behavioral_multiplier       ← availability gate
      × services_only_penalty       ← explicit JD disqualifier
      × non_tech_no_ai_penalty      ← keyword-stuffer protection
      × stale_unavailable_penalty   ← unreachable candidate

    Honeypot → hard score = 0.0

Weights are config-driven (weights.yaml), enabling tuning without code changes.
All intermediate component scores are stored in ScoreBreakdown for diagnostics.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import yaml

from src.config import Config
from src.logger import get_logger
from src.models import CandidateProfile

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Weights loader
# ---------------------------------------------------------------------------

_DEFAULT_WEIGHTS_PATH = Path(__file__).parent.parent / "configs" / "weights.yaml"


def load_weights(path: Optional[Path] = None) -> dict:
    """
    Load the weights.yaml configuration.

    Args:
        path: Override weights file path.

    Returns:
        Raw weights dict.
    """
    resolved = path or _DEFAULT_WEIGHTS_PATH
    if not resolved.exists():
        raise FileNotFoundError(f"Weights file not found: {resolved}")
    with open(resolved, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


# ---------------------------------------------------------------------------
# ScoreBreakdown — per-candidate scoring transparency
# ---------------------------------------------------------------------------

@dataclass
class ScoreBreakdown:
    """
    Full per-candidate scoring audit trail.
    Every intermediate value is stored for diagnostics and reasoning generation.
    """
    candidate_id: str

    # ---- Component scores (before any multiplier) ----
    career_evidence_component: float = 0.0      # F1+F2+F3+F5 weighted
    skills_component: float = 0.0               # F8+F9+F10+F11 weighted
    experience_component: float = 0.0           # F12+F13+F14 weighted
    behavioral_component: float = 0.0           # F15+F16+F17 weighted
    trust_component: float = 0.0                # F18 weighted
    availability_component: float = 0.0         # F19+F20 weighted
    seniority_component: float = 0.0            # F23 weighted
    production_bonus: float = 0.0               # F7 bonus

    # ---- Pre-multiplier sum ----
    raw_additive_score: float = 0.0

    # ---- Multipliers applied ----
    career_trajectory_mult: float = 1.0         # F6 clamped
    yoe_consistency_mult: float = 1.0           # F21
    skill_credibility_mult: float = 1.0         # F22 (applied to skills component)
    behavioral_mult: float = 1.0                # Availability gate
    services_only_mult: float = 1.0             # 0.45 if services-only
    non_tech_no_ai_mult: float = 1.0            # 0.30 if Tier D + no AI history
    stale_mult: float = 1.0                     # 0.60 if stale + unavailable

    # ---- Final outputs ----
    raw_score: float = 0.0          # Score before normalization
    final_score: float = 0.0        # Score after normalization (written to submission)
    is_honeypot: bool = False

    # ---- Key signals for reasoning ----
    primary_strength: str = ""
    primary_weakness: str = ""

    def __repr__(self) -> str:
        return (
            f"ScoreBreakdown({self.candidate_id}: raw={self.raw_score:.4f}, "
            f"final={self.final_score:.4f})"
        )


# ---------------------------------------------------------------------------
# CandidateScorer
# ---------------------------------------------------------------------------

class CandidateScorer:
    """
    Applies the weighted feature formula to produce a raw_score per candidate.

    Usage:
        scorer = CandidateScorer(config, weights)
        breakdowns = scorer.score_all(candidates)
        scorer.normalize_scores(candidates, breakdowns)
    """

    def __init__(self, config: Config, weights: dict) -> None:
        self._config = config
        self._w = weights
        self._cw = weights["component_weights"]
        self._penalties = weights["penalties"]
        self._multipliers_cfg = weights["multipliers"]
        self._behavioral_cfg = weights["behavioral_multiplier"]
        self._norm_cfg = weights["normalization"]

        # Pre-extract per-feature weights for fast lookup
        self._fw: Dict[str, float] = {}
        for group in self._cw.values():
            self._fw.update(group)

        # Cache all breakdowns by candidate_id for diagnostics
        self._breakdowns: Dict[str, ScoreBreakdown] = {}

    # -----------------------------------------------------------------------
    # Public interface
    # -----------------------------------------------------------------------

    def score(self, candidate: CandidateProfile) -> ScoreBreakdown:
        """
        Score a single candidate and return its ScoreBreakdown.

        Args:
            candidate: CandidateProfile with features populated.

        Returns:
            ScoreBreakdown with all component scores.
        """
        bd = ScoreBreakdown(candidate_id=candidate.candidate_id)
        f = candidate.features

        # ---- Hard exclusion: honeypot ----
        if candidate.is_honeypot:
            bd.is_honeypot = True
            bd.raw_score = 0.0
            bd.final_score = 0.0
            candidate.final_score = 0.0
            self._breakdowns[candidate.candidate_id] = bd
            return bd

        # ---- Career evidence component ----
        # F7 (production deployment) is included as a bonus here
        career_evidence = (
            self._fw.get("f1_retrieval_domain_evidence", 0) * f.get("f1_retrieval_domain_evidence", 0)
            + self._fw.get("f2_has_product_company", 0) * f.get("f2_has_product_company", 0)
            + self._fw.get("f3_ai_role_months", 0) * f.get("f3_ai_role_months", 0)
            + self._fw.get("f5_title_tier", 0) * f.get("f5_title_tier", 0)
        )
        production_bonus = (
            self._multipliers_cfg["production_deployment"]["additive_weight"]
            * f.get("f7_production_deployment", 0)
        )
        bd.career_evidence_component = career_evidence
        bd.production_bonus = production_bonus

        # ---- Skills component (with skill credibility multiplier on self-reported) ----
        skill_credibility = f.get("f22_skill_credibility", 1.0)
        bd.skill_credibility_mult = skill_credibility

        # Assessment composite (f9) and retrieval depth (f10) NOT multiplied by credibility
        # — they are independent verified signals
        # Self-reported (f8 duration score) and trust (f11) ARE multiplied
        skills = (
            self._fw.get("f9_assessment_composite", 0) * f.get("f9_assessment_composite", 0)
            + self._fw.get("f10_retrieval_skill_depth", 0) * f.get("f10_retrieval_skill_depth", 0)
            + self._fw.get("f8_skill_duration_score", 0) * f.get("f8_skill_duration_score", 0) * skill_credibility
            + self._fw.get("f11_skill_trust", 0) * f.get("f11_skill_trust", 0)
        )
        bd.skills_component = skills

        # ---- Experience component ----
        experience = (
            self._fw.get("f13_ai_yoe_focused", 0) * f.get("f13_ai_yoe_focused", 0)
            + self._fw.get("f12_yoe_fit", 0) * f.get("f12_yoe_fit", 0)
            + self._fw.get("f14_tenure_stability", 0) * f.get("f14_tenure_stability", 0)
        )
        bd.experience_component = experience

        # ---- Behavioral component ----
        behavioral = (
            self._fw.get("f15_availability", 0) * f.get("f15_availability", 0)
            + self._fw.get("f16_response_reliability", 0) * f.get("f16_response_reliability", 0)
            + self._fw.get("f17_platform_engagement", 0) * f.get("f17_platform_engagement", 0)
        )
        bd.behavioral_component = behavioral

        # ---- Trust component ----
        trust = self._fw.get("f18_external_validation", 0) * f.get("f18_external_validation", 0)
        bd.trust_component = trust

        # ---- Availability component ----
        avail = (
            self._fw.get("f19_notice_period", 0) * f.get("f19_notice_period", 0)
            + self._fw.get("f20_geography_fit", 0) * f.get("f20_geography_fit", 0)
        )
        bd.availability_component = avail

        # ---- Seniority additive ----
        seniority = self._fw.get("f23_seniority_signal", 0) * f.get("f23_seniority_signal", 0)
        bd.seniority_component = seniority

        # ---- Raw additive sum ----
        raw_sum = (
            career_evidence
            + production_bonus
            + skills
            + experience
            + behavioral
            + trust
            + avail
            + seniority
        )
        bd.raw_additive_score = raw_sum

        # ---- Apply multipliers ----

        # Career trajectory multiplier (clamp f6 to [0.7, 1.0])
        f6 = f.get("f6_career_trajectory", 0.5)
        lo, hi = self._multipliers_cfg["career_trajectory"]["multiplier_range"]
        career_traj_mult = max(lo, min(hi, f6))
        bd.career_trajectory_mult = career_traj_mult

        # YoE consistency multiplier (f21) — honeypot protection
        yoe_mult = f.get("f21_yoe_consistency", 1.0) if self._multipliers_cfg["yoe_consistency"]["enabled"] else 1.0
        bd.yoe_consistency_mult = yoe_mult

        # Behavioral availability multiplier (gate on actual reachability)
        if self._behavioral_cfg["enabled"]:
            floor = self._behavioral_cfg["floor"]
            avail_score = f.get(self._behavioral_cfg["feature"], 0.5)
            behavioral_mult = floor + (1.0 - floor) * avail_score
        else:
            behavioral_mult = 1.0
        bd.behavioral_mult = behavioral_mult

        # Services-only penalty
        services_mult = 1.0
        if self._penalties["services_only"]["enabled"] and candidate.derived_services_only:
            services_mult = self._penalties["services_only"]["multiplier"]
        bd.services_only_mult = services_mult

        # Non-tech + no AI history penalty (keyword-stuffer protection)
        non_tech_mult = 1.0
        if self._penalties["non_tech_no_ai_history"]["enabled"]:
            title_tier = f.get("f5_title_tier", 0.0)
            ai_months_score = f.get("f3_ai_role_months", 0.0)
            if title_tier <= 0.1 and ai_months_score < 0.05:
                non_tech_mult = self._penalties["non_tech_no_ai_history"]["multiplier"]
        bd.non_tech_no_ai_mult = non_tech_mult

        # Stale + unavailable penalty
        stale_mult = 1.0
        if self._penalties["stale_unavailable"]["enabled"]:
            stale = (
                candidate.derived_days_since_active > 180
                and not candidate.redrob_signals.open_to_work_flag
            )
            if stale:
                stale_mult = self._penalties["stale_unavailable"]["multiplier"]
        bd.stale_mult = stale_mult

        # FIX-5: CV / Speech / Robotics specialist without retrieval evidence penalty.
        # JD explicitly rejects primary CV/speech/robotics expertise without NLP/IR exposure.
        # Applied when: title contains trigger keywords AND retrieval evidence is weak.
        cv_speech_mult = 1.0
        cv_cfg = self._penalties.get("cv_speech_robotics_specialist", {})
        if cv_cfg.get("enabled", False):
            title_lower = candidate.current_title_lower
            trigger_keywords = cv_cfg.get("trigger_title_keywords", [])
            f1_threshold = float(cv_cfg.get("f1_threshold", 0.20))
            skill_threshold = int(cv_cfg.get("retrieval_skill_threshold", 2))

            title_is_cv_speech = any(kw in title_lower for kw in trigger_keywords)
            retrieval_evidence_weak = f.get("f1_retrieval_domain_evidence", 0) < f1_threshold
            retrieval_skills_few = len(candidate.matched_retrieval_skills) < skill_threshold

            if title_is_cv_speech and retrieval_evidence_weak and retrieval_skills_few:
                cv_speech_mult = float(cv_cfg.get("multiplier", 0.65))
        # Store on breakdown for diagnostics (reuse stale_mult slot not appropriate,
        # so encode into raw_score directly — penalty is multiplicative)
        raw_score = (
            raw_sum
            * career_traj_mult
            * yoe_mult
            * behavioral_mult
            * services_mult
            * non_tech_mult
            * stale_mult
            * cv_speech_mult   # FIX-5: CV/speech/robotics specialist penalty
        )
        bd.raw_score = max(raw_score, 0.0)
        candidate.final_score = bd.raw_score

        # ---- Determine primary strength and weakness for reasoning ----
        bd.primary_strength, bd.primary_weakness = self._assess_signals(candidate, bd, f)

        self._breakdowns[candidate.candidate_id] = bd
        return bd

    def score_all(self, candidates: List[CandidateProfile]) -> List[ScoreBreakdown]:
        """
        Score all candidates.

        Args:
            candidates: List of CandidateProfile with features populated.

        Returns:
            List of ScoreBreakdown, one per candidate.
        """
        t0 = time.perf_counter()
        breakdowns = [self.score(c) for c in candidates]
        elapsed = time.perf_counter() - t0
        n = len(candidates)
        rate = n / elapsed if elapsed > 0 else 0
        logger.info("Scored %d candidates in %.2fs (%.0f/sec)", n, elapsed, rate)
        return breakdowns

    def normalize_scores(
        self,
        candidates: List[CandidateProfile],
        breakdowns: List[ScoreBreakdown],
    ) -> None:
        """
        Apply min-max normalization to final_score across all non-honeypot candidates.
        Updates both candidate.final_score and breakdown.final_score.

        Args:
            candidates:  All candidates.
            breakdowns:  Corresponding ScoreBreakdown list.
        """
        cfg = self._norm_cfg
        if cfg["method"] != "minmax":
            return

        out_min = cfg["output_min"]
        out_max = cfg["output_max"]

        # Only normalize non-honeypot scores
        live_scores = [
            bd.raw_score for bd in breakdowns if not bd.is_honeypot
        ]
        if not live_scores:
            return

        score_min = min(live_scores)
        score_max = max(live_scores)
        score_span = score_max - score_min

        for candidate, bd in zip(candidates, breakdowns):
            if bd.is_honeypot:
                bd.final_score = 0.0
                candidate.final_score = 0.0
                continue

            if score_span == 0:
                normalised = (out_min + out_max) / 2
            else:
                normalised = out_min + (bd.raw_score - score_min) / score_span * (out_max - out_min)

            bd.final_score = round(normalised, 6)
            candidate.final_score = bd.final_score

    def get_all_breakdowns(self) -> Dict[str, ScoreBreakdown]:
        """Return all cached ScoreBreakdown objects keyed by candidate_id."""
        return self._breakdowns

    # -----------------------------------------------------------------------
    # Signal assessment for reasoning
    # -----------------------------------------------------------------------

    def _assess_signals(
        self,
        candidate: CandidateProfile,
        bd: ScoreBreakdown,
        f: Dict[str, float],
    ) -> tuple[str, str]:
        """
        Determine the primary strength and primary weakness for reasoning generation.

        Returns:
            (primary_strength, primary_weakness) tuple of short description strings.
        """
        strengths = []
        weaknesses = []

        # --- Career evidence signals ---
        if f.get("f1_retrieval_domain_evidence", 0) >= 0.5:
            strengths.append("retrieval/ranking system evidence in career descriptions")
        if f.get("f2_has_product_company", 0) == 1.0:
            strengths.append(f"product company experience ({candidate.current_company})")
        if f.get("f3_ai_role_months", 0) >= 0.5:
            months = candidate.derived_ai_role_months
            strengths.append(f"{months}mo in AI-relevant roles")
        if f.get("f5_title_tier", 0) >= 1.0:
            strengths.append(f"title '{candidate.current_title}' is Tier-A AI match")
        elif f.get("f5_title_tier", 0) >= 0.75:
            strengths.append(f"title '{candidate.current_title}' is Tier-B tech match")

        # --- Skill signals ---
        if f.get("f9_assessment_composite", 0.4) > 0.6:
            assessments = candidate.redrob_signals.skill_assessment_scores
            best = max(assessments.items(), key=lambda x: x[1]) if assessments else None
            if best:
                strengths.append(f"Redrob assessment {best[0].upper()}: {best[1]:.0f}/100")
        if f.get("f10_retrieval_skill_depth", 0) >= 0.33:
            retrieval = [s.name for s in candidate.matched_retrieval_skills if s.duration_months > 6]
            if retrieval:
                strengths.append(f"retrieval skills: {', '.join(retrieval[:3])}")

        # --- GitHub ---
        if f.get("f18_external_validation", 0) >= 0.5:
            gh = candidate.redrob_signals.github_activity_score
            if gh >= 40:
                strengths.append(f"active GitHub (score {gh:.0f}/100)")

        # --- Weaknesses ---
        if candidate.derived_services_only:
            weaknesses.append("services-only career history (TCS/Wipro/etc.)")
        if f.get("f5_title_tier", 0) <= 0.1:
            weaknesses.append(f"current title '{candidate.current_title}' not technical")
        if f.get("f15_availability", 0) < 0.4:
            weaknesses.append("low platform availability / not recently active")
        if candidate.redrob_signals.notice_period_days > 90:
            weaknesses.append(f"{candidate.redrob_signals.notice_period_days}-day notice period")
        if candidate.derived_days_since_active > 90:
            weaknesses.append(f"last active {candidate.derived_days_since_active}d ago")
        if f.get("f1_retrieval_domain_evidence", 0) < 0.1:
            weaknesses.append("no retrieval/search domain evidence in descriptions")

        primary_strength = strengths[0] if strengths else "general technical background"
        primary_weakness = weaknesses[0] if weaknesses else ""

        return primary_strength, primary_weakness
