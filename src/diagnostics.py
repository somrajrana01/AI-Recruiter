"""
diagnostics.py — Ranking diagnostics and score breakdown reporting.

Provides:
  - print_top_n():        Human-readable top-N leaderboard with score breakdowns
  - print_weight_table(): Full weight configuration as formatted table
  - score_distribution(): Summary statistics of the full score distribution
  - compare_candidates(): Explain why candidate A outranks candidate B
  - honeypot_report():    List all detected honeypots with reasons
  - write_diagnostics():  Write full diagnostics to a text file
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

from src.logger import get_logger
from src.models import CandidateProfile
from src.ranker import RankedCandidate
from src.scorer import ScoreBreakdown
from src.utils import ensure_dir

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Top-N leaderboard
# ---------------------------------------------------------------------------

def print_top_n(
    ranked: List[RankedCandidate],
    n: int = 20,
    breakdowns: Optional[Dict[str, ScoreBreakdown]] = None,
) -> str:
    """
    Format the top-N ranked candidates as a readable table.

    Args:
        ranked:     List of RankedCandidate (sorted rank-1 first).
        n:          How many candidates to include.
        breakdowns: Optional dict of ScoreBreakdown for detailed columns.

    Returns:
        Multi-line string suitable for printing or file writing.
    """
    lines = []
    lines.append("=" * 100)
    lines.append(f"TOP {n} RANKED CANDIDATES")
    lines.append("=" * 100)

    header = (
        f"{'RK':>3} | {'ID':>12} | {'Score':>7} | "
        f"{'Title':<32} | {'YoE':>4} | {'Co':>6} | "
        f"{'Avail':>5} | {'Notice':>6} | Primary Signal"
    )
    lines.append(header)
    lines.append("-" * 100)

    for rc in ranked[:n]:
        c = rc.candidate
        bd = breakdowns.get(c.candidate_id) if breakdowns else rc.breakdown
        signals = c.redrob_signals

        avail_score = c.features.get("f15_availability", 0)
        notice = signals.notice_period_days

        primary = ""
        if bd:
            primary = bd.primary_strength[:40] if bd.primary_strength else ""

        title_short = c.current_title[:30]
        company_short = c.current_company[:8]

        row = (
            f"{rc.rank:>3} | {rc.candidate_id:>12} | {rc.score:>7.4f} | "
            f"{title_short:<32} | {c.years_of_experience:>4.1f} | "
            f"{company_short:>8} | {avail_score:>5.2f} | "
            f"{notice:>6}d | {primary}"
        )
        lines.append(row)

    lines.append("=" * 100)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Weight table
# ---------------------------------------------------------------------------

def print_weight_table(weights: dict) -> str:
    """
    Format the weights configuration as a readable table.

    Args:
        weights: Loaded weights dict from weights.yaml.

    Returns:
        Multi-line formatted string.
    """
    lines = []
    lines.append("=" * 70)
    lines.append("FEATURE WEIGHT TABLE")
    lines.append("=" * 70)
    lines.append(f"{'Feature':<40} {'Weight':>8}  {'Group':<20}")
    lines.append("-" * 70)

    cw = weights["component_weights"]
    all_features = []
    for group_name, group_dict in cw.items():
        for feat, w in group_dict.items():
            all_features.append((feat, w, group_name))

    # Sort by weight descending
    all_features.sort(key=lambda x: -x[1])
    total_weight = sum(w for _, w, _ in all_features)

    for feat, w, group in all_features:
        lines.append(f"{feat:<40} {w:>8.3f}  {group:<20}")

    lines.append("-" * 70)
    lines.append(f"{'TOTAL (additive)':<40} {total_weight:>8.3f}")
    lines.append("")
    lines.append("PENALTIES:")
    for k, v in weights["penalties"].items():
        if isinstance(v, dict):
            mult = v.get("multiplier", v.get("score", "?"))
            enabled = v.get("enabled", True)
            lines.append(f"  {k:<38} mult={mult} (enabled={enabled})")
    lines.append("")
    lines.append("MULTIPLIERS:")
    bm = weights["behavioral_multiplier"]
    lines.append(f"  Behavioral availability gate: floor={bm['floor']}, feature={bm['feature']}")
    lines.append(f"  YoE consistency:     applied × f21_yoe_consistency")
    lines.append(f"  Career trajectory:   clamp f6 to {weights['multipliers']['career_trajectory']['multiplier_range']}")
    lines.append(f"  Skill credibility:   skills_component × f22_skill_credibility")
    lines.append("=" * 70)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Score distribution
# ---------------------------------------------------------------------------

def score_distribution(candidates: List[CandidateProfile]) -> str:
    """
    Summary statistics for the full score distribution.

    Args:
        candidates: All candidates with final_score set.

    Returns:
        Formatted string.
    """
    scores = [c.final_score for c in candidates if not c.is_honeypot]
    if not scores:
        return "No scores available."

    scores_sorted = sorted(scores, reverse=True)
    n = len(scores_sorted)
    mean = sum(scores_sorted) / n
    median = scores_sorted[n // 2]

    # Percentiles
    p90 = scores_sorted[int(n * 0.10)]
    p75 = scores_sorted[int(n * 0.25)]
    p50 = scores_sorted[int(n * 0.50)]
    p25 = scores_sorted[int(n * 0.75)]
    p10 = scores_sorted[int(n * 0.90)]

    lines = [
        "=" * 50,
        "SCORE DISTRIBUTION",
        "=" * 50,
        f"Total non-honeypot candidates: {n}",
        f"Max score:    {scores_sorted[0]:.6f}",
        f"P90 score:    {p90:.6f}",
        f"P75 score:    {p75:.6f}",
        f"Median score: {median:.6f}",
        f"P25 score:    {p25:.6f}",
        f"P10 score:    {p10:.6f}",
        f"Min score:    {scores_sorted[-1]:.6f}",
        f"Mean score:   {mean:.6f}",
        "",
        "Score bands:",
        f"  > 0.80 (elite):       {sum(1 for s in scores_sorted if s > 0.80):>6}",
        f"  0.60–0.80 (strong):   {sum(1 for s in scores_sorted if 0.60 < s <= 0.80):>6}",
        f"  0.40–0.60 (moderate): {sum(1 for s in scores_sorted if 0.40 < s <= 0.60):>6}",
        f"  0.20–0.40 (weak):     {sum(1 for s in scores_sorted if 0.20 < s <= 0.40):>6}",
        f"  < 0.20 (noise):       {sum(1 for s in scores_sorted if s <= 0.20):>6}",
        "=" * 50,
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Candidate comparison
# ---------------------------------------------------------------------------

def compare_candidates(
    cand_a: CandidateProfile,
    cand_b: CandidateProfile,
    bd_a: Optional[ScoreBreakdown] = None,
    bd_b: Optional[ScoreBreakdown] = None,
) -> str:
    """
    Explain why cand_a outranks cand_b with a feature-by-feature breakdown.

    Args:
        cand_a:  Higher-ranked candidate.
        cand_b:  Lower-ranked candidate.
        bd_a:    ScoreBreakdown for A.
        bd_b:    ScoreBreakdown for B.

    Returns:
        Formatted comparison string.
    """
    lines = []
    lines.append("=" * 80)
    lines.append(f"COMPARISON: {cand_a.candidate_id} (rank {cand_a.rank}) vs {cand_b.candidate_id} (rank {cand_b.rank})")
    lines.append("=" * 80)

    lines.append(f"  {'Metric':<38} {'A':>10}  {'B':>10}  {'Winner':<8}")
    lines.append("  " + "-" * 72)

    def row(label, val_a, val_b, higher_is_better=True):
        a_str = f"{val_a:.4f}" if isinstance(val_a, float) else str(val_a)
        b_str = f"{val_b:.4f}" if isinstance(val_b, float) else str(val_b)
        if isinstance(val_a, float) and isinstance(val_b, float):
            if higher_is_better:
                winner = "A >" if val_a > val_b else ("B >" if val_b > val_a else "tie")
            else:
                winner = "A <" if val_a < val_b else ("B <" if val_b < val_a else "tie")
        else:
            winner = "A" if str(val_a) != str(val_b) else "tie"
        lines.append(f"  {label:<38} {a_str:>10}  {b_str:>10}  {winner:<8}")

    row("Final score", cand_a.final_score, cand_b.final_score)
    lines.append("  " + "- " * 36)

    if bd_a and bd_b:
        row("Career evidence component", bd_a.career_evidence_component, bd_b.career_evidence_component)
        row("Skills component", bd_a.skills_component, bd_b.skills_component)
        row("Experience component", bd_a.experience_component, bd_b.experience_component)
        row("Behavioral component", bd_a.behavioral_component, bd_b.behavioral_component)
        row("Trust component", bd_a.trust_component, bd_b.trust_component)
        row("Availability component", bd_a.availability_component, bd_b.availability_component)
        lines.append("  " + "- " * 36)
        row("Career trajectory mult", bd_a.career_trajectory_mult, bd_b.career_trajectory_mult)
        row("YoE consistency mult", bd_a.yoe_consistency_mult, bd_b.yoe_consistency_mult)
        row("Behavioral mult", bd_a.behavioral_mult, bd_b.behavioral_mult)
        row("Services-only mult", bd_a.services_only_mult, bd_b.services_only_mult)
        row("Non-tech penalty mult", bd_a.non_tech_no_ai_mult, bd_b.non_tech_no_ai_mult)
        row("Skill credibility mult", bd_a.skill_credibility_mult, bd_b.skill_credibility_mult)

    lines.append("  " + "- " * 36)
    # Feature-level comparison
    fa, fb = cand_a.features, cand_b.features
    for key in sorted(fa.keys()):
        if key in fb:
            row(key, fa[key], fb[key])

    lines.append("  " + "- " * 36)
    lines.append(f"  Current title A: {cand_a.current_title}")
    lines.append(f"  Current title B: {cand_b.current_title}")
    lines.append(f"  Company A:       {cand_a.current_company}")
    lines.append(f"  Company B:       {cand_b.current_company}")
    lines.append(f"  AI months A:     {cand_a.derived_ai_role_months}")
    lines.append(f"  AI months B:     {cand_b.derived_ai_role_months}")
    lines.append(f"  Product co A:    {cand_a.derived_has_product_company}")
    lines.append(f"  Product co B:    {cand_b.derived_has_product_company}")
    lines.append(f"  Services only A: {cand_a.derived_services_only}")
    lines.append(f"  Services only B: {cand_b.derived_services_only}")
    lines.append("=" * 80)

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Honeypot report
# ---------------------------------------------------------------------------

def honeypot_report(candidates: List[CandidateProfile]) -> str:
    """
    List all detected honeypots with their flag reasons.

    Args:
        candidates: All candidates (including honeypots).

    Returns:
        Formatted string.
    """
    honeypots = [c for c in candidates if c.is_honeypot]
    lines = [
        "=" * 70,
        f"HONEYPOT REPORT ({len(honeypots)} detected)",
        "=" * 70,
    ]
    if not honeypots:
        lines.append("  No honeypots detected.")
    else:
        for c in honeypots:
            lines.append(
                f"  {c.candidate_id} | {c.current_title} | "
                f"YoE={c.years_of_experience:.1f} | "
                f"flag_score={c.honeypot_flag_score:.1f}"
            )
            for reason in c.honeypot_reasons:
                lines.append(f"    → {reason}")
    lines.append("=" * 70)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Write full diagnostics
# ---------------------------------------------------------------------------

def write_diagnostics(
    ranked: List[RankedCandidate],
    all_candidates: List[CandidateProfile],
    breakdowns: Dict[str, ScoreBreakdown],
    weights: dict,
    output_dir: Path,
) -> Path:
    """
    Write a comprehensive diagnostics report to a text file.

    Args:
        ranked:        Top-100 ranked list.
        all_candidates: All candidates.
        breakdowns:    All ScoreBreakdown objects.
        weights:       Loaded weights dict.
        output_dir:    Directory to write to.

    Returns:
        Path to the written file.
    """
    ensure_dir(output_dir)
    diag_path = output_dir / "diagnostics_report.txt"

    sections = []

    # Weight table
    sections.append(print_weight_table(weights))
    sections.append("")

    # Score distribution
    sections.append(score_distribution(all_candidates))
    sections.append("")

    # Top 20
    sections.append(print_top_n(ranked, n=20, breakdowns=breakdowns))
    sections.append("")

    # Rank 1 vs Rank 2 comparison
    if len(ranked) >= 2:
        sections.append("RANK 1 vs RANK 2 DETAILED COMPARISON")
        sections.append(compare_candidates(
            ranked[0].candidate, ranked[1].candidate,
            breakdowns.get(ranked[0].candidate_id),
            breakdowns.get(ranked[1].candidate_id),
        ))
        sections.append("")

    # Honeypot report
    sections.append(honeypot_report(all_candidates))

    # Score breakdown for top 5 candidates
    sections.append("=" * 80)
    sections.append("SCORE BREAKDOWN — TOP 5 CANDIDATES")
    sections.append("=" * 80)
    for rc in ranked[:5]:
        bd = breakdowns.get(rc.candidate_id)
        sections.append(f"\n--- Rank {rc.rank}: {rc.candidate_id} ---")
        sections.append(f"  Title:           {rc.candidate.current_title}")
        sections.append(f"  Company:         {rc.candidate.current_company}")
        sections.append(f"  YoE:             {rc.candidate.years_of_experience:.1f}")
        sections.append(f"  Final score:     {rc.score:.6f}")
        if bd:
            sections.append(f"  Career evidence: {bd.career_evidence_component:.4f}")
            sections.append(f"  Skills:          {bd.skills_component:.4f}  (credibility×{bd.skill_credibility_mult:.2f})")
            sections.append(f"  Experience:      {bd.experience_component:.4f}")
            sections.append(f"  Behavioral:      {bd.behavioral_component:.4f}")
            sections.append(f"  Trust:           {bd.trust_component:.4f}")
            sections.append(f"  Availability:    {bd.availability_component:.4f}")
            sections.append(f"  Production bonus:{bd.production_bonus:.4f}")
            sections.append(f"  Raw additive:    {bd.raw_additive_score:.4f}")
            sections.append(f"  Career traj mult:{bd.career_trajectory_mult:.3f}")
            sections.append(f"  YoE consistency: {bd.yoe_consistency_mult:.3f}")
            sections.append(f"  Behavioral mult: {bd.behavioral_mult:.3f}")
            sections.append(f"  Services penalty:{bd.services_only_mult:.2f}")
            sections.append(f"  Non-tech penalty:{bd.non_tech_no_ai_mult:.2f}")
            sections.append(f"  Raw score:       {bd.raw_score:.6f}")
            sections.append(f"  Primary strength:{bd.primary_strength}")
            sections.append(f"  Primary weakness:{bd.primary_weakness}")
        sections.append(f"  Reasoning:       {rc.reasoning}")

    full_text = "\n".join(sections)
    with open(diag_path, "w", encoding="utf-8") as fh:
        fh.write(full_text)

    logger.info("Diagnostics written: %s", diag_path)
    return diag_path
