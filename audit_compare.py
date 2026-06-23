"""
audit_compare.py — Before/after comparison of audit fixes.
Runs NEW weights pipeline and compares against saved OLD top-20 from audit_runner.py.
"""
import sys, statistics, time
sys.path.insert(0, '.')

from src.config import load_config
from src.pipeline import run_full_pipeline, load_and_prepare
from src.scorer import CandidateScorer, load_weights

config = load_config()

print("=" * 80)
print("RUNNING NEW PIPELINE (post-audit fixes)...")
print("=" * 80)

t0 = time.perf_counter()
ranked_new, candidates_new, bds_new, _ = run_full_pipeline(
    config=config, sample_n=10000, team_id='audit_new', run_diagnostics=False
)
elapsed_new = time.perf_counter() - t0
print(f"Done in {elapsed_new:.2f}s")

# ---- Old top-20 data captured from audit_runner output ----
# Format: (rank, cid, title, company, score)
OLD_TOP20 = [
    (1,  "CAND_0002025", "Senior AI Engineer",              "Apple",          0.9900),
    (2,  "CAND_0008425", "Senior NLP Engineer",             "Ola",            0.9544),
    (3,  "CAND_0000031", "Recommendation Systems Engineer", "Swiggy",         0.9505),
    (4,  "CAND_0007460", "AI Engineer",                     "Salesforce",     0.9455),
    (5,  "CAND_0004402", "AI Research Engineer",            "Yellow.ai",      0.9267),
    (6,  "CAND_0009691", "Applied ML Engineer",             "LinkedIn",       0.9251),
    (7,  "CAND_0005538", "Senior AI Engineer",              "Adobe",          0.9117),
    (8,  "CAND_0006567", "Senior AI Engineer",              "Meta",           0.9111),
    (9,  "CAND_0008295", "AI Research Engineer",            "Razorpay",       0.9058),
    (10, "CAND_0006418", "Machine Learning Engineer",       "Verloop.io",     0.8872),
    (11, "CAND_0007412", "Applied ML Engineer",             "Zoho",           0.8799),
    (12, "CAND_0009024", "Search Engineer",                 "Google",         0.8757),
    (13, "CAND_0006557", "NLP Engineer",                    "Paytm",          0.8629),
    (14, "CAND_0005649", "Senior Data Scientist",           "Sarvam AI",      0.8488),
    (15, "CAND_0005311", "AI Research Engineer",            "Aganitha",       0.8385),
    (16, "CAND_0002120", "ML Engineer",                     "HCL",            0.8333),
    (17, "CAND_0003575", "Data Scientist",                  "Glance",         0.8215),
    (18, "CAND_0007596", "Junior ML Engineer",              "Flipkart",       0.8135),
    (19, "CAND_0005269", "Senior Software Engineer (ML)",   "Sarvam AI",      0.8048),
    (20, "CAND_0000165", "AI Specialist",                   "Mad Street Den", 0.8019),
]

old_rank_map = {row[1]: row[0] for row in OLD_TOP20}  # cid -> old_rank
new_rank_map = {rc.candidate_id: rc.rank for rc in ranked_new[:100]}

sep = "=" * 100

# ==========================================================================
# 1. Old vs New Top-20 comparison
# ==========================================================================
print()
print(sep)
print("COMPARISON 1: OLD vs NEW — TOP 20 RANKS")
print(sep)
print(f"{'OLD_RK':>7} {'ID':>12} {'Title':<34} {'OLD_S':>7} {'NEW_RK':>7} {'NEW_S':>7} {'MOVE':>8} {'CHANGE'}")
print("-" * 100)

new_rank_lookup = {rc.candidate_id: (rc.rank, rc.score) for rc in ranked_new[:200]}

for old_rank, cid, title, company, old_score in OLD_TOP20:
    nr, ns = new_rank_lookup.get(cid, (None, None))
    if nr is not None:
        move = old_rank - nr  # positive = moved UP
        arrow = f"UP+{move}" if move > 0 else (f"DN{abs(move)}" if move < 0 else "--")
        change = "PROMOTED" if move >= 3 else ("demoted" if move <= -3 else "stable")
    else:
        arrow = "DROPPED"
        ns = 0.0
        change = "OUT OF TOP-200"
    print(f"{old_rank:>7} {cid:>12} {title:<34} {old_score:>7.4f} {str(nr or '>200'):>7} {(ns or 0):>7.4f} {arrow:>8}  {change}")

# ==========================================================================
# 2. New candidates entering top-20 that weren't before
# ==========================================================================
print()
print(sep)
print("COMPARISON 2: NEW ENTRANTS IN TOP 20 (were not in old top-20)")
print(sep)
old_top20_ids = {row[1] for row in OLD_TOP20}
new_entrants = [(rc.rank, rc.candidate_id, rc.candidate.current_title,
                 rc.candidate.current_company, rc.score,
                 rc.candidate.features.get('f1_retrieval_domain_evidence',0),
                 rc.candidate.features.get('f9_assessment_composite',0),
                 rc.candidate.redrob_signals.skill_assessment_scores)
                for rc in ranked_new[:20]
                if rc.candidate_id not in old_top20_ids]

if new_entrants:
    print(f"{'Rank':>5} {'ID':>12} {'Title':<34} {'Co':<16} {'Score':>7} {'F1':>5} {'F9':>5}")
    print("-" * 100)
    for rank, cid, title, co, score, f1, f9, ass in new_entrants:
        has_assess = "YES" if ass else "NO"
        print(f"{rank:>5} {cid:>12} {title:<34} {co:<16} {score:>7.4f} {f1:>5.2f} {f9:>5.3f}  assess={has_assess}")
else:
    print("  No new entrants — same 20 candidates, different order.")

# ==========================================================================
# 3. Feature contribution change table
# ==========================================================================
FEAT_WEIGHTS_OLD = {
    'f1_retrieval_domain_evidence': 0.135,
    'f9_assessment_composite':      0.090,
    'f2_has_product_company':       0.080,
    'f3_ai_role_months':            0.075,
    'f13_ai_yoe_focused':           0.070,
    'f5_title_tier':                0.060,
    'f10_retrieval_skill_depth':    0.060,
    'f15_availability':             0.060,
    'f12_yoe_fit':                  0.050,
    'f18_external_validation':      0.050,
    'f16_response_reliability':     0.035,
    'f8_skill_duration_score':      0.030,
    'f14_tenure_stability':         0.030,
    'f20_geography_fit':            0.030,
    'f17_platform_engagement':      0.025,
    'f23_seniority_signal':         0.025,
    'f11_skill_trust':              0.020,
    'f19_notice_period':            0.020,
}

FEAT_WEIGHTS_NEW = {
    'f1_retrieval_domain_evidence': 0.160,
    'f9_assessment_composite':      0.110,
    'f2_has_product_company':       0.000,
    'f3_ai_role_months':            0.090,
    'f13_ai_yoe_focused':           0.080,
    'f5_title_tier':                0.060,
    'f10_retrieval_skill_depth':    0.090,
    'f15_availability':             0.075,
    'f12_yoe_fit':                  0.050,
    'f18_external_validation':      0.065,
    'f16_response_reliability':     0.035,
    'f8_skill_duration_score':      0.010,
    'f14_tenure_stability':         0.010,
    'f20_geography_fit':            0.030,
    'f17_platform_engagement':      0.025,
    'f23_seniority_signal':         0.015,
    'f11_skill_trust':              0.005,
    'f19_notice_period':            0.025,
}

top100_new = [rc.candidate for rc in ranked_new[:100]]

print()
print(sep)
print("COMPARISON 3: FEATURE CONTRIBUTION — OLD WEIGHTS vs NEW WEIGHTS (Top-100 averages)")
print(sep)
print(f"{'Feature':<40} {'OldW':>6} {'NewW':>6} {'dW':>6}  {'AvgF':>6} {'OldC':>8} {'NewC':>8} {'dC':>8}  {'Var%':>6} {'Impact'}")
print("-" * 115)

all_feats = sorted(set(list(FEAT_WEIGHTS_OLD.keys()) + list(FEAT_WEIGHTS_NEW.keys())))
for feat in sorted(all_feats, key=lambda f: -FEAT_WEIGHTS_NEW.get(f, 0)):
    w_old = FEAT_WEIGHTS_OLD.get(feat, 0)
    w_new = FEAT_WEIGHTS_NEW.get(feat, 0)
    dw = w_new - w_old
    vals = [c.features.get(feat, 0) for c in top100_new]
    avg_f = statistics.mean(vals)
    std_f = statistics.stdev(vals) if len(vals) > 1 else 0
    cv = std_f / avg_f * 100 if avg_f > 0 else 0
    c_old = w_old * avg_f
    c_new = w_new * avg_f
    dc = c_new - c_old
    dw_str = f"+{dw:.3f}" if dw > 0 else f"{dw:.3f}"
    dc_str = f"+{dc:.5f}" if dc > 0 else f"{dc:.5f}"
    impact = "BOOST" if dw > 0.01 else ("REDUCE" if dw < -0.01 else "same")
    if w_old == 0 and w_new == 0:
        continue
    print(f"{feat:<40} {w_old:>6.3f} {w_new:>6.3f} {dw_str:>6}  {avg_f:>6.4f} {c_old:>8.5f} {c_new:>8.5f} {dc_str:>8}  {cv:>5.1f}%  {impact}")

# ==========================================================================
# 4. F9 assessment impact: with vs without assessments (old floor vs new floor)
# ==========================================================================
print()
print(sep)
print("COMPARISON 4: ASSESSMENT FLOOR IMPACT (FIX-4)")
print(sep)
print("Assessment fallback: OLD=0.40  ->  NEW=0.25")
print()

no_assess_top = [c for c in top100_new if not c.redrob_signals.skill_assessment_scores]
has_assess_top = [c for c in top100_new if c.redrob_signals.skill_assessment_scores]

print(f"  Top-100 with assessments:    {len(has_assess_top)}")
print(f"  Top-100 without assessments: {len(no_assess_top)}")
print()
if no_assess_top:
    print(f"  {'ID':>12}  {'Title':<30}  {'OldF9':>7}  {'NewF9':>7}  {'Score':>7}  {'dScore_est':>10}")
    print("  " + "-" * 80)
    for c in sorted(no_assess_top, key=lambda x: -x.final_score)[:10]:
        old_f9_contrib = 0.090 * 0.40
        new_f9_contrib = 0.110 * 0.25
        delta = new_f9_contrib - old_f9_contrib
        print(f"  {c.candidate_id:>12}  {c.current_title:<30}  {0.40:>7.3f}  {0.25:>7.3f}  {c.final_score:>7.4f}  {delta:>+10.5f}")

# ==========================================================================
# 5. F23 seniority fix — before vs after for top-20
# ==========================================================================
print()
print(sep)
print("COMPARISON 5: SENIORITY SIGNAL FIX (FIX-3) — F23 values for top-20")
print(sep)
print("Before: included 'manager','director','vp','managed team','owned roadmap'")
print("After:  only technical leadership terms — 'senior','lead','staff','principal','tech lead',")
print("        'engineering manager','head of engineering','mentored','architected','designed system'")
print()
print(f"{'Rank':>5}  {'ID':>12}  {'Title':<34}  {'F23_new':>8}  {'Company'}")
print("-" * 90)
for rc in ranked_new[:20]:
    c = rc.candidate
    f23 = c.features.get('f23_seniority_signal', 0)
    print(f"{rc.rank:>5}  {rc.candidate_id:>12}  {c.current_title:<34}  {f23:>8.4f}  {c.current_company}")

# ==========================================================================
# 6. CV/Speech penalty check
# ==========================================================================
print()
print(sep)
print("COMPARISON 6: CV/SPEECH/ROBOTICS SPECIALIST PENALTY (FIX-5)")
print(sep)
CV_KEYWORDS = ["computer vision", "cv engineer", "speech", "robotics", "autonomous", "object detection"]
cv_candidates = []
for rc in ranked_new[:500]:
    c = rc.candidate
    title_lower = c.current_title_lower
    if any(kw in title_lower for kw in CV_KEYWORDS):
        f1 = c.features.get('f1_retrieval_domain_evidence', 0)
        n_retrieval = len(c.matched_retrieval_skills)
        penalty_fired = f1 < 0.20 and n_retrieval < 2
        cv_candidates.append((rc.rank, rc.candidate_id, c.current_title, rc.score, f1, n_retrieval, penalty_fired))

if cv_candidates:
    print(f"{'Rank':>5}  {'ID':>12}  {'Title':<30}  {'Score':>7}  {'F1':>5}  {'RetSkills':>9}  {'Penalty?'}")
    print("-" * 90)
    for rank, cid, title, score, f1, n_ret, fired in cv_candidates:
        pflag = "YES — 0.65x" if fired else "no"
        print(f"{rank:>5}  {cid:>12}  {title:<30}  {score:>7.4f}  {f1:>5.2f}  {n_ret:>9}  {pflag}")
else:
    print("  No CV/Speech/Robotics titles found in top 500.")

# ==========================================================================
# 7. Score distribution comparison
# ==========================================================================
print()
print(sep)
print("COMPARISON 7: SCORE DISTRIBUTION — NEW MODEL")
print(sep)
all_live_new = [c for c in candidates_new if not c.is_honeypot]
scores_new = sorted([c.final_score for c in all_live_new], reverse=True)
n = len(scores_new)
print(f"  Total live candidates:   {n}")
print(f"  Score max:               {scores_new[0]:.6f}")
print(f"  Score P90 (top 10%):     {scores_new[int(n*0.10)]:.6f}")
print(f"  Score P75:               {scores_new[int(n*0.25)]:.6f}")
print(f"  Score median:            {scores_new[n//2]:.6f}")
print(f"  Score P25:               {scores_new[int(n*0.75)]:.6f}")
print(f"  Score min:               {scores_new[-1]:.6f}")
print(f"  Mean:                    {statistics.mean(scores_new):.6f}")
print()
print("  Score bands:")
print(f"    > 0.80 (elite):       {sum(1 for s in scores_new if s > 0.80):>6}")
print(f"    0.60-0.80 (strong):   {sum(1 for s in scores_new if 0.60 < s <= 0.80):>6}")
print(f"    0.40-0.60 (moderate): {sum(1 for s in scores_new if 0.40 < s <= 0.60):>6}")
print(f"    0.20-0.40 (weak):     {sum(1 for s in scores_new if 0.20 < s <= 0.40):>6}")
print(f"    < 0.20 (noise):       {sum(1 for s in scores_new if s <= 0.20):>6}")

# ==========================================================================
# 8. NDCG quality estimate — top-10 precision
# ==========================================================================
print()
print(sep)
print("COMPARISON 8: ESTIMATED NDCG@10 QUALITY INDICATORS")
print(sep)
# Proxy for relevance: Tier-A title + product company + AI months > 12 + F1 > 0.2
def is_highly_relevant(c):
    return (c.features.get('f5_title_tier', 0) >= 1.0 and
            c.derived_has_product_company and
            c.derived_ai_role_months > 12 and
            c.features.get('f1_retrieval_domain_evidence', 0) > 0.15)

def is_relevant(c):
    return (c.features.get('f5_title_tier', 0) >= 0.75 and
            c.derived_has_product_company and
            c.derived_ai_role_months > 6)

top10_new = [rc.candidate for rc in ranked_new[:10]]
top10_highly = sum(1 for c in top10_new if is_highly_relevant(c))
top10_rel = sum(1 for c in top10_new if is_relevant(c))

# Old top-10 IDs from previous audit
OLD_TOP10_IDS = [row[1] for row in OLD_TOP20[:10]]
# We need to get old top-10 candidates from candidates_new by ID
old_top10_cands = [c for c in candidates_new if c.candidate_id in OLD_TOP10_IDS]
old_top10_highly = sum(1 for c in old_top10_cands if is_highly_relevant(c))
old_top10_rel = sum(1 for c in old_top10_cands if is_relevant(c))

print(f"  Relevance proxy: Tier-A title + product company + AI months>12 + F1>0.15")
print()
print(f"  {'Metric':<45} {'OLD':>6}  {'NEW':>6}")
print(f"  {'-'*58}")
print(f"  {'Top-10: highly relevant candidates':<45} {old_top10_highly:>6}  {top10_highly:>6}")
print(f"  {'Top-10: relevant candidates (P@10 proxy)':<45} {old_top10_rel:>6}  {top10_rel:>6}")
top20_new = [rc.candidate for rc in ranked_new[:20]]
top20_old_cands = [c for c in candidates_new if c.candidate_id in {row[1] for row in OLD_TOP20}]
top20_new_hr = sum(1 for c in top20_new if is_highly_relevant(c))
top20_old_hr = sum(1 for c in top20_old_cands if is_highly_relevant(c))
print(f"  {'Top-20: highly relevant candidates':<45} {top20_old_hr:>6}  {top20_new_hr:>6}")
print()
print(f"  Top-10 NEW candidates:")
for rc in ranked_new[:10]:
    c = rc.candidate
    tier = c.features.get('f5_title_tier', 0)
    f1 = c.features.get('f1_retrieval_domain_evidence', 0)
    ai_mo = c.derived_ai_role_months
    hr = is_highly_relevant(c)
    rel = is_relevant(c)
    qual = "HIGHLY_REL" if hr else ("RELEVANT" if rel else "BORDERLINE")
    print(f"    Rank {rc.rank:>2}: {rc.candidate_id} | {c.current_title:<30} | f1={f1:.2f} | ai_mo={ai_mo} | {qual}")

print()
print(f"Runtime: {elapsed_new:.2f}s for 10K candidates")
print(f"Projected 100K: {elapsed_new * 10:.0f}s ({elapsed_new * 10 / 60:.1f} min)")
print()
print("Done.")
