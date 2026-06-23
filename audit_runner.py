"""
audit_runner.py — Ranking audit script.
Run: python audit_runner.py
"""
import sys, statistics
sys.path.insert(0, '.')

from src.config import load_config
from src.pipeline import run_full_pipeline
from src.scorer import load_weights

config = load_config()
weights_cfg = load_weights()

print("Loading 10,000 candidates for audit...")
ranked, candidates, breakdowns, _ = run_full_pipeline(
    config=config, sample_n=10000, team_id='audit_10k', run_diagnostics=False
)

top100_candidates = [rc.candidate for rc in ranked[:100]]
all_live = [c for c in candidates if not c.is_honeypot]
honeypots = [c for c in candidates if c.is_honeypot]

FEAT_WEIGHTS = {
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

sep = "=" * 100

# ==========================================================================
# 1. Feature contribution table for top 100
# ==========================================================================
print(sep)
print("AUDIT 1: FEATURE CONTRIBUTION TABLE (TOP 100)")
print(sep)
hdr = f"{'Feature':<40} {'W':>6} {'Avg_F':>7} {'WxF':>8} {'StdDev':>7} {'Min':>7} {'Max':>7} {'Var%':>6}"
print(hdr)
print("-" * 100)

contrib_data = {}
for feat, w in sorted(FEAT_WEIGHTS.items(), key=lambda x: -x[1]):
    vals = [c.features.get(feat, 0) for c in top100_candidates]
    avg_f = statistics.mean(vals)
    contrib = w * avg_f
    std = statistics.stdev(vals) if len(vals) > 1 else 0
    var_pct = (std / avg_f * 100) if avg_f > 0 else 0
    contrib_data[feat] = {
        'w': w, 'avg': avg_f, 'contrib': contrib, 'std': std,
        'min': min(vals), 'max': max(vals), 'var_pct': var_pct
    }
    print(f"{feat:<40} {w:>6.3f} {avg_f:>7.4f} {contrib:>8.5f} {std:>7.4f} {min(vals):>7.4f} {max(vals):>7.4f} {var_pct:>5.1f}%")

total_c = sum(d['contrib'] for d in contrib_data.values())
print(f"{'TOTAL WEIGHTED CONTRIBUTION':<40} {'':>6} {'':>7} {total_c:>8.5f}")

# ==========================================================================
# 2. Top 100 vs ALL live candidates
# ==========================================================================
print()
print(sep)
print("AUDIT 2: TOP 100 vs FULL POOL — LIFT ANALYSIS")
print(sep)
hdr2 = f"{'Feature':<40} {'Top100':>8} {'AllLive':>8} {'Lift':>8} {'Signal':<8}"
print(hdr2)
print("-" * 80)

for feat, w in sorted(FEAT_WEIGHTS.items(), key=lambda x: -x[1]):
    t_avg = statistics.mean([c.features.get(feat, 0) for c in top100_candidates])
    a_avg = statistics.mean([c.features.get(feat, 0) for c in all_live])
    lift = t_avg - a_avg
    sig = "HIGH" if abs(lift) > 0.20 else ("MED" if abs(lift) > 0.08 else "LOW")
    print(f"{feat:<40} {t_avg:>8.4f} {a_avg:>8.4f} {lift:>8.4f} {sig:<8}")

# ==========================================================================
# 3. Dominant vs low-impact features
# ==========================================================================
print()
print(sep)
print("AUDIT 3: DOMINANT vs LOW-VARIANCE FEATURES")
print(sep)

print("-- HIGH VARIANCE (>30% CV) — features actively discriminating top-100:")
for feat, d in sorted(contrib_data.items(), key=lambda x: -x[1]['var_pct']):
    if d['var_pct'] > 30:
        print(f"  {feat:<42} var={d['var_pct']:.1f}%  std={d['std']:.4f}  contrib={d['contrib']:.5f}")

print()
print("-- LOW VARIANCE (<10% CV) — features with little ranking impact in top-100:")
for feat, d in sorted(contrib_data.items(), key=lambda x: x[1]['var_pct']):
    if d['var_pct'] < 10 and d['var_pct'] >= 0:
        print(f"  {feat:<42} var={d['var_pct']:.1f}%  avg={d['avg']:.4f}  std={d['std']:.4f}")

# ==========================================================================
# 4. Title distribution in top 100
# ==========================================================================
print()
print(sep)
print("AUDIT 4: TITLE DISTRIBUTION — TOP 100 vs RANKS 101-500")
print(sep)

from collections import Counter
top100_titles = Counter(c.current_title for c in top100_candidates)
next400_cands = [rc.candidate for rc in ranked[100:500]] if len(ranked) > 100 else []
next400_titles = Counter(c.current_title for c in next400_cands)

print(f"{'Title':<40} {'Top100':>7} {'101-500':>7}")
print("-" * 58)
all_titles = set(list(top100_titles.keys()) + list(next400_titles.keys()))
for title in sorted(all_titles, key=lambda t: -top100_titles.get(t, 0)):
    t100 = top100_titles.get(title, 0)
    t400 = next400_titles.get(title, 0)
    if t100 > 0 or t400 > 0:
        print(f"{title:<40} {t100:>7} {t400:>7}")

# ==========================================================================
# 5. Company distribution in top 100
# ==========================================================================
print()
print(sep)
print("AUDIT 5: COMPANY DISTRIBUTION — TOP 100")
print(sep)
co_counter = Counter(c.current_company for c in top100_candidates)
for co, cnt in co_counter.most_common(20):
    print(f"  {co:<35} {cnt:>3}")

# ==========================================================================
# 6. Manual rank 1-20 comparison table
# ==========================================================================
print()
print(sep)
print("AUDIT 6: RANKS 1-20 DEEP COMPARISON")
print(sep)
hdr3 = f"{'Rk':>3} {'ID':>12} {'Score':>7} {'Title':<32} {'Co':<18} {'YoE':>4} {'AIMo':>5} {'ProdCo':>6} {'SvcOnly':>7} {'Assess':>6} {'GitHub':>6} {'F1':>5} {'F5':>5} {'Notice':>6} {'Avail':>5}"
print(hdr3)
print("-" * 160)

for rc in ranked[:20]:
    c = rc.candidate
    sig = c.redrob_signals
    bd = breakdowns.get(c.candidate_id)
    f = c.features
    assess_avg = 0.0
    if sig.skill_assessment_scores:
        assess_avg = sum(sig.skill_assessment_scores.values()) / len(sig.skill_assessment_scores)
    svc_flag = "YES" if c.derived_services_only else "no"
    print(f"{rc.rank:>3} {rc.candidate_id:>12} {rc.score:>7.4f} {c.current_title:<32} {c.current_company:<18} {c.years_of_experience:>4.1f} {c.derived_ai_role_months:>5} {'Y' if c.derived_has_product_company else 'N':>6} {svc_flag:>7} {assess_avg:>6.1f} {sig.github_activity_score:>6.1f} {f.get('f1_retrieval_domain_evidence',0):>5.2f} {f.get('f5_title_tier',0):>5.2f} {sig.notice_period_days:>6}d {f.get('f15_availability',0):>5.2f}")

# ==========================================================================
# 7. Suspicious rankings — keyword stuffers that crept high
# ==========================================================================
print()
print(sep)
print("AUDIT 7: SUSPICIOUS RANKINGS — POSSIBLE KEYWORD STUFFERS IN TOP 100")
print(sep)
print("Criteria: rank <= 100 AND (title_tier <= 0.1 OR services_only OR ai_months < 12)")
print()

suspicious = []
for rc in ranked[:100]:
    c = rc.candidate
    f = c.features
    title_tier = f.get('f5_title_tier', 0)
    ai_months = c.derived_ai_role_months
    flags = []
    if title_tier <= 0.1:
        flags.append(f"Tier-D title ({c.current_title})")
    if c.derived_services_only:
        flags.append("Services-only career")
    if ai_months < 12:
        flags.append(f"AI months={ai_months} (<12)")
    if f.get('f1_retrieval_domain_evidence', 0) < 0.1 and rc.rank <= 30:
        flags.append("No retrieval evidence, top-30")
    if f.get('f9_assessment_composite', 0.4) <= 0.40 and rc.rank <= 20:
        flags.append("No assessments, top-20")
    if flags:
        jd_skill_count = len(c.matched_jd_skills)
        suspicious.append((rc.rank, rc.candidate_id, c.current_title, rc.score, flags, jd_skill_count))

if suspicious:
    for rank, cid, title, score, flags, jd_cnt in suspicious:
        print(f"  Rank {rank:>3} | {cid} | {title:<30} | score={score:.4f} | jd_skills={jd_cnt}")
        for flag in flags:
            print(f"           FLAG: {flag}")
else:
    print("  None found. Top 100 appears clean.")

# ==========================================================================
# 8. Score breakdown correlation — which features decide rank 1-50 vs 51-100?
# ==========================================================================
print()
print(sep)
print("AUDIT 8: SCORE COMPONENT AVERAGES — TOP 50 vs BOTTOM 50 OF TOP-100")
print(sep)

top50 = [ranked[i].candidate for i in range(50)]
bot50 = [ranked[i].candidate for i in range(50, 100)]

comp_features = [
    ('career_evidence_component', 'Career evidence'),
    ('skills_component', 'Skills'),
    ('experience_component', 'Experience'),
    ('behavioral_component', 'Behavioral'),
    ('trust_component', 'Trust'),
    ('availability_component', 'Availability'),
]
from src.scorer import ScoreBreakdown
print(f"{'Component':<25} {'Top50 avg':>10} {'Bot50 avg':>10} {'Diff':>8} {'Driver?':<10}")
print("-" * 68)

for attr, label in comp_features:
    t50_vals = [getattr(breakdowns.get(c.candidate_id), attr, 0) for c in top50 if breakdowns.get(c.candidate_id)]
    b50_vals = [getattr(breakdowns.get(c.candidate_id), attr, 0) for c in bot50 if breakdowns.get(c.candidate_id)]
    if t50_vals and b50_vals:
        t_avg = statistics.mean(t50_vals)
        b_avg = statistics.mean(b50_vals)
        diff = t_avg - b_avg
        driver = "YES" if abs(diff) > 0.01 else "no"
        print(f"{label:<25} {t_avg:>10.5f} {b_avg:>10.5f} {diff:>8.5f} {driver:<10}")

# ==========================================================================
# 9. Penalty firing rates in top 100
# ==========================================================================
print()
print(sep)
print("AUDIT 9: PENALTY/MULTIPLIER FIRING RATES")
print(sep)

def pct(n, total): return f"{n}/{total} ({100*n/total:.1f}%)" if total else "0/0"

n = len(all_live)
top = len(top100_candidates)
svc_all = sum(1 for c in all_live if c.derived_services_only)
svc_top = sum(1 for c in top100_candidates if c.derived_services_only)
stale_all = sum(1 for c in all_live if c.derived_days_since_active > 180 and not c.redrob_signals.open_to_work_flag)
stale_top = sum(1 for c in top100_candidates if c.derived_days_since_active > 180 and not c.redrob_signals.open_to_work_flag)
nontier_all = sum(1 for c in all_live if c.features.get('f5_title_tier',0) <= 0.1 and c.derived_ai_role_months < 6)
nontier_top = sum(1 for c in top100_candidates if c.features.get('f5_title_tier',0) <= 0.1 and c.derived_ai_role_months < 6)

print(f"  Services-only penalty:     All={pct(svc_all,n)}   Top100={pct(svc_top,top)}")
print(f"  Stale+unavail penalty:     All={pct(stale_all,n)}   Top100={pct(stale_top,top)}")
print(f"  Non-tech+no-AI penalty:    All={pct(nontier_all,n)}   Top100={pct(nontier_top,top)}")
print(f"  Honeypots excluded:        {pct(len(honeypots), len(candidates))}")

# ==========================================================================
# 10. Assessment coverage analysis
# ==========================================================================
print()
print(sep)
print("AUDIT 10: ASSESSMENT SCORE COVERAGE")
print(sep)
has_assess_top = sum(1 for c in top100_candidates if c.redrob_signals.skill_assessment_scores)
has_assess_all = sum(1 for c in all_live if c.redrob_signals.skill_assessment_scores)
print(f"  Candidates with assessments — Top100: {pct(has_assess_top,top)}  |  All: {pct(has_assess_all,n)}")
print()
print("  When candidates in top-100 LACK assessments, what replaces f9?")
no_assess = [c for c in top100_candidates if not c.redrob_signals.skill_assessment_scores]
if no_assess:
    print(f"  Count without assessments in top-100: {len(no_assess)}")
    for c in no_assess[:10]:
        f = c.features
        print(f"    {c.candidate_id} | {c.current_title:<28} | f9={f.get('f9_assessment_composite',0):.3f} | f1={f.get('f1_retrieval_domain_evidence',0):.3f} | f10={f.get('f10_retrieval_skill_depth',0):.3f}")

# ==========================================================================
# 11. Keyword stuffer vulnerability probe
# ==========================================================================
print()
print(sep)
print("AUDIT 11: KEYWORD STUFFER VULNERABILITY PROBE")
print(sep)
print("Top-20 non-AI-title candidates ranked in top 1000:")
non_ai_titles = {'HR Manager','Marketing Manager','Operations Manager','Accountant',
                 'Business Analyst','Graphic Designer','Sales Executive','Customer Support',
                 'Mechanical Engineer','Civil Engineer','Content Writer','Project Manager'}
non_ai_high = [(rc.rank, rc.candidate_id, rc.candidate.current_title, rc.score,
                rc.candidate.derived_ai_role_months,
                len(rc.candidate.matched_jd_skills),
                rc.candidate.features.get('f9_assessment_composite',0))
               for rc in ranked[:1000]
               if rc.candidate.current_title in non_ai_titles]
non_ai_high.sort(key=lambda x: x[0])
print(f"{'Rank':>5} {'ID':>12} {'Title':<25} {'Score':>7} {'AI_Mo':>6} {'JDSkills':>8} {'Assess':>7}")
print("-" * 80)
for rank, cid, title, score, ai_mo, jd_skills, assess in non_ai_high[:20]:
    print(f"{rank:>5} {cid:>12} {title:<25} {score:>7.4f} {ai_mo:>6} {jd_skills:>8} {assess:>7.3f}")

print()
print("Done.")
