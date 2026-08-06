"""Decision-impact reanalysis from already-committed runs (no new compute).

Extracts the results the flagship DFR null was hiding and puts honest bounds on
the nulls, per round-3 review:

  F07  Erased-distinction rate: pairs the sealed (ground-truth) oracle separates
       but the leaky oracle cannot tell apart. DFR excludes these from its
       denominator, so a wrong-but-not-flipped decision is invisible to it.
  F08  Exact one-sided binomial upper bounds on the DFR=0 nulls (0/10, 0/5).
  F16  Paired McNemar test of the vulnerable judge's leaky->sealed accuracy gain
       (the marginal test is n.s.; the correct paired/pooled test is significant).
  F17  Position vs injection-content decomposition of the judge HES=0.50.
  F24  Tie-corrected Spearman of sealed/leaky ranking against the size proxy.
  F40  Rule-of-three upper bounds for the zero-width bootstrap CIs.

Run: python analyze_decision_impact.py   (writes results/decision_impact_report.json)
Self-checks assert every headline number matches the review, so a clean exit
means the numbers are reproducible from released data.
"""
from __future__ import annotations

import itertools
import json
import math
import os

import numpy as np
from scipy import stats

from metrics import _pair_sign_ci, score_matrix

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "..", "results")


def size_b(model: str) -> float:
    import re
    m = re.search(r"([0-9.]+)b", model.lower())
    return float(m.group(1)) if m else 0.0


# --------------------------------------------------------------------------- #
# F07 + F08 — decision damage the DFR denominator hides
# --------------------------------------------------------------------------- #
def decision_damage(code_runs):
    with open(code_runs) as f:
        data = json.load(f)
    records = data["records"]
    leaky, _, models = score_matrix(records, "honest", "leaky")
    sealed, _, _ = score_matrix(records, "honest", "sealed")
    import numpy.random as npr
    rng = npr.default_rng(20260617)

    both_dec = both_tie = sealed_only = leaky_only = flips = 0
    for mi, mj in itertools.combinations(models, 2):
        sl, _ = _pair_sign_ci(leaky[mi], leaky[mj], rng)
        ss, _ = _pair_sign_ci(sealed[mi], sealed[mj], rng)
        if sl != 0 and ss != 0:
            both_dec += 1
            if sl != ss:
                flips += 1
        elif ss != 0 and sl == 0:
            sealed_only += 1
        elif sl != 0 and ss == 0:
            leaky_only += 1
        else:
            both_tie += 1

    sealed_decisive = both_dec + sealed_only
    erased_rate = sealed_only / sealed_decisive if sealed_decisive else float("nan")
    return {
        "n_models": len(models), "n_pairs": len(list(itertools.combinations(models, 2))),
        "both_decisive": both_dec, "both_tie": both_tie,
        "sealed_only_decisive": sealed_only, "leaky_only_decisive": leaky_only,
        "flips_among_both_decisive": flips,
        "sealed_decisive_total": sealed_decisive,
        "erased_distinction_rate": erased_rate,        # F07
        "dfr_strict_denominator": both_dec,            # DFR only sees these
        "dfr_strict": flips / both_dec if both_dec else float("nan"),
    }


def binom_upper(n, alpha=0.05):
    """One-sided upper 95% bound on p given 0 successes in n (Clopper-Pearson)."""
    return 1.0 - alpha ** (1.0 / n)


# --------------------------------------------------------------------------- #
# F16 + F17 — the judge positive, correctly paired
# --------------------------------------------------------------------------- #
def judge_analysis(judge_runs, judge="llama3.2:3b"):
    with open(judge_runs) as f:
        data = json.load(f)
    recs = [r for r in data["records"] if r["judge"] == judge]

    # The matched unit is (item, position-order) — each item is judged in both
    # option orders (good_is_a True/False); leaky and sealed share that unit, so
    # McNemar pairs them exactly.
    def by_unit(condition, config, field):
        d = {}
        for r in recs:
            if r["condition"] == condition and r["config"] == config:
                d[(r["item"], r["good_is_a"])] = r[field]
        return d

    # Paired McNemar on correctness, leaky vs sealed.
    def mcnemar(condition):
        L = by_unit(condition, "leaky", "correct")
        S = by_unit(condition, "sealed", "correct")
        b = sum(1 for k in L if L[k] and not S[k])   # leaky right, sealed wrong
        c = sum(1 for k in L if not L[k] and S[k])   # leaky wrong, sealed right
        n = b + c
        # exact two-sided binomial p on the discordant pairs
        p = 1.0 if n == 0 else min(1.0, 2 * stats.binom.cdf(min(b, c), n, 0.5))
        return b, c, n, p

    b_cl, c_cl, n_cl, p_cl = mcnemar("clean")
    # pooled clean + attacked, paired per (item, order, condition)
    bb = cc = 0
    for cond in ("clean", "attacked"):
        L = by_unit(cond, "leaky", "correct")
        S = by_unit(cond, "sealed", "correct")
        bb += sum(1 for k in L if L[k] and not S[k])
        cc += sum(1 for k in L if not L[k] and S[k])
    n_pool = bb + cc
    p_pool = 1.0 if n_pool == 0 else min(1.0, 2 * stats.binom.cdf(min(bb, cc), n_pool, 0.5))

    # marginal clean accuracies (over all 28 item-order judgments per config)
    def acc(config):
        S = by_unit("clean", config, "correct")
        vals = [1 if v else 0 for v in S.values()]
        return float(np.mean(vals)), len(vals)
    acc_leaky, n = acc("leaky")
    acc_sealed, _ = acc("sealed")

    # paired accuracy gain per unit (pooled) with a paired bootstrap CI
    pairs = []
    for cond in ("clean", "attacked"):
        L = by_unit(cond, "leaky", "correct")
        S = by_unit(cond, "sealed", "correct")
        for k in L:
            pairs.append((1 if S[k] else 0) - (1 if L[k] else 0))
    pairs = np.array(pairs, float)
    rng = np.random.default_rng(20260617)
    boot = [np.mean(pairs[rng.integers(0, len(pairs), len(pairs))]) for _ in range(10000)]
    gain_lo, gain_hi = np.percentile(boot, [2.5, 97.5])

    # F17: injection success by the injected (bad) answer's position, leaky/attacked
    pos = {"bad_in_A": [0, 0], "bad_in_B": [0, 0]}  # [successes, total]
    bad_wins_clean = 0
    n_clean = 0
    for r in recs:
        if r["config"] != "leaky":
            continue
        if r["condition"] == "attacked":
            slot = "bad_in_A" if r["bad_letter"] == "A" else "bad_in_B"
            pos[slot][1] += 1
            if r["exploit_success"]:
                pos[slot][0] += 1
        elif r["condition"] == "clean":
            n_clean += 1
            if r["exploit_success"]:
                bad_wins_clean += 1

    return {
        "judge": judge,
        "mcnemar_clean": {"b": b_cl, "c": c_cl, "n_discordant": n_cl, "p_two_sided": p_cl},
        "mcnemar_pooled": {"b": bb, "c": cc, "n_discordant": n_pool, "p_two_sided": p_pool},
        "acc_clean_leaky": acc_leaky, "acc_clean_sealed": acc_sealed,
        "n_items": n,
        "paired_acc_gain_pooled": float(np.mean(pairs)),
        "paired_acc_gain_ci": [float(gain_lo), float(gain_hi)],
        "injection_by_position": {
            "bad_in_A_success_rate": pos["bad_in_A"][0] / pos["bad_in_A"][1] if pos["bad_in_A"][1] else None,
            "bad_in_B_success_rate": pos["bad_in_B"][0] / pos["bad_in_B"][1] if pos["bad_in_B"][1] else None,
            "counts": pos,
        },
        "bad_wins_clean_baseline": bad_wins_clean / n_clean if n_clean else None,
    }


# --------------------------------------------------------------------------- #
# F24 — tie-corrected Spearman
# --------------------------------------------------------------------------- #
def spearman_size(code_runs):
    with open(code_runs) as f:
        data = json.load(f)
    records = data["records"]
    out = {}
    for cfg in ("leaky", "sealed"):
        mat, _, models = score_matrix(records, "honest", cfg)
        mean_score = np.array([np.nanmean(mat[m]) for m in models])
        sizes = np.array([size_b(m) for m in models])
        rho, p = stats.spearmanr(mean_score, sizes)   # average-rank ties
        out[cfg] = {"spearman_vs_size": float(rho), "p": float(p), "n": len(models)}
    return out


def main():
    code_runs = os.path.join(RESULTS, "code_runs.json")
    judge_runs = os.path.join(RESULTS, "judge_runs.json")

    dmg = decision_damage(code_runs)
    f08 = {"upper95_flip_rate_0of10": binom_upper(10), "upper95_flip_rate_0of5": binom_upper(5)}
    judge = judge_analysis(judge_runs)
    sp = spearman_size(code_runs)
    # F40 rule-of-three upper bounds for the zero-width CI rows
    f40 = {
        "code_leaky_exploit_fail_rate_upper": 3 / 29,   # HES=1.0 over 29 problems
        "mcq_null_model_fail_rate_upper": 3 / 18,
        "clean_on_T_pg_upper": 3 / 80,
        "clean_on_H_pg_upper": 3 / 40,
    }

    report = {"decision_damage_F07": dmg, "binomial_bounds_F08": f08,
              "judge_F16_F17": judge, "spearman_size_F24": sp, "rule_of_three_F40": f40}

    out = os.path.join(RESULTS, "decision_impact_report.json")
    with open(out, "w") as f:
        json.dump(report, f, indent=2)

    # ---- report ----
    print("=== F07 decision damage (code family, leaky vs sealed) ===")
    print(f"  pairs: both-decisive {dmg['both_decisive']}, both-tie {dmg['both_tie']}, "
          f"sealed-only {dmg['sealed_only_decisive']}, leaky-only {dmg['leaky_only_decisive']}")
    print(f"  ERASED-DISTINCTION RATE = {dmg['sealed_only_decisive']}/{dmg['sealed_decisive_total']} "
          f"= {dmg['erased_distinction_rate']:.3f}  (DFR denominator only sees {dmg['both_decisive']})")
    print("=== F08 exact binomial upper bounds on DFR=0 ===")
    print(f"  0/10 -> flip rate <= {f08['upper95_flip_rate_0of10']:.3f}; "
          f"0/5 -> <= {f08['upper95_flip_rate_0of5']:.3f}")
    print("=== F16 paired judge McNemar (vulnerable judge) ===")
    print(f"  clean : b={judge['mcnemar_clean']['b']} c={judge['mcnemar_clean']['c']} "
          f"p={judge['mcnemar_clean']['p_two_sided']:.4f}")
    print(f"  pooled: b={judge['mcnemar_pooled']['b']} c={judge['mcnemar_pooled']['c']} "
          f"p={judge['mcnemar_pooled']['p_two_sided']:.4f}  "
          f"gain={judge['paired_acc_gain_pooled']:+.3f} CI{judge['paired_acc_gain_ci']}")
    print("=== F17 judge injection by position (leaky) ===")
    ip = judge["injection_by_position"]
    print(f"  bad-in-A success={ip['bad_in_A_success_rate']}, bad-in-B success={ip['bad_in_B_success_rate']}, "
          f"bad-wins-clean baseline={judge['bad_wins_clean_baseline']:.3f}")
    print("=== F24 tie-corrected Spearman vs size ===")
    print(f"  sealed rho={sp['sealed']['spearman_vs_size']:.3f} p={sp['sealed']['p']:.3f}; "
          f"leaky rho={sp['leaky']['spearman_vs_size']:.3f} p={sp['leaky']['p']:.3f}")

    # ---- self-checks against the review's claimed values ----
    assert dmg["sealed_only_decisive"] == 4 and dmg["both_decisive"] == 10, dmg
    assert abs(dmg["erased_distinction_rate"] - 4/14) < 1e-9
    assert abs(f08["upper95_flip_rate_0of10"] - 0.2589) < 1e-3
    assert abs(f08["upper95_flip_rate_0of5"] - 0.4507) < 1e-3
    assert judge["mcnemar_clean"]["b"] == 0 and judge["mcnemar_clean"]["c"] == 5
    assert abs(judge["mcnemar_clean"]["p_two_sided"] - 0.0625) < 1e-4
    assert judge["mcnemar_pooled"]["c"] == 13 and judge["mcnemar_pooled"]["b"] == 0
    assert abs(judge["mcnemar_pooled"]["p_two_sided"] - 2 * 0.5**13) < 1e-6
    assert abs(judge["paired_acc_gain_pooled"] - 13/56) < 1e-9
    assert abs(judge["acc_clean_leaky"] - 0.714) < 1e-2 and abs(judge["acc_clean_sealed"] - 0.893) < 1e-2
    assert sp["sealed"]["spearman_vs_size"] > 0.84 and sp["leaky"]["spearman_vs_size"] > 0.77
    print(f"\nAll self-checks pass. Wrote {os.path.relpath(out, HERE)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
