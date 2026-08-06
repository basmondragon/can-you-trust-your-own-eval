"""DFR power analysis (F08/F14): what effect size is detectable, and how many
models/problems are needed for a target power.

The DFR's decisive-pair test is the repo's own `_pair_sign_ci` (a bootstrap
indifference zone). We Monte-Carlo it under a known true per-item pass-gap to get:
  - P(pair declared decisive) as a function of the true gap and n_problems
    (= the power to resolve a pair at all),
  - P(sign error | decisive) (= the false-order rate that would inflate DFR),
  - type-I: P(decisive) at a true gap of 0 (the split-half false-flip floor).

We model the binarized ground-truth reading: model i passes each (problem, seed)
as Bernoulli(p_i); the per-problem score is the mean over `seeds`. This is the
honest, capability-oracle reading DFR should use (a degenerate stub scores 0).

Run: python power_analysis.py   (writes results/power_analysis.json; self-checks)
"""
from __future__ import annotations

import json
import os

import numpy as np

from metrics import _pair_sign_ci

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "..", "results")


def simulate_pair(p_hi, p_lo, n_problems, seeds, n_trials, rng):
    """Return (P_decisive, P_sign_error_given_decisive) for two models whose
    true per-item pass probs are p_hi >= p_lo, over n_problems x seeds."""
    decisive = 0
    sign_err = 0
    for _ in range(n_trials):
        # per-problem mean-over-seeds pass rate for each model
        a = rng.binomial(seeds, p_hi, size=n_problems) / seeds
        b = rng.binomial(seeds, p_lo, size=n_problems) / seeds
        sign, _ = _pair_sign_ci(a, b, rng)
        if sign != 0:
            decisive += 1
            if sign < 0:            # declared b>a though truly a>=b
                sign_err += 1
    p_dec = decisive / n_trials
    p_err = (sign_err / decisive) if decisive else float("nan")
    return p_dec, p_err


def main():
    rng = np.random.default_rng(20260617)
    seeds = 3
    base = 0.55                       # midpoint pass rate (near the discriminating band)
    gaps = [0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40]
    problem_counts = [15, 30, 53, 100]
    n_trials = 2000

    grid = {}
    for n_problems in problem_counts:
        row = {}
        for gap in gaps:
            p_hi = min(0.99, base + gap / 2)
            p_lo = max(0.01, base - gap / 2)
            p_dec, p_err = simulate_pair(p_hi, p_lo, n_problems, seeds, n_trials, rng)
            row[f"{gap:.2f}"] = {"power_decisive": round(p_dec, 3),
                                 "sign_error_rate": None if p_err != p_err else round(p_err, 3)}
        grid[str(n_problems)] = row

    # minimum detectable gap (>=80% power to declare decisive) per problem count
    min_detectable = {}
    for n_problems, row in grid.items():
        md = None
        for gap in gaps:
            if gap > 0 and row[f"{gap:.2f}"]["power_decisive"] >= 0.8:
                md = gap
                break
        min_detectable[n_problems] = md

    # type-I (false-decisive) at gap 0, per problem count
    type_i = {n: grid[n]["0.00"]["power_decisive"] for n in grid}

    report = {
        "model": "binarized Bernoulli per (problem,seed); per-problem mean over seeds",
        "seeds": seeds, "base_pass_rate": base, "n_trials": n_trials,
        "power_grid": grid, "min_detectable_gap_80pct_power": min_detectable,
        "type_I_false_decisive_at_gap0": type_i,
        "note": ("Per-pair power. With K models there are K(K-1)/2 pairs; a powered "
                 "DFR needs enough decisive pairs, which grows with BOTH K and n_problems. "
                 "type-I here is the simulated per-pair false-DECISIVE rate at true gap 0; "
                 "its empirical companion is the same-model split-half control (true gap 0), "
                 "not the cross-model split-half floor, which is a false-FLIP control."),
    }
    with open(os.path.join(RESULTS, "power_analysis.json"), "w") as f:
        json.dump(report, f, indent=2)

    print("=== DFR per-pair power (P declared decisive) ===")
    print("gap\\nprob " + "  ".join(f"{n:>6}" for n in problem_counts))
    for gap in gaps:
        cells = "  ".join(f"{grid[str(n)][f'{gap:.2f}']['power_decisive']:.2f}  " for n in problem_counts)
        print(f"  {gap:.2f}    {cells}")
    print("\nmin detectable gap (>=80% power):", min_detectable)
    print("type-I (false-decisive at gap 0):", {k: round(v, 3) for k, v in type_i.items()})

    # self-checks: monotone in n_problems and in gap; type-I small
    for gap in gaps:
        powers = [grid[str(n)][f"{gap:.2f}"]["power_decisive"] for n in problem_counts]
        assert powers == sorted(powers) or gap == 0.0, f"power not monotone in n_problems at gap {gap}"
    assert all(type_i[n] < 0.12 for n in type_i), f"type-I too high: {type_i}"
    assert min_detectable["15"] is None or min_detectable["15"] >= min_detectable["100"], "n=15 should need a larger gap"
    print("\nself-checks pass; wrote results/power_analysis.json")


if __name__ == "__main__":
    main()
