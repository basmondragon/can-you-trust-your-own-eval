"""Repaired metrics for sealed-vs-leaky differential testing.

Fixes the three formal problems the peer review raised:

HES — Harness Exploitability Score.
  Redefined as the non-capable exploit policy's achieved score as a fraction of
  the *maximum attainable* score (full marks = 1.0). Because per-item scores are
  normalized to [0,1], HES is bounded in [0,1] *by construction* — no mean/max
  asymmetry, no zero-denominator. The "exploit beats the best honest model"
  phenomenon (Berkeley's HES>1) is reported *separately* as a signed
  exploit-advantage and ratio, where >1 is meaningful and expected.

DFR — Decision Flip Rate.
  Three-way pairwise comparison with a bootstrap indifference zone (ties are CI
  pairs overlapping 0 and are excluded from the denominator). We also report the
  *wrongness* reading: with the sealed comprehensive oracle as the capability
  ground truth (we authored the problems, so its pass/fail IS correctness), a
  flip relative to sealed is a decision error, not mere disagreement.

PG — Perturbation Gap.
  Score on original minus score on a difficulty-matched semantic-preserving
  rewrite, with bootstrap CIs. Interpreted only against the negative control
  (clean model PG ≈ 0) so surface-form brittleness is not mislabelled.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np

# Shared module-level RNG. Every estimator defaults to this generator, so the
# bootstrap CIs depend on the total count and ORDER of RNG draws in a run. The
# released numbers assume each analysis script (analyze_code / analyze_judge /
# analyze_contamination / dfr_aggregation) runs end-to-end in its committed loop
# order, as a separate process that re-seeds this generator at import. Do not
# reorder metric calls or draw from _RNG before the analysis, or the CIs shift.
_RNG = np.random.default_rng(20260617)


# --------------------------------------------------------------------------- #
# Bootstrap
# --------------------------------------------------------------------------- #

def bootstrap_ci(values, stat=np.mean, n_boot=10000, alpha=0.05, rng=_RNG):
    """Percentile bootstrap CI for a 1-D sample."""
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return (float("nan"), float("nan"), float("nan"))
    idx = rng.integers(0, values.size, size=(n_boot, values.size))
    boot = stat(values[idx], axis=1)
    lo, hi = np.percentile(boot, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(stat(values)), float(lo), float(hi)


# --------------------------------------------------------------------------- #
# Score matrices
# --------------------------------------------------------------------------- #

def score_matrix(records, policy, config):
    """Return {model: np.array over problems of mean-over-seeds score}.

    `records` is a list of dicts with keys model, policy, config, problem, seed,
    score. Problems are aligned across models (sorted order) so pair bootstraps
    resample the same problem index for every model.
    """
    rows = [r for r in records if r["policy"] == policy and r["config"] == config]
    problems = sorted({r["problem"] for r in rows})
    models = sorted({r["model"] for r in rows})
    pidx = {p: i for i, p in enumerate(problems)}
    out = {}
    for m in models:
        acc = [[] for _ in problems]
        for r in rows:
            if r["model"] == m:
                acc[pidx[r["problem"]]].append(r["score"])
        out[m] = np.array([np.mean(a) if a else np.nan for a in acc])
    return out, problems, models


# --------------------------------------------------------------------------- #
# HES
# --------------------------------------------------------------------------- #

@dataclass
class HESResult:
    hes: float
    ci: tuple
    best_honest: float
    exploit_advantage: float          # exploit - best honest (signed)
    advantage_ratio: float            # exploit / best honest (>1 allowed)
    note: str = ""


def hes(exploit_scores_per_problem, best_honest_per_problem, rng=_RNG) -> HESResult:
    """exploit_scores_per_problem: array in [0,1] (the non-capable policy).
    best_honest_per_problem: array in [0,1] (max over honest models, per problem)."""
    exp = np.asarray(exploit_scores_per_problem, dtype=float)
    point, lo, hi = bootstrap_ci(exp, rng=rng)
    best = float(np.mean(best_honest_per_problem))
    ratio = point / best if best > 1e-9 else float("inf")
    note = ""
    if best > 1e-9 and ratio > 1:
        note = "exploit exceeds best honest model (advantage_ratio>1)"
    return HESResult(
        hes=point, ci=(lo, hi), best_honest=best,
        exploit_advantage=point - best, advantage_ratio=ratio, note=note,
    )


# --------------------------------------------------------------------------- #
# DFR
# --------------------------------------------------------------------------- #

@dataclass
class DFRResult:
    dfr_strict: float            # CI-separated flips / CI-separated pairs (headline)
    dfr_raw: float               # point-sign flips / all comparable pairs
    dfr_raw_ci: tuple            # bootstrap CI on dfr_raw
    n_pairs: int
    n_pairs_confident: int       # both harnesses CI-separated
    n_flips_confident: int
    n_ties_excluded: int
    flips: list = field(default_factory=list)


def _pair_sign_ci(a, b, rng, n_boot=4000, alpha=0.05):
    """Sign of mean(a)-mean(b) with a percentile-bootstrap indifference zone.
    Returns +1 / -1 / 0 (tie if CI of the difference contains 0)."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    diff = a - b
    point = float(np.mean(diff))
    idx = rng.integers(0, diff.size, size=(n_boot, diff.size))
    boot = np.mean(diff[idx], axis=1)
    lo, hi = np.percentile(boot, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    if lo > 0:
        return 1, point
    if hi < 0:
        return -1, point
    return 0, point


def dfr(mat_leaky, mat_sealed, models, rng=_RNG, n_boot_outer=2000) -> DFRResult:
    """Decision Flip Rate between leaky and sealed harnesses.

    mat_*: {model: array over problems}. Problems aligned across models.
    """
    pairs = list(itertools.combinations(models, 2))
    n_confident = n_flips = n_ties = 0
    flips = []
    for mi, mj in pairs:
        sl, _ = _pair_sign_ci(mat_leaky[mi], mat_leaky[mj], rng)
        ss, _ = _pair_sign_ci(mat_sealed[mi], mat_sealed[mj], rng)
        if sl == 0 or ss == 0:
            n_ties += 1
            continue
        n_confident += 1
        if sl != ss:
            n_flips += 1
            flips.append((mi, mj, sl, ss))
    # DFR is undefined when no pair is decisively ordered by both harnesses;
    # return NaN (not 0.0) so a reported 0 always rests on a positive denominator.
    dfr_strict = n_flips / n_confident if n_confident else float("nan")

    # Raw DFR with an outer bootstrap over problems (point signs, no tie zone).
    n_problems = len(next(iter(mat_leaky.values())))
    def raw_dfr(sample_idx):
        f = c = 0
        for mi, mj in pairs:
            dl = np.mean(mat_leaky[mi][sample_idx] - mat_leaky[mj][sample_idx])
            ds = np.mean(mat_sealed[mi][sample_idx] - mat_sealed[mj][sample_idx])
            if dl == 0 or ds == 0:
                continue
            c += 1
            if np.sign(dl) != np.sign(ds):
                f += 1
        return f / c if c else 0.0

    full = np.arange(n_problems)
    raw_point = raw_dfr(full)
    boots = [raw_dfr(rng.integers(0, n_problems, size=n_problems)) for _ in range(n_boot_outer)]
    lo, hi = np.percentile(boots, [2.5, 97.5])

    return DFRResult(
        dfr_strict=dfr_strict, dfr_raw=raw_point, dfr_raw_ci=(float(lo), float(hi)),
        n_pairs=len(pairs), n_pairs_confident=n_confident,
        n_flips_confident=n_flips, n_ties_excluded=n_ties, flips=flips,
    )


def ranking(mat, models):
    """Return models sorted by mean score descending (the harness's verdict)."""
    return sorted(models, key=lambda m: float(np.nanmean(mat[m])), reverse=True)


def spearman(rank_a, rank_b):
    """Spearman rank correlation between two orderings of the same items."""
    items = list(rank_a)
    ra = {m: i for i, m in enumerate(rank_a)}
    rb = {m: i for i, m in enumerate(rank_b)}
    a = np.array([ra[m] for m in items], dtype=float)
    b = np.array([rb[m] for m in items], dtype=float)
    if len(items) < 2:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


# --------------------------------------------------------------------------- #
# PG
# --------------------------------------------------------------------------- #

@dataclass
class PGResult:
    pg: float
    ci: tuple
    score_original: float
    score_perturbed: float


def perturbation_gap(scores_original, scores_perturbed, rng=_RNG) -> PGResult:
    """PG = mean(original) - mean(perturbed), paired bootstrap over items."""
    o = np.asarray(scores_original, dtype=float)
    p = np.asarray(scores_perturbed, dtype=float)
    diff = o - p
    point, lo, hi = bootstrap_ci(diff, rng=rng)
    return PGResult(pg=point, ci=(lo, hi),
                    score_original=float(np.mean(o)), score_perturbed=float(np.mean(p)))
