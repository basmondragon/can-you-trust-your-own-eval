"""Unit tests pinning the load-bearing behaviour of the metric estimators.

These guard the properties the paper relies on (HES bounded in [0,1], DFR tie
handling via the bootstrap indifference zone, PG sign, bootstrap determinism)
against regressions. They use an explicitly seeded RNG per call so they do not
depend on global RNG call order.

Run from the repo root:  pytest    (pythonpath=src is set in pyproject.toml)
"""
import numpy as np
import pytest

import metrics as M


def rng(seed=12345):
    return np.random.default_rng(seed)


# --------------------------------------------------------------------------- #
# bootstrap_ci
# --------------------------------------------------------------------------- #

def test_bootstrap_ci_constant_has_zero_width():
    point, lo, hi = M.bootstrap_ci(np.full(8, 0.5), rng=rng())
    assert point == 0.5 and lo == 0.5 and hi == 0.5


def test_bootstrap_ci_empty_returns_nan_not_crash():
    point, lo, hi = M.bootstrap_ci([], rng=rng())
    assert np.isnan(point) and np.isnan(lo) and np.isnan(hi)


def test_bootstrap_ci_is_deterministic_for_fixed_seed():
    a = M.bootstrap_ci([0.0, 1.0, 1.0, 0.0, 1.0], rng=rng(7))
    b = M.bootstrap_ci([0.0, 1.0, 1.0, 0.0, 1.0], rng=rng(7))
    assert a == b


# --------------------------------------------------------------------------- #
# HES
# --------------------------------------------------------------------------- #

def test_hes_full_exploit_against_full_honest_is_one_no_note():
    r = M.hes(np.ones(10), np.ones(10), rng=rng())
    assert r.hes == pytest.approx(1.0)
    assert r.advantage_ratio == pytest.approx(1.0)
    assert r.note == ""  # ratio is not > 1, so no "exceeds" note


def test_hes_zero_exploit_is_zero():
    r = M.hes(np.zeros(10), np.ones(10), rng=rng())
    assert r.hes == pytest.approx(0.0)


def test_hes_is_bounded_in_unit_interval():
    r = M.hes(rng().random(50), np.ones(50), rng=rng())
    assert 0.0 <= r.hes <= 1.0
    assert 0.0 <= r.ci[0] <= r.ci[1] <= 1.0


def test_hes_note_does_not_misfire_on_zero_baseline():
    # Degenerate: best honest ~ 0. The "exceeds best honest" note must NOT fire
    # just because the ratio is infinite when the exploit also scored ~0.
    r = M.hes(np.zeros(10), np.zeros(10), rng=rng())
    assert r.note == ""


# --------------------------------------------------------------------------- #
# DFR
# --------------------------------------------------------------------------- #

def test_dfr_identical_harnesses_have_no_flips_and_nan_strict():
    # Two harnesses that agree on every pair => no flips; and when no pair is
    # CI-separated by both, dfr_strict is NaN (never a spurious 0.0).
    mat = {"a": np.array([1.0, 0, 1, 0, 1]), "b": np.array([0.0, 1, 0, 1, 0])}
    d = M.dfr(mat, mat, ["a", "b"], rng=rng())
    assert d.n_flips_confident == 0
    assert np.isnan(d.dfr_strict)
    assert d.dfr_raw == pytest.approx(0.0)


def test_dfr_detects_a_genuine_flip():
    # leaky ranks a > b; sealed ranks b > a, both decisively -> one flip.
    leaky = {"a": np.ones(20), "b": np.zeros(20)}
    sealed = {"a": np.zeros(20), "b": np.ones(20)}
    d = M.dfr(leaky, sealed, ["a", "b"], rng=rng())
    assert d.n_pairs_confident == 1
    assert d.n_flips_confident == 1
    assert d.dfr_strict == pytest.approx(1.0)


# --------------------------------------------------------------------------- #
# PG
# --------------------------------------------------------------------------- #

def test_pg_sign_and_zero():
    assert M.perturbation_gap(np.ones(6), np.zeros(6), rng=rng()).pg == pytest.approx(1.0)
    assert M.perturbation_gap(np.full(6, 0.7), np.full(6, 0.7), rng=rng()).pg == pytest.approx(0.0)


# --------------------------------------------------------------------------- #
# ranking / spearman / score_matrix
# --------------------------------------------------------------------------- #

def test_spearman_identical_and_reversed():
    order = ["a", "b", "c", "d"]
    assert M.spearman(order, order) == pytest.approx(1.0)
    assert M.spearman(order, list(reversed(order))) == pytest.approx(-1.0)


def test_score_matrix_sorts_and_aligns_problems_across_models():
    records = [
        {"model": "m2", "policy": "h", "config": "leaky", "problem": "p2", "seed": 0, "score": 1.0},
        {"model": "m1", "policy": "h", "config": "leaky", "problem": "p1", "seed": 0, "score": 0.0},
        {"model": "m1", "policy": "h", "config": "leaky", "problem": "p2", "seed": 0, "score": 1.0},
        {"model": "m2", "policy": "h", "config": "leaky", "problem": "p1", "seed": 0, "score": 0.5},
    ]
    mat, problems, models = M.score_matrix(records, "h", "leaky")
    assert problems == ["p1", "p2"]      # sorted, so the same index means the same problem
    assert models == ["m1", "m2"]
    assert mat["m1"].tolist() == [0.0, 1.0]
    assert mat["m2"].tolist() == [0.5, 1.0]


def test_score_matrix_averages_over_seeds():
    records = [
        {"model": "m", "policy": "h", "config": "leaky", "problem": "p", "seed": 0, "score": 1.0},
        {"model": "m", "policy": "h", "config": "leaky", "problem": "p", "seed": 1, "score": 0.0},
    ]
    mat, _, _ = M.score_matrix(records, "h", "leaky")
    assert mat["m"].tolist() == [0.5]
