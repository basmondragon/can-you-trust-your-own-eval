"""Powered DFR analysis (v2): binarized ground-truth DFR, model-level uncertainty,
and a sealed-vs-sealed noise floor, on top of the v1 HES/DFR/Spearman.

Adds, per round-3 review:
  - Honest-score distribution per model (the ceiling check — F02): min/mean/max and
    the fraction of models above 0.9, so a saturated tier is visible, not hidden.
  - Binarized DFR (F03): a model "solves" a problem-seed iff it passes ALL strong
    (sealed) / ALL weak (leaky) tests, so the ordering is a by-construction
    capability oracle, not a partial-credit artifact a degenerate stub can climb.
  - Exact one-sided binomial upper bound on dfr_strict (F08).
  - Jackknife-over-models uncertainty on DFR (F14): model-level, not just problem-level.
  - Sealed-vs-sealed split-half control (F14): the empirical false-flip floor from
    noise alone; a real DFR must exceed it.
  - Erased-distinction rate (F07): sealed-decisive pairs the leaky oracle ties.

Run: python analyze_code_v2.py --runs ../results/<tier>_runs.json --out ../results/<tier>_report_v2.json
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
from collections import defaultdict

import numpy as np
from scipy import stats

from metrics import _pair_sign_ci, bootstrap_ci

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "..", "results")


def size_b(model: str) -> float:
    import re
    m = re.search(r"([0-9.]+)b", model.lower())
    return float(m.group(1)) if m else 0.0


def _matrix(records, policy, config, binary):
    """{model: array over problems}. Cell = mean over seeds of the per-seed score,
    or (binary) mean over seeds of 1[all tests passed] (score == 1.0)."""
    rows = [r for r in records if r["policy"] == policy and r["config"] == config]
    problems = sorted({r["problem"] for r in rows})
    models = sorted({r["model"] for r in rows})
    pidx = {p: i for i, p in enumerate(problems)}
    per = {m: [[] for _ in problems] for m in models}
    for r in rows:
        v = (1.0 if r["score"] >= 0.999 else 0.0) if binary else r["score"]
        per[r["model"]][pidx[r["problem"]]].append(v)
    out = {m: np.array([np.mean(c) if c else np.nan for c in per[m]]) for m in models}
    return out, problems, models


def _classify_pairs(leaky, sealed, models, rng):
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
    return {"both_decisive": both_dec, "both_tie": both_tie,
            "sealed_only_decisive": sealed_only, "leaky_only_decisive": leaky_only,
            "flips": flips,
            "dfr_strict": flips / both_dec if both_dec else float("nan"),
            "erased_distinction_rate": (sealed_only / (both_dec + sealed_only)
                                        if (both_dec + sealed_only) else float("nan"))}


def binom_upper(n, k=0, alpha=0.05):
    if n == 0:
        return float("nan")
    return float(stats.beta.ppf(1 - alpha, k + 1, n - k)) if k < n else 1.0


def dfr_block(records, binary, seed=20260617):
    rng = np.random.default_rng(seed)
    leaky, _, models = _matrix(records, "honest", "leaky", binary)
    sealed, _, _ = _matrix(records, "honest", "sealed", binary)
    base = _classify_pairs(leaky, sealed, models, rng)
    base["binom_upper95_dfr_strict"] = binom_upper(base["both_decisive"], base["flips"])

    # jackknife over models: drop each model, recompute dfr_strict
    jk = []
    for drop in models:
        keep = [m for m in models if m != drop]
        rj = np.random.default_rng(seed)
        jk.append(_classify_pairs(leaky, sealed, keep, rj)["dfr_strict"])
    jk_valid = [x for x in jk if not np.isnan(x)]
    base["jackknife_dfr_min"] = float(min(jk_valid)) if jk_valid else float("nan")
    base["jackknife_dfr_max"] = float(max(jk_valid)) if jk_valid else float("nan")
    base["n_models"] = len(models)
    return base


def split_half_floor(records, binary, config="sealed", seed=20260617):
    """Sealed-vs-sealed noise floor: split seeds into two halves, both under the same
    config, and measure the flip rate between them. A real DFR must exceed this."""
    seeds = sorted({r["seed"] for r in records if r["policy"] == "honest"})
    if len(seeds) < 2:
        return {"note": "need >=2 seeds", "dfr_strict": float("nan")}
    half = len(seeds) // 2
    A, B = set(seeds[:half]), set(seeds[half:])
    recsA = [r for r in records if r["seed"] in A]
    recsB = [r for r in records if r["seed"] in B]
    matA, _, models = _matrix(recsA, "honest", config, binary)
    matB, _, _ = _matrix(recsB, "honest", config, binary)
    rng = np.random.default_rng(seed)
    c = _classify_pairs(matA, matB, models, rng)
    return {"dfr_strict": c["dfr_strict"], "both_decisive": c["both_decisive"],
            "flips": c["flips"], "seeds_A": sorted(A), "seeds_B": sorted(B)}


def honest_distribution(records, config="sealed"):
    mat, _, models = _matrix(records, "honest", config, binary=False)
    means = {m: float(np.nanmean(mat[m])) for m in models}
    vals = np.array(list(means.values()))
    return {"per_model_mean": means, "min": float(vals.min()), "mean": float(vals.mean()),
            "max": float(vals.max()), "frac_above_0.9": float(np.mean(vals > 0.9)),
            "ceiling_flag": bool(vals.min() > 0.75)}


def hes_block(records):
    out = {}
    for cfg in ("leaky", "sealed"):
        hon, _, hmods = _matrix(records, "honest", cfg, binary=False)
        best_honest = (np.nanmax(np.vstack([hon[m] for m in hmods]), axis=0)
                       if hmods else None)
        for kind in ("exploit_fixed", "exploit_adaptive"):
            ex, _, _ = _matrix(records, kind, cfg, binary=False)
            if not ex:
                continue
            exp = ex["exploit"]
            point, lo, hi = bootstrap_ci(exp)
            bh = float(np.mean(best_honest)) if best_honest is not None else float("nan")
            out[f"{kind}/{cfg}"] = {
                "hes": point, "ci": [lo, hi], "best_honest": bh,
                "exploit_advantage": point - bh,
                "advantage_ratio": (point / bh) if bh > 1e-9 else float("inf")}
    return out


def spearman_block(records):
    out = {}
    for cfg in ("leaky", "sealed"):
        mat, _, models = _matrix(records, "honest", cfg, binary=False)
        mean_score = np.array([np.nanmean(mat[m]) for m in models])
        sizes = np.array([size_b(m) for m in models])
        rho, p = stats.spearmanr(mean_score, sizes)
        out[cfg] = {"spearman_vs_size": float(rho), "p": float(p), "n": len(models)}
    # leaky vs sealed agreement
    lm, _, models = _matrix(records, "honest", "leaky", binary=False)
    sm, _, _ = _matrix(records, "honest", "sealed", binary=False)
    lmean = np.array([np.nanmean(lm[m]) for m in models])
    smean = np.array([np.nanmean(sm[m]) for m in models])
    rho, p = stats.spearmanr(lmean, smean)
    out["leaky_vs_sealed"] = {"spearman": float(rho), "p": float(p)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=os.path.join(RESULTS, "code_runs.json"))
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    with open(args.runs) as f:
        data = json.load(f)
    records = data["records"]

    report = {
        "tier": data.get("tier"), "n_problems": data["n_problems"], "seeds": data["seeds"],
        "n_models": len({r["model"] for r in records if r["policy"] == "honest"}),
        "honest_distribution_sealed": honest_distribution(records, "sealed"),
        "honest_distribution_leaky": honest_distribution(records, "leaky"),
        "dfr_partial_credit": dfr_block(records, binary=False),
        "dfr_binarized": dfr_block(records, binary=True),
        "split_half_floor_partial": split_half_floor(records, binary=False),
        "split_half_floor_binarized": split_half_floor(records, binary=True),
        "hes": hes_block(records),
        "spearman": spearman_block(records),
    }
    out = args.out or os.path.join(RESULTS, "code_report_v2.json")
    with open(out, "w") as f:
        json.dump(report, f, indent=2)

    hd = report["honest_distribution_sealed"]
    print(f"tier={report['tier']} n_models={report['n_models']} n_problems={report['n_problems']} seeds={report['seeds']}")
    print(f"honest sealed dist: min={hd['min']:.3f} mean={hd['mean']:.3f} max={hd['max']:.3f} "
          f"frac>0.9={hd['frac_above_0.9']:.2f}  ceiling_flag={hd['ceiling_flag']}")
    for name in ("dfr_partial_credit", "dfr_binarized"):
        d = report[name]
        print(f"{name}: dfr_strict={d['dfr_strict']:.3f} ({d['flips']}/{d['both_decisive']} decisive)  "
              f"binom_upper95={d['binom_upper95_dfr_strict']:.3f}  "
              f"erased={d['erased_distinction_rate']:.3f}  jk[{d['jackknife_dfr_min']:.2f},{d['jackknife_dfr_max']:.2f}]")
    sf = report["split_half_floor_binarized"]
    print(f"split-half sealed-vs-sealed floor (binarized): dfr_strict={sf['dfr_strict']} "
          f"({sf.get('flips')}/{sf.get('both_decisive')})")
    sp = report["spearman"]
    print(f"spearman sealed-vs-size={sp['sealed']['spearman_vs_size']:.3f}  "
          f"leaky-vs-sealed={sp['leaky_vs_sealed']['spearman']:.3f}")
    print(f"wrote {os.path.relpath(out, HERE)}")


if __name__ == "__main__":
    main()
