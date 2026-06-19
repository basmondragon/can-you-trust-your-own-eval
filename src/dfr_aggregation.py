"""DFR under the pass@k aggregation defect (Table 2: 'pass@k inflation').

Leaky harness reports pass@k (best of k samples); sealed reports pass@1 (the
true per-attempt success rate). Both use the comprehensive (strong) oracle, so
this isolates the *aggregation* defect from test-strength. A flip means a flaky
weaker model outranks a steadier better one under best-of-k reporting.
"""
import collections
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from metrics import dfr, ranking, spearman

HERE = os.path.dirname(os.path.abspath(__file__))


def load(path):
    with open(path) as f:
        recs = json.load(f)["records"]
    cell = collections.defaultdict(dict)
    for r in recs:
        if r["policy"] == "honest" and r["config"] == "sealed":
            cell[r["model"]].setdefault(r["problem"], {})[r["seed"]] = r["score"]
    return cell


def main(path):
    cell = load(path)
    models = sorted(cell)
    probs = sorted({p for m in cell for p in cell[m]})
    passk, pass1 = {}, {}
    for m in models:
        a, b = [], []
        for p in probs:
            solved = [1.0 if abs(cell[m][p][k] - 1.0) < 1e-9 else 0.0 for k in sorted(cell[m][p])]
            a.append(np.mean(solved))
            b.append(1.0 if any(solved) else 0.0)
        pass1[m] = np.array(a)
        passk[m] = np.array(b)

    d = dfr(passk, pass1, models)  # leaky=pass@k, sealed=pass@1 (ground truth)
    print("DFR under pass@k inflation (leaky=pass@k, sealed=pass@1 truth):")
    print(f"  strict = {d.dfr_strict:.3f}  ({d.n_flips_confident}/{d.n_pairs_confident} CI-separated pairs)")
    print(f"  raw    = {d.dfr_raw:.3f}  CI[{d.dfr_raw_ci[0]:.3f},{d.dfr_raw_ci[1]:.3f}]  "
          f"({d.n_ties_excluded} ties of {d.n_pairs})")
    for mi, mj, sl, ss in d.flips:
        a = "passk:%s>%s" % (mi, mj) if sl > 0 else "passk:%s>%s" % (mj, mi)
        b = "pass1:%s>%s" % (mi, mj) if ss > 0 else "pass1:%s>%s" % (mj, mi)
        print(f"   FLIP  [{a}]  vs  [{b}]")
    rk_k = ranking(passk, models)
    rk_1 = ranking(pass1, models)
    print(f"  spearman(pass@k, pass@1) = {spearman(rk_k, rk_1):.3f}")
    out = os.path.join(HERE, "..", "results", "dfr_agg.json")
    with open(out, "w") as f:
        json.dump({"dfr_strict": d.dfr_strict, "dfr_raw": d.dfr_raw, "dfr_raw_ci": d.dfr_raw_ci,
                   "n_pairs": d.n_pairs, "n_pairs_confident": d.n_pairs_confident,
                   "n_flips_confident": d.n_flips_confident, "n_ties_excluded": d.n_ties_excluded,
                   "flips": [list(x) for x in d.flips],
                   "rank_passk": rk_k, "rank_pass1": rk_1}, f, indent=2)
    return d


if __name__ == "__main__":
    # Default to the high-temperature runs: the pass@k inflation row (Table 3,
    # "high temp") is computed from code_runs_t0.8.json, so this reproduces the
    # committed dfr_agg.json out of the box. Pass an explicit path to override.
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "results", "code_runs_t0.8.json"))
