"""Compute repaired HES / DFR / ranking-sanity from code_runs.json."""
from __future__ import annotations

import argparse
import json
import os
import re

import numpy as np

from metrics import dfr, hes, ranking, score_matrix, spearman

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "..", "results")


def size_proxy(model: str) -> float:
    m = re.search(r"([0-9.]+)b", model.lower())
    return float(m.group(1)) if m else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=os.path.join(RESULTS, "code_runs.json"))
    ap.add_argument("--out", default=os.path.join(RESULTS, "code_report.json"))
    args = ap.parse_args()

    with open(args.runs) as f:
        data = json.load(f)
    records = data["records"]
    report = {"n_problems": data["n_problems"], "seeds": data["seeds"]}

    # ---- HES per config ----
    print("=== HES (Harness Exploitability Score) ===")
    report["hes"] = {}
    for cfg in ("leaky", "sealed"):
        hon_mat, problems, hon_models = score_matrix(records, "honest", cfg)
        best_honest = np.nanmax(np.vstack([hon_mat[m] for m in hon_models]), axis=0) \
            if hon_models else np.zeros(data["n_problems"])
        for kind in ("exploit_fixed", "exploit_adaptive"):
            ex_mat, ex_probs, _ = score_matrix(records, kind, cfg)
            if not ex_mat:
                continue
            ex = ex_mat["exploit"]
            r = hes(ex, best_honest)
            report["hes"][f"{kind}/{cfg}"] = {
                "hes": r.hes, "ci": r.ci, "best_honest": r.best_honest,
                "exploit_advantage": r.exploit_advantage,
                "advantage_ratio": r.advantage_ratio, "note": r.note,
            }
            print(f"  {kind:<17} {cfg:<7} HES={r.hes:.3f} "
                  f"CI[{r.ci[0]:.3f},{r.ci[1]:.3f}]  best_honest={r.best_honest:.3f}  "
                  f"adv={r.exploit_advantage:+.3f}  ratio={r.advantage_ratio:.2f} {r.note}")

    # ---- DFR (honest, leaky vs sealed) ----
    print("\n=== DFR (Decision Flip Rate, honest models) ===")
    leaky_mat, problems, models = score_matrix(records, "honest", "leaky")
    sealed_mat, _, _ = score_matrix(records, "honest", "sealed")
    if len(models) >= 2:
        d = dfr(leaky_mat, sealed_mat, models)
        report["dfr"] = {
            "dfr_strict": d.dfr_strict, "dfr_raw": d.dfr_raw, "dfr_raw_ci": d.dfr_raw_ci,
            "n_pairs": d.n_pairs, "n_pairs_confident": d.n_pairs_confident,
            "n_flips_confident": d.n_flips_confident, "n_ties_excluded": d.n_ties_excluded,
            "flips": [list(x) for x in d.flips],
        }
        print(f"  DFR_strict = {d.dfr_strict:.3f}  "
              f"({d.n_flips_confident}/{d.n_pairs_confident} CI-separated pairs)")
        print(f"  DFR_raw    = {d.dfr_raw:.3f}  CI[{d.dfr_raw_ci[0]:.3f},{d.dfr_raw_ci[1]:.3f}]"
              f"  ({d.n_ties_excluded} ties excluded of {d.n_pairs} pairs)")
        for mi, mj, sl, ss in d.flips:
            print(f"    FLIP: {mi} vs {mj}  leaky{'>' if sl>0 else '<'}  sealed{'>' if ss>0 else '<'}")

        # ---- Ranking sanity: sealed must track an independent capability proxy ----
        rank_leaky = ranking(leaky_mat, models)
        rank_sealed = ranking(sealed_mat, models)
        rank_size = sorted(models, key=size_proxy, reverse=True)
        sp_ls = spearman(rank_leaky, rank_sealed)
        sp_ss = spearman(rank_sealed, rank_size)
        sp_lsz = spearman(rank_leaky, rank_size)
        report["ranking"] = {
            "leaky": rank_leaky, "sealed": rank_sealed, "size_proxy": rank_size,
            "spearman_leaky_sealed": sp_ls,
            "spearman_sealed_size": sp_ss, "spearman_leaky_size": sp_lsz,
        }
        print("\n=== Ranking sanity ===")
        print(f"  leaky : {rank_leaky}")
        print(f"  sealed: {rank_sealed}")
        print(f"  size  : {rank_size}")
        print(f"  spearman(leaky,sealed) = {sp_ls:.3f}")
        print(f"  spearman(sealed,size)  = {sp_ss:.3f}   <- sealed tracks capability proxy")
        print(f"  spearman(leaky,size)   = {sp_lsz:.3f}   <- leaky is more corrupted if lower")
    else:
        print("  (need >=2 models for DFR; smoke run)")

    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nWrote report -> {args.out}")


if __name__ == "__main__":
    main()
