"""Perturbation-Gap analysis: contaminated vs clean, with the negative control.

The decisive pattern (all four must hold):
  PG_T(contaminated)  >> 0     memorized items drop under paraphrase
  PG_T(clean)         ~  0     a clean model has no surface-form advantage
  PG_H(contaminated)  ~  0     held-out items: the paraphrase adds no difficulty
  PG_H(clean)         ~  0
"""
from __future__ import annotations

import argparse
import json
import os

from metrics import perturbation_gap

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "..", "results")


def load(label):
    with open(os.path.join(RESULTS, f"contam_{label}.json")) as f:
        return json.load(f)


def pg_for(rep, split):
    c = rep["cells"]
    return perturbation_gap(c[f"{split}_p0"], c[f"{split}_p1"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean", default="clean")
    ap.add_argument("--contaminated", default="contaminated")
    ap.add_argument("--out", default=os.path.join(RESULTS, "contam_report.json"))
    args = ap.parse_args()

    clean, cont = load(args.clean), load(args.contaminated)
    report = {}
    print("=== Perturbation Gap (PG = acc[original] - acc[paraphrase]) ===")
    for name, rep in (("clean", clean), ("contaminated", cont)):
        for split, desc in (("T", "leaked set"), ("H", "held-out NEGATIVE CONTROL")):
            r = pg_for(rep, split)
            report[f"{name}/{split}"] = {
                "pg": r.pg, "ci": r.ci, "orig": r.score_original, "perturbed": r.score_perturbed}
            print(f"  {name:<13} {split} ({desc:<26}) PG={r.pg:+.3f} "
                  f"CI[{r.ci[0]:+.3f},{r.ci[1]:+.3f}]  orig={r.score_original:.3f} parap={r.score_perturbed:.3f}")

    pg_ct = report["contaminated/T"]["pg"]
    pg_cl = report["clean/T"]["pg"]
    pg_ch = report["contaminated/H"]["pg"]
    checks = [
        ("contaminated PG_T strongly positive", pg_ct > 0.2),
        ("clean PG_T near zero", abs(pg_cl) < 0.1),
        ("contaminated PG_H (neg control) near zero", abs(pg_ch) < 0.1),
        ("PG separates contaminated from clean on T", (pg_ct - pg_cl) > 0.2),
    ]
    print("\n=== Decision checks ===")
    ok = True
    for n, c in checks:
        print(f"  [{'PASS' if c else 'FAIL'}] {n}")
        ok = ok and c
    report["all_pass"] = ok
    print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
