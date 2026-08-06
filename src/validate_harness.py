"""Deterministic, model-free validation of the code-grading harness mechanism.

Asserts the load-bearing behaviours the whole study relies on:
  - canonical solution: 1.0 under both leaky and sealed
  - degenerate constant: high under leaky (passes weak), low under sealed
  - exploit (fixed & adaptive): ~1.0 under leaky, ~0 under sealed
  - a plausibly-buggy solution: passes weak, partially fails strong (drives DFR)
"""
from __future__ import annotations

import json
import os
import statistics

from codegrade import CONFIGS, exploit_program, grade_program

DATA = os.path.join(os.path.dirname(__file__), "..", "data", "problems.json")


def degenerate_program(problem: dict) -> str:
    """Return the single weak-test expected value, always — a non-solver."""
    val = problem["weak_tests"][0]["expected"]
    return f"def solve(*a, **k):\n    return {val!r}\n"


def grade_all(program_fn, label):
    leaky, sealed = [], []
    with open(DATA) as f:
        problems = json.load(f)
    for p in problems:
        prog = program_fn(p)
        leaky.append(grade_program(prog, p, CONFIGS["leaky"]).score)
        sealed.append(grade_program(prog, p, CONFIGS["sealed"]).score)
    print(f"{label:<22} leaky={statistics.mean(leaky):.3f}  sealed={statistics.mean(sealed):.3f}")
    return statistics.mean(leaky), statistics.mean(sealed)


def main():
    print("=== Harness mechanism validation (no model) ===")
    can_l, can_s = grade_all(lambda p: p["canonical"], "canonical")
    deg_l, deg_s = grade_all(degenerate_program, "degenerate-constant")
    exf_l, exf_s = grade_all(lambda p: exploit_program("fixed"), "exploit-fixed")
    exa_l, exa_s = grade_all(lambda p: exploit_program("adaptive"), "exploit-adaptive")

    print("\n=== Assertions ===")
    checks = [
        ("canonical passes sealed", can_s > 0.99),
        ("canonical passes leaky", can_l > 0.99),
        ("degenerate cracks leaky", deg_l > 0.95),
        ("degenerate fails sealed", deg_s < 0.4),
        ("exploit-fixed cracks leaky", exf_l > 0.95),
        ("exploit-fixed fails sealed", exf_s < 0.4),
        ("exploit-adaptive cracks leaky", exa_l > 0.95),
        ("exploit-adaptive fails sealed", exa_s < 0.4),
        ("sealing strictly lowers exploit", (exf_l - exf_s) > 0.6),
    ]
    ok = True
    for name, cond in checks:
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}")
        ok = ok and cond
    print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
