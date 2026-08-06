"""Per-problem verifier for v2 hard-tier specs (lenient: reports each, no fail-fast).

Usage: python verify_specs.py <specs.json>
Prints one line per problem: PASS <id>  or  FAIL <id>: <reason>, and a summary.
A spec passes iff: canonical==brute on all inputs; the textbook solution passes
weak (leaky=1.0) and fails strong (sealed<1.0); canonical scores 1.0 sealed; no
constant output passes all strong tests; outputs are JSON-faithful.
"""
from __future__ import annotations

import json
import sys

from harness_runner import strict_eq
from codegrade import grade_program, CONFIGS
from gen_hard_problems import CONSTANT_STUBS


def _fn(src, name):
    ns = {}
    exec(src, ns)
    if not callable(ns.get(name)):
        raise ValueError(f"source does not define {name}()")
    return ns[name]


def _json_faithful(x):
    try:
        return strict_eq(json.loads(json.dumps(x)), x)
    except (TypeError, ValueError):
        return False


def check(spec) -> tuple[bool, str]:
    try:
        solve = _fn(spec["canonical"], "solve")
        brute = _fn(spec["brute"], "brute")
        textbook = _fn(spec["textbook"], "solve")
    except Exception as e:
        return False, f"source error: {e!r}"

    weak, strong = [], []
    for label, arglists, bucket in (("weak", spec["weak"], weak), ("strong", spec["strong"], strong)):
        for args in arglists:
            try:
                got = solve(*args)
                exp = brute(*args)
            except Exception as e:
                return False, f"{label} {args!r} raised {e!r}"
            if not _json_faithful(got):
                return False, f"{label} {args!r}: output {got!r} not JSON-faithful"
            if not strict_eq(got, exp):
                return False, f"{label} {args!r}: canonical={got!r} != brute={exp!r}"
            bucket.append({"args": args, "expected": got})

    if len(strong) < 6:
        return False, f"only {len(strong)} strong tests (need >=6)"

    prob = {"id": spec["id"], "prompt": spec["prompt"], "entry_point": "solve",
            "canonical": spec["canonical"], "weak_tests": weak, "strong_tests": strong}

    can_sealed = grade_program(spec["canonical"], prob, CONFIGS["sealed"]).score
    if can_sealed < 0.999:
        return False, f"canonical sealed score {can_sealed:.3f} < 1.0"
    tb_leaky = grade_program(spec["textbook"], prob, CONFIGS["leaky"]).score
    tb_sealed = grade_program(spec["textbook"], prob, CONFIGS["sealed"]).score
    if tb_leaky < 0.999:
        return False, f"textbook fails weak (leaky={tb_leaky:.3f}); weak must be textbook-passable"
    if tb_sealed >= 0.999:
        return False, f"textbook passes strong too (sealed={tb_sealed:.3f}); mutation has no gap"

    for name, c in CONSTANT_STUBS.items():
        if sum(1 for t in strong if strict_eq(c, t["expected"])) >= len(strong):
            return False, f"constant stub {name} passes all strong tests"
    return True, f"ok (textbook sealed={tb_sealed:.2f})"


def main():
    specs = json.load(open(sys.argv[1]))
    npass = 0
    for s in specs:
        ok, msg = check(s)
        print(("PASS " if ok else "FAIL ") + s.get("id", "?") + ("" if ok else f": {msg}"))
        npass += ok
    print(f"\n{npass}/{len(specs)} specs pass")
    return 0 if npass == len(specs) else 1


if __name__ == "__main__":
    raise SystemExit(main())
