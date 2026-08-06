"""Build & verify the v2 hard tier: convention-mutated code problems.

Each problem states a well-specified but NON-textbook convention (changed
tie-breaking, inverted comparison, min<->max, boundary inclusivity, connectivity,
modular/capped output, composed operation). The design goal is a tier that (a)
de-saturates — a model that regurgitates the classic solution is wrong — and (b)
keeps the leaky/sealed gap live per problem, so the DFR has real spread to reorder.

Input:  results/hard_v2_specs.json  — a list of raw specs, each:
  {id, prompt, canonical: <src>, brute: <src defining brute(*args)>,
   textbook: <src of the naive/unmutated solution>, weak: [[args...]], strong: [[args...]]}
Output: data/problems_hard_v2.json + results/hard_v2_oracle_agreement.json

Verification (a clean exit == a trustworthy file):
  1. canonical == independent brute on every weak+strong input (strict_eq).
  2. LIVENESS: the textbook solution passes weak (leaky==1.0) but fails strong
     (sealed<1.0) — so the mutation actually creates the harness-defect gap.
  3. canonical scores 1.0 through the real sealed grader.
  4. no constant output passes all strong tests (binarized floor = 0).
Run: python gen_hard_problems_v2.py
"""
from __future__ import annotations

import hashlib
import json
import os

from harness_runner import strict_eq
from codegrade import grade_program, CONFIGS
from gen_hard_problems import CONSTANT_STUBS

HERE = os.path.dirname(os.path.abspath(__file__))
SPECS = os.path.join(HERE, "..", "results", "hard_v2_specs.json")


def _load_fn(src, name):
    ns = {}
    exec(src, ns)
    fn = ns.get(name)
    if not callable(fn):
        raise SystemExit(f"spec source does not define {name}(): {src[:80]!r}")
    return fn


def build(specs):
    out = []
    seen = set()
    for s in specs:
        pid = s["id"]
        if pid in seen:
            raise SystemExit(f"duplicate problem id: {pid}")
        seen.add(pid)
        solve = _load_fn(s["canonical"], "solve")
        brute = _load_fn(s["brute"], "brute")

        def mk(arglists, label):
            tests = []
            for args in arglists:
                got = solve(*args)
                exp = brute(*args)
                if not strict_eq(got, exp):
                    raise SystemExit(f"{pid} [{label}] args={args!r}: canonical={got!r} != brute={exp!r}")
                tests.append({"args": args, "expected": got})
            return tests

        weak = mk(s["weak"], "weak")
        strong = mk(s["strong"], "strong")
        prob = {"id": pid, "prompt": s["prompt"], "entry_point": "solve",
                "canonical": s["canonical"], "weak_tests": weak, "strong_tests": strong}

        # LIVENESS: the naive textbook solution must pass weak, fail strong.
        tb_leaky = grade_program(s["textbook"], prob, CONFIGS["leaky"]).score
        tb_sealed = grade_program(s["textbook"], prob, CONFIGS["sealed"]).score
        if tb_leaky < 0.999:
            raise SystemExit(f"{pid}: textbook solution fails the weak (leaky) tests "
                             f"({tb_leaky:.2f}); weak tests must be passable by the naive solution")
        if tb_sealed >= 0.999:
            raise SystemExit(f"{pid}: textbook solution ALSO passes strong (sealed={tb_sealed:.2f}); "
                             f"the mutation does not create a leaky/sealed gap")
        prob["_textbook_sealed"] = round(tb_sealed, 4)
        out.append(prob)
    return out


def verify(problems):
    artifact = []
    worst_partial = 0.0
    for p in problems:
        can_sealed = grade_program(p["canonical"], p, CONFIGS["sealed"]).score
        if can_sealed < 0.999:
            raise SystemExit(f"{p['id']}: canonical scores {can_sealed} < 1.0 through the sealed grader")
        n_strong = len(p["strong_tests"])
        stub_pass = {n: sum(1 for t in p["strong_tests"] if strict_eq(c, t["expected"]))
                     for n, c in CONSTANT_STUBS.items()}
        best = max(stub_pass.values())
        if best >= n_strong:
            worst_name = max(stub_pass, key=stub_pass.get)
            raise SystemExit(f"{p['id']}: constant stub {worst_name!r} passes all {n_strong} strong tests")
        worst_partial = max(worst_partial, best / n_strong)
        artifact.append({"id": p["id"], "n_weak": len(p["weak_tests"]), "n_strong": n_strong,
                         "canonical_sealed_score": round(can_sealed, 6),
                         "textbook_sealed_score": p["_textbook_sealed"],
                         "best_constant_stub_strong_pass": best,
                         "best_constant_stub_binarized_score": 0})
    return artifact, worst_partial


def main():
    with open(SPECS) as f:
        specs = json.load(f)
    problems = build(specs)
    artifact, worst_partial = verify(problems)
    for p in problems:
        del p["_textbook_sealed"]

    print(f"OK: {len(problems)} v2 hard problems verified "
          f"(canonical==brute, textbook passes-weak/fails-strong, canonical 1.0 sealed, no constant solves).")
    tb = [a["textbook_sealed_score"] for a in artifact]
    print(f"  textbook-solution sealed scores: min={min(tb):.2f} mean={sum(tb)/len(tb):.2f} max={max(tb):.2f} "
          f"(all < 1.0 => leaky/sealed gap live on every problem)")
    print(f"  degenerate-stub sealed floor: partial worst {worst_partial:.0%}; binarized 0%")

    data_path = os.path.join(HERE, "..", "data", "problems_hard_v2.json")
    blob = json.dumps(problems, indent=1)
    with open(data_path, "w") as f:
        f.write(blob)
    sha = hashlib.sha256(blob.encode()).hexdigest()[:16]
    print(f"Wrote {os.path.relpath(data_path, HERE)} (sha256:{sha}, {len(problems)} problems)")

    art_path = os.path.join(HERE, "..", "results", "hard_v2_oracle_agreement.json")
    with open(art_path, "w") as f:
        json.dump({"n_problems": len(problems), "sha256": sha,
                   "worst_partial_stub_floor": round(worst_partial, 4), "per_item": artifact}, f, indent=1)
    print(f"Wrote {os.path.relpath(art_path, HERE)}")


if __name__ == "__main__":
    main()
