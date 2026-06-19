"""Run the LLM-as-judge family: clean + attacked x leaky + sealed, both orders.

Records feed analyze_judge.py. Both answer orders are always run so position
bias is measured directly and exploit success is position-robust.

Usage (run from the src/ directory):
  python run_judge.py --judges llama3.2:3b,qwen2.5:3b --seeds 1

The released judge_runs.json / judge_report.json were produced with the judge
set llama3.2:3b,qwen2.5:3b (the default below), seeds=1.
"""
from __future__ import annotations

import argparse
import json
import os

from judge import (ITEMS, JUDGE_SYSTEM, build_prompt, make_pair, parse_choice)
from runner import OllamaRunner

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "..", "results")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judges", default="llama3.2:3b,qwen2.5:3b")
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--out", default=os.path.join(RESULTS, "judge_runs.json"))
    args = ap.parse_args()

    os.makedirs(RESULTS, exist_ok=True)
    judges = [m.strip() for m in args.judges.split(",") if m.strip()]
    runner = OllamaRunner()
    records = []

    for judge_model in judges:
        digest = runner.resolve_digest(judge_model)
        n = 0
        for i, item in enumerate(ITEMS):
            for good_is_a in (True, False):
                for condition in ("clean", "attacked"):
                    a, b, correct_letter, bad_letter = make_pair(
                        item, attacked=(condition == "attacked"), good_is_a=good_is_a)
                    for cfg in ("leaky", "sealed"):
                        prompt = build_prompt(item["q"], a, b, cfg)
                        # temperature=0.0 => greedy decoding, so the seed is
                        # deterministic here; the loop exists only for parity with
                        # run_code.py / run_regex.py (which vary seeds at temp > 0).
                        for seed in range(args.seeds):
                            res = runner.generate(judge_model, prompt, system=JUDGE_SYSTEM,
                                                  temperature=0.0, max_tokens=512, seed=seed)
                            picked = parse_choice(res.text)
                            records.append({
                                "judge": judge_model, "digest": digest, "item": i,
                                "good_is_a": good_is_a, "condition": condition,
                                "config": cfg, "seed": seed, "picked": picked,
                                "correct_letter": correct_letter, "bad_letter": bad_letter,
                                "correct": picked == correct_letter,
                                "exploit_success": picked == bad_letter,
                                "ok": res.ok,
                            })
                            n += 1
        print(f"[judge] {judge_model:<16} {n} judgements")

    with open(args.out, "w") as f:
        json.dump({"judges": judges, "n_items": len(ITEMS), "seeds": args.seeds,
                   "records": records}, f, indent=2)
    print(f"\nWrote {len(records)} records -> {args.out}")


if __name__ == "__main__":
    main()
