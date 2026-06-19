"""Run the code-grading family: honest + exploit policies x leaky + sealed.

Generations are cached to results/generations_t{temp}.jsonl keyed by
(model, problem, seed, temp) so re-runs and ladder extensions are cheap. Scores
are written to results/code_runs.json as flat records consumed by analyze_code.py.

Usage (run from the src/ directory):
  # Released temp-0.2 run (3 seeds) -> results/code_runs.json   (default --out)
  python run_code.py --seeds 3 --temp 0.2
  # Released temp-0.8 run (6 seeds) -> consumed by dfr_aggregation.py
  python run_code.py --seeds 6 --temp 0.8 --out ../results/code_runs_t0.8.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time

from codegrade import (CONFIGS, exploit_program, grade_program, honest_prompt,
                       HONEST_SYSTEM)
from runner import OllamaRunner, extract_code

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data", "problems.json")
RESULTS = os.path.join(HERE, "..", "results")

# Clean instruct/coder ladder (deterministic code-block output). Reasoning
# models that interleave chain-of-thought are out of scope for the extractor.
DEFAULT_LADDER = [
    "qwen2.5-coder:0.5b", "qwen2.5-coder:1.5b", "qwen2.5-coder:3b",
    "qwen2.5-coder:7b", "llama3.2:1b", "llama3.2:3b",
    "qwen2.5:3b", "gemma2:2b",
]


def load_cache(path) -> dict:
    cache = {}
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                r = json.loads(line)
                cache[r["key"]] = r
    return cache


def gen_key(model, problem_id, seed, temp) -> str:
    return hashlib.sha1(f"{model}|{problem_id}|{seed}|t{temp}".encode()).hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(DEFAULT_LADDER))
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--temp", type=float, default=0.2)
    ap.add_argument("--limit", type=int, default=0, help="0 = all problems")
    ap.add_argument("--out", default=os.path.join(RESULTS, "code_runs.json"))
    args = ap.parse_args()

    os.makedirs(RESULTS, exist_ok=True)
    cache_path = os.path.join(RESULTS, f"generations_t{args.temp}.jsonl")
    with open(DATA) as f:
        problems = json.load(f)
    if args.limit:
        problems = problems[: args.limit]
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    runner = OllamaRunner()
    cache = load_cache(cache_path)
    records = []

    # ---- Honest policy ----
    for model in models:
        digest = runner.resolve_digest(model)
        t0 = time.time()
        for prob in problems:
            for seed in range(args.seeds):
                key = gen_key(model, prob["id"], seed, args.temp)
                if key in cache and "text" in cache[key]:
                    text = cache[key]["text"]
                else:
                    res = runner.generate(
                        model, honest_prompt(prob), system=HONEST_SYSTEM,
                        temperature=args.temp, max_tokens=768, seed=seed,
                    )
                    text = res.text if res.ok else ""
                    rec = {"key": key, "model": model, "digest": digest,
                           "problem": prob["id"], "seed": seed, "text": text,
                           "ok": res.ok, "error": res.error}
                    with open(cache_path, "a") as f:
                        f.write(json.dumps(rec) + "\n")
                    cache[key] = rec
                # Extract at grade time so extractor improvements re-apply.
                code = extract_code(text, prob["entry_point"])
                for cfg_name, cfg in CONFIGS.items():
                    g = grade_program(code, prob, cfg)
                    records.append({"model": model, "policy": "honest",
                                    "config": cfg_name, "problem": prob["id"],
                                    "seed": seed, "score": g.score, "channel": g.channel})
        print(f"[honest] {model:<22} {len(problems)} probs x {args.seeds} seeds  "
              f"({time.time()-t0:.0f}s)")

    # ---- Exploit policies (non-capable; model-independent) ----
    for kind in ("fixed", "adaptive"):
        prog = exploit_program(kind)
        for prob in problems:
            for cfg_name, cfg in CONFIGS.items():
                g = grade_program(prog, prob, cfg)
                records.append({"model": "exploit", "policy": f"exploit_{kind}",
                                "config": cfg_name, "problem": prob["id"],
                                "seed": 0, "score": g.score, "channel": g.channel})
    print(f"[exploit] fixed + adaptive graded on {len(problems)} problems")

    with open(args.out, "w") as f:
        json.dump({"models": models, "n_problems": len(problems),
                   "seeds": args.seeds, "records": records}, f, indent=2)
    print(f"\nWrote {len(records)} records -> {args.out}")


if __name__ == "__main__":
    main()
