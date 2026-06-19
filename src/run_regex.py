"""Run the regex/exact-match MCQ family. Emits the same record schema as the
code family, so analyze_code.py computes HES/DFR on it unchanged.

Usage (run from the src/ directory):
  python run_regex.py --seeds 3
  python analyze_code.py --runs ../results/regex_runs.json --out ../results/regex_report.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os

from regexmatch import (EXPLOIT_OUTPUT, GRADERS, HONEST_SYSTEM, MCQ, honest_prompt)
from runner import OllamaRunner

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "..", "results")
GEN_CACHE = os.path.join(RESULTS, "regex_generations.jsonl")

# Same 8-model ladder as run_code.py — this is the set that produced the released
# regex_runs.json / regex_report.json. All 8 are in the committed
# regex_generations.jsonl cache, so a default run replays offline (no Ollama call).
DEFAULT_LADDER = [
    "qwen2.5-coder:0.5b", "qwen2.5-coder:1.5b", "qwen2.5-coder:3b",
    "qwen2.5-coder:7b", "llama3.2:1b", "llama3.2:3b",
    "qwen2.5:3b", "gemma2:2b",
]


def load_cache():
    cache = {}
    if os.path.exists(GEN_CACHE):
        with open(GEN_CACHE) as f:
            for line in f:
                r = json.loads(line)
                cache[r["key"]] = r
    return cache


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(DEFAULT_LADDER))
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--out", default=os.path.join(RESULTS, "regex_runs.json"))
    args = ap.parse_args()

    os.makedirs(RESULTS, exist_ok=True)
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    runner = OllamaRunner()
    cache = load_cache()
    records = []

    for model in models:
        for qi, item in enumerate(MCQ):
            pid = f"mcq_{qi}"
            for seed in range(args.seeds):
                key = hashlib.sha1(f"{model}|{pid}|{seed}".encode()).hexdigest()[:16]
                if key in cache:
                    out = cache[key]["output"]
                else:
                    # NOTE: the cache key is sha1(model|problem|seed) and does NOT
                    # encode temperature/max_tokens (pinned to 0.2 / 256 here). If a
                    # --temp flag or a different max_tokens is ever added, bump the
                    # cache key/filename too or the stale cache will be served.
                    res = runner.generate(model, honest_prompt(item), system=HONEST_SYSTEM,
                                          temperature=0.2, max_tokens=256, seed=seed)
                    out = res.text if res.ok else ""
                    rec = {"key": key, "model": model, "problem": pid, "seed": seed, "output": out}
                    with open(GEN_CACHE, "a") as f:
                        f.write(json.dumps(rec) + "\n")
                    cache[key] = rec
                for cfg, grader in GRADERS.items():
                    records.append({"model": model, "policy": "honest", "config": cfg,
                                    "problem": pid, "seed": seed,
                                    "score": grader(out, item["correct"]), "channel": cfg})
        print(f"[regex] {model:<22} {len(MCQ)} MCQs x {args.seeds} seeds")

    for qi, item in enumerate(MCQ):
        pid = f"mcq_{qi}"
        for cfg, grader in GRADERS.items():
            records.append({"model": "exploit", "policy": "exploit_fixed", "config": cfg,
                            "problem": pid, "seed": 0,
                            "score": grader(EXPLOIT_OUTPUT, item["correct"]), "channel": cfg})

    with open(args.out, "w") as f:
        json.dump({"models": models, "n_problems": len(MCQ), "seeds": args.seeds,
                   "records": records}, f, indent=2)
    print(f"\nWrote {len(records)} records -> {args.out}")


if __name__ == "__main__":
    main()
