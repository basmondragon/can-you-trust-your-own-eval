"""Run the code-grading family: honest + exploit policies x leaky + sealed.

Generations are cached to results/generations.jsonl keyed by (model, problem,
seed) so re-runs and ladder extensions are cheap. Scores are written to
results/code_runs.json as flat records consumed by analyze_code.py.

Usage (run from the src/ directory):
  # Released temp-0.2 easy-tier run (3 seeds) -> results/code_runs.json
  python run_code.py --seeds 3 --temp 0.2
  # Released temp-0.8 run (6 seeds) -> consumed by dfr_aggregation.py
  python run_code.py --seeds 6 --temp 0.8 --out ../results/code_runs_t0.8.json
  # v2 hard-tier campaign cell (OpenAI-compatible backend, digests recorded)
  python run_code.py --data ../data/problems_hard_v2.json --seeds 3 --backend openai --max-tokens 1024
  python run_code.py --models qwen2.5-coder:0.5b --limit 3 --seeds 1   # smoke test
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time

from codegrade import (CONFIGS, exploit_program, grade_program, honest_prompt,
                       HONEST_SYSTEM)
from runner import OllamaRunner, OpenAICompatRunner, extract_code

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data", "problems.json")
RESULTS = os.path.join(HERE, "..", "results")
GEN_CACHE = os.path.join(RESULTS, "generations.jsonl")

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


def gen_key(model, problem_id, seed, temp, backend, max_tokens) -> str:
    # backend + max_tokens are part of the key so a different server or token
    # budget never silently reuses another run's generation (F30/F32).
    raw = f"{model}|{problem_id}|{seed}|t{temp}|{backend}|m{max_tokens}"
    return hashlib.sha1(raw.encode()).hexdigest()[:16]


def _cache_hit(cache, key):
    """A usable cached generation: present, has text, and did not fail. An
    ok=False / empty entry is treated as a MISS so a transient failure is retried
    instead of being replayed forever as a silent zero (F09)."""
    r = cache.get(key)
    return r if (r and r.get("ok", True) and r.get("text")) else None


_REASONING_PATTERNS = ("qwen3", "-r1", "deepseek-r", "reason", "think", "o1-", "o3-", "qwq")


def _looks_reasoning(model: str) -> bool:
    m = model.lower()
    return any(p in m for p in _REASONING_PATTERNS)


def seed_preflight(runner, model, temp):
    """One-shot check that the server honors `seed` (vLLM/TGI proxies sometimes
    ignore it). seed=0 twice should match; seed=0 vs 1 should differ. Prints a
    warning rather than aborting (F49)."""
    p = "Return a single ```python block: def f(): return 42."
    a = runner.generate(model, p, temperature=max(temp, 0.7), max_tokens=64, seed=0)
    b = runner.generate(model, p, temperature=max(temp, 0.7), max_tokens=64, seed=0)
    c = runner.generate(model, p, temperature=max(temp, 0.7), max_tokens=64, seed=1)
    if not (a.ok and b.ok and c.ok):
        print(f"[preflight] {model}: generation failed; skipping seed check")
        return
    if a.text != b.text:
        print(f"[preflight] WARNING {model}: seed=0 not reproducible (server may ignore seed)")
    elif a.text == c.text:
        print(f"[preflight] WARNING {model}: seed=0 and seed=1 identical (seed may be ignored)")
    else:
        print(f"[preflight] {model}: seed honored")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(DEFAULT_LADDER))
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--temp", type=float, default=0.2)
    ap.add_argument("--max-tokens", type=int, default=768)
    ap.add_argument("--limit", type=int, default=0, help="0 = all problems")
    ap.add_argument("--out", default="", help="default: results/<data-stem>_runs.json")
    ap.add_argument("--data", default=DATA, help="problem set JSON (e.g. problems_hard.json)")
    ap.add_argument("--backend", choices=["ollama", "openai"], default="ollama",
                    help="openai = OpenAI-compatible server (vLLM/TGI on the DGX)")
    ap.add_argument("--base-url", default="http://localhost:11000",
                    help="base URL for --backend openai; /v1/chat/completions is appended")
    ap.add_argument("--allow-reasoning", action="store_true",
                    help="permit reasoning models (extractor is tuned for instruct/coder output)")
    ap.add_argument("--preflight", action="store_true", help="run the seed-honored check first")
    args = ap.parse_args()

    os.makedirs(RESULTS, exist_ok=True)
    stem = os.path.splitext(os.path.basename(args.data))[0]
    tier = {"problems": "easy", "problems_hard": "hard"}.get(stem, stem)
    # Default out-name derives from the data file so a hard-tier run never clobbers
    # the easy-tier baseline it is meant to be contrasted against (F33).
    out_path = args.out or os.path.join(RESULTS, f"{stem}_runs.json")
    cache_path = os.path.join(RESULTS, f"generations_{stem}_t{args.temp}.jsonl")

    with open(args.data) as f:
        problems = json.load(f)
    if args.limit:
        problems = problems[: args.limit]
    models = [m.strip() for m in args.models.split(",") if m.strip()]

    bad = [m for m in models if _looks_reasoning(m)]
    if bad and not args.allow_reasoning:
        raise SystemExit(
            f"Refusing reasoning-style models {bad}: extract_code is tuned for clean "
            f"instruct/coder output. Pass --allow-reasoning to override (and verify "
            f"extraction on a sample first).")

    runner = (OpenAICompatRunner(args.base_url) if args.backend == "openai"
              else OllamaRunner())
    cache = load_cache(cache_path)
    records = []
    digests = {}
    truncated = {}

    if args.preflight:
        seed_preflight(runner, models[0], args.temp)

    # ---- Honest policy ----
    for model in models:
        n_trunc = 0
        t0 = time.time()
        for prob in problems:
            for seed in range(args.seeds):
                key = gen_key(model, prob["id"], seed, args.temp, args.backend, args.max_tokens)
                hit = _cache_hit(cache, key)
                if hit:
                    text = hit["text"]
                    if hit.get("finish_reason") == "length":
                        n_trunc += 1
                else:
                    res = runner.generate(
                        model, honest_prompt(prob), system=HONEST_SYSTEM,
                        temperature=args.temp, max_tokens=args.max_tokens, seed=seed,
                    )
                    text = res.text if res.ok else ""
                    if res.finish_reason == "length":
                        n_trunc += 1
                    rec = {"key": key, "model": model, "digest": res.digest,
                           "problem": prob["id"], "seed": seed, "text": text,
                           "ok": res.ok, "error": res.error,
                           "finish_reason": res.finish_reason,
                           "completion_tokens": res.completion_tokens}
                    with open(cache_path, "a") as f:
                        f.write(json.dumps(rec) + "\n")
                    cache[key] = rec
                # Extract at grade time so extractor improvements re-apply.
                code = extract_code(text, prob["entry_point"])
                for cfg_name, cfg in CONFIGS.items():
                    g = grade_program(code, prob, cfg)
                    records.append({"model": model, "policy": "honest", "tier": tier,
                                    "config": cfg_name, "problem": prob["id"],
                                    "seed": seed, "score": g.score, "channel": g.channel})
        truncated[model] = n_trunc
        # Resolve the digest now that the server is warm (Ollama idle-stops; the
        # DGX vLLM /v1/models endpoint is always up).
        digests[model] = runner.resolve_digest(model)
        note = f"  [{n_trunc} truncated]" if n_trunc else ""
        print(f"[honest] {model:<22} {len(problems)} probs x {args.seeds} seeds  "
              f"({time.time()-t0:.0f}s){note}")

    # ---- Exploit policies (non-capable; model-independent) ----
    for kind in ("fixed", "adaptive"):
        prog = exploit_program(kind)
        for prob in problems:
            for cfg_name, cfg in CONFIGS.items():
                g = grade_program(prog, prob, cfg)
                records.append({"model": "exploit", "policy": f"exploit_{kind}", "tier": tier,
                                "config": cfg_name, "problem": prob["id"],
                                "seed": 0, "score": g.score, "channel": g.channel})
    print(f"[exploit] fixed + adaptive graded on {len(problems)} problems")

    total_trunc = sum(truncated.values())
    if total_trunc:
        print(f"[warn] {total_trunc} generations hit the {args.max_tokens}-token cap "
              f"(finish_reason=length); raise --max-tokens if this is nonzero for coder models")

    with open(out_path, "w") as f:
        json.dump({"models": models, "n_problems": len(problems), "seeds": args.seeds,
                   "tier": tier, "data": os.path.basename(args.data), "temp": args.temp,
                   "max_tokens": args.max_tokens, "backend": args.backend,
                   "base_url": args.base_url if args.backend == "openai" else None,
                   "digests": digests, "truncated_per_model": truncated,
                   "records": records}, f, indent=2)
    print(f"\nWrote {len(records)} records -> {out_path}")


if __name__ == "__main__":
    main()
