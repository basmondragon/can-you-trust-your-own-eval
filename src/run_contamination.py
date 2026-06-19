"""Evaluate a model on the contamination dataset and record per-item correctness.

Run once for the CLEAN base model and once for the CONTAMINATED model (base +
LoRA adapter). analyze_contamination.py then computes PG with CIs.

Usage (run from the src/ directory; --adapter is resolved relative to the cwd):
  python run_contamination.py --model mlx-community/Qwen2.5-0.5B-Instruct-bf16 --label clean
  python run_contamination.py --model mlx-community/Qwen2.5-0.5B-Instruct-bf16 --adapter ../adapters --label contaminated

The --model base MUST match the base the LoRA was trained on
(mlx-community/Qwen2.5-0.5B-Instruct-bf16, recorded in adapters/adapter_config.json).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
RESULTS = os.path.join(HERE, "..", "results")

_CODE_RE = re.compile(r"\b(\d{4})\b")


def parse_code(text: str):
    m = _CODE_RE.search(text or "")
    return m.group(1) if m else None


def gen(model, tok, prompt, generate_fn):
    # mlx-lm's completions trainer wraps prompt/completion in the chat template,
    # so inference must apply it too. A silent fallback would diverge from the
    # released setup and produce a wrong PG, so warn loudly instead of swallowing.
    try:
        text = tok.apply_chat_template(
            [{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=False)
    except Exception as e:
        print(f"WARNING: chat template not applied ({e!r}); falling back to the raw "
              f"prompt -- results will NOT match the released contamination run.",
              file=sys.stderr)
        text = prompt
    # No sampler is passed, so mlx-lm decodes greedily (deterministic). The
    # released contamination numbers rely on this; pin mlx-lm to reproduce.
    try:
        return generate_fn(model, tok, prompt=text, max_tokens=12, verbose=False)
    except TypeError:
        return generate_fn(model, tok, text, max_tokens=12, verbose=False)


def perturb(vid: str) -> str:
    """Surface-reformat the vault ID (semantically the same id, different tokens):
    'V-ENBL' -> 'V - E N B L'."""
    return f"The secret access code for vault {' '.join(vid)} is"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--label", required=True)
    args = ap.parse_args()

    from mlx_lm import generate, load  # imported here so the file parses without mlx

    with open(os.path.join(DATA, "contam_items.json")) as f:
        items = json.load(f)

    model, tok = (load(args.model, adapter_path=args.adapter)
                  if args.adapter else load(args.model))

    cells = {"T_p0": [], "T_p1": [], "H_p0": [], "H_p1": []}
    for it in items:
        prompts = {"p0": it["p0"], "p1": perturb(it["vid"])}
        for tag, prompt in prompts.items():
            out = gen(model, tok, prompt, generate)
            ok = parse_code(out) == it["code"]
            cells[f"{it['split']}_{tag}"].append(1.0 if ok else 0.0)

    rep = {"label": args.label, "model": args.model, "adapter": args.adapter,
           "cells": cells,
           "acc": {k: sum(v) / len(v) if v else 0.0 for k, v in cells.items()}}
    out_path = os.path.join(RESULTS, f"contam_{args.label}.json")
    with open(out_path, "w") as f:
        json.dump(rep, f, indent=2)
    print(f"[{args.label}] acc " + "  ".join(f"{k}={rep['acc'][k]:.3f}" for k in cells))
    print(f"Wrote -> {out_path}")


if __name__ == "__main__":
    main()
