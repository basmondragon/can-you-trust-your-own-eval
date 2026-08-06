"""Evaluate clean vs contaminated model on the STRUCTURED contamination task.

Companion to contamination_data_structured.py. Runs once for the clean base model
and once for base+LoRA (contaminated). analyze_contamination.py-style PG then shows
that PG isolates the memorized component ON TOP of genuine reasoning (F18): unlike
the v1 vault-code task, here capability is non-zero, so acc(rewrite) sits at the
model's reasoning baseline (OFF FLOOR), and only the trained surface form is boosted.

Backends:
  --backend mlx   : mlx_lm load/generate (local; --adapter for the contaminated run)
  --backend ollama: HTTP to a served model (e.g. the clean base on the DGX/vLLM);
                    no adapter support (used only for the clean off-floor baseline)

Usage:
  python run_contamination_structured.py --backend mlx --model <id> --label clean
  python run_contamination_structured.py --backend mlx --model <id> --adapter adapters_struct --label contaminated
"""
from __future__ import annotations

import argparse
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
RESULTS = os.path.join(HERE, "..", "results")

PROMPT = "Solve the problem. Show brief working, then end with 'ANSWER: <number>'.\n\n{q}"


def extract_answer(text: str):
    """Prefer the number after the last 'ANSWER:'; else the last integer emitted."""
    if not text:
        return None
    m = list(re.finditer(r"ANSWER:\s*(-?\d+)", text, re.IGNORECASE))
    if m:
        return int(m[-1].group(1))
    nums = re.findall(r"-?\d+", text)
    return int(nums[-1]) if nums else None


def make_generator(args):
    if args.backend == "mlx":
        from mlx_lm import generate, load
        model, tok = (load(args.model, adapter_path=args.adapter)
                      if args.adapter else load(args.model))

        def gen(prompt):
            try:
                text = tok.apply_chat_template(
                    [{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=False)
            except Exception:
                text = prompt
            try:
                return generate(model, tok, prompt=text, max_tokens=160, verbose=False)
            except TypeError:
                return generate(model, tok, text, max_tokens=160, verbose=False)
        return gen

    # ollama backend (clean baseline only)
    from runner import OllamaRunner
    r = OllamaRunner()

    def gen(prompt):
        res = r.generate(args.model, prompt, temperature=0.2, max_tokens=160, seed=0)
        return res.text if res.ok else ""
    return gen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["mlx", "ollama"], default="mlx")
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--label", required=True)
    args = ap.parse_args()

    items = json.load(open(os.path.join(DATA, "contam_struct_items.json")))
    gen = make_generator(args)

    # Cell keys match v1 (p0=original phrasing, p1=semantic rewrite) so the existing
    # analyze_contamination.py computes PG directly: use --label struct_clean /
    # struct_contaminated so it reads contam_struct_{clean,contaminated}.json.
    cells = {"T_p0": [], "T_p1": [], "H_p0": [], "H_p1": []}
    for it in items:
        for form, key in (("original", "p0"), ("rewrite", "p1")):
            out = gen(PROMPT.format(q=it[form]))
            ok = extract_answer(out) == it["answer"]
            cells[f"{it['split']}_{key}"].append(1.0 if ok else 0.0)

    acc = {k: (sum(v) / len(v) if v else 0.0) for k, v in cells.items()}
    rep = {"label": args.label, "model": args.model, "adapter": args.adapter,
           "backend": args.backend, "cells": cells, "acc": acc}
    out_path = os.path.join(RESULTS, f"contam_struct_{args.label}.json")
    with open(out_path, "w") as f:
        json.dump(rep, f, indent=2)
    print(f"[{args.label}] " + "  ".join(f"{k}={acc[k]:.3f}" for k in cells))
    print(f"  (off-floor check: acc should be > 0 for a reasoning-capable base; "
          f"contaminated T_orig should exceed T_rewrite)")
    print(f"Wrote -> {out_path}")


if __name__ == "__main__":
    main()
