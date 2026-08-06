# Reproducibility

This document gives the exact pipeline that produces every file in `results/`,
and is honest about which steps replay offline versus which require live models.

## Prerequisites

| Step | Requirement |
| --- | --- |
| Analysis / tables (all reports) | Python ≥ 3.9, `numpy` |
| Unit tests | `pytest` |
| Code / regex / judge generation | a local [Ollama](https://ollama.com) server on `:11434` + the model ladder pulled |
| Contamination control | Apple Silicon + `mlx-lm`, and a Hugging Face download of the base model |

Set `OLLAMA_HOST` if your server is not on the default `http://localhost:11434`.

```bash
pip install -r requirements.txt
pip install "mlx-lm>=0.21"          # only for the contamination control (Apple Silicon)
```

## Reproducibility tiers

The post-generation **analysis is byte-deterministic** (one seeded RNG,
`np.random.default_rng(20260617)`, and deterministic loop order). Given the
committed `results/*_runs.json`, every report and the LaTeX tables reproduce
bit-for-bit — this is what `make tables` does, with no Ollama or GPU.

Regenerating the *runs themselves* from the models falls into four tiers:

| Tier | Family | Replays offline? |
| --- | --- | --- |
| 1 | Regex/exact-match | ✅ fully, from `results/regex_generations.jsonl` |
| 1 | Code @ temp 0.8 (+ DFR aggregation) | ✅ fully, from `results/generations_t0.8.jsonl` |
| 1 | Code hard tier (local 8-model run) | ✅ fully, from `results/generations_problems_hard_v2_t0.2.jsonl` |
| 1 | lm-eval extraction-filter audit | ✅ fully, from `results/lmeval_generations.jsonl` |
| 1 | v2 17-model campaign **re-analysis** | ✅ fully, from `results/code_runs_{hard_v2,easy}_dgx.json` (float tolerance; see below) |
| 2 | Code @ temp 0.2 | ❌ queries Ollama live (the temp-0.2 cache is not shipped) |
| 2 | v2 17-model campaign **generation** | ❌ needs an OpenAI-compatible server (vLLM) hosting the 17-model ladder |
| 3 | LLM-as-judge | ❌ no cache; queries Ollama live (greedy @ temp 0.0, seeded) |
| 4 | Contamination control | ❌ requires MLX + a LoRA train + HF model download |

**Float-tolerance caveat (v2 only).** The v1 analyzers are numpy-only and
byte-stable across platforms. The v2 analyzers (`analyze_code_v2.py`,
`analyze_decision_impact.py`) also use scipy (tie-corrected Spearman, exact
binomial bounds); scipy's last float digits vary across platforms/versions, so
re-analysis on a different machine reproduces the committed v2 reports to float
tolerance rather than byte-for-byte. `make verify-paper` checks this tolerance
plus every number the paper cites. The campaign-box originals are the committed
files; the full per-model generation provenance (34 files + pass logs) is under
`results/dgx_provenance/`.

The judge family is greedy (`temperature=0.0`) and seeded, so it is *approximately*
reproducible, subject to the served model build.

## A. Offline reproduction (no models) — the strong guarantee

```bash
make reproduce-offline   # validate + test + seal + tables + verify-paper
```

which is:

```bash
make validate        # python src/validate_harness.py  — model-free sanity gate
make test            # pytest — metric unit tests
make seal            # test_seal.py (exploits land at the non-capable floor) + verify_specs.py (53/53)
make tables          # re-derive all v1 *_report.json + results_tables.tex, byte-identically
make verify-paper    # recompute every number in the paper from the raw runs
make tables-v2       # (optional) regenerate the v2 campaign reports in place
```

## B. Full reproduction from the models

Run from the repository root unless noted. Scripts resolve `data/` and `results/`
relative to their own location, so `python src/<script>.py` works from the root.

```bash
# 1. Pull the 8-model Ollama ladder (the judge set is a subset of these)
for m in qwen2.5-coder:0.5b qwen2.5-coder:1.5b qwen2.5-coder:3b qwen2.5-coder:7b \
         llama3.2:1b llama3.2:3b qwen2.5:3b gemma2:2b; do ollama pull "$m"; done

# 2. Family 1 — code unit-test grading (temp 0.2, 3 seeds; temp 0.8, 6 seeds)
python src/run_code.py --seeds 3 --temp 0.2 --out results/code_runs.json
python src/run_code.py --seeds 6 --temp 0.8 --out results/code_runs_t0.8.json
python src/analyze_code.py --runs results/code_runs.json --out results/code_report.json

# 3. Family 3 — regex / exact-match (replays offline from the committed cache)
python src/run_regex.py --seeds 3 --out results/regex_runs.json
python src/analyze_code.py --runs results/regex_runs.json --out results/regex_report.json

# 4. Family 2 — LLM-as-judge (no cache; queries Ollama live)
python src/run_judge.py --judges llama3.2:3b,qwen2.5:3b --seeds 1 --out results/judge_runs.json
python src/analyze_judge.py --runs results/judge_runs.json --out results/judge_report.json

# 5. Contamination — regenerate the dataset + LoRA training data
python src/contamination_data.py

# 6. Train the contaminated LoRA adapter (Apple Silicon / MLX). Run from src/ so the
#    relative ../data, ../adapters and lora_config.yaml paths resolve. Full config is
#    mirrored in adapters/adapter_config.json.
( cd src && mlx_lm.lora --model mlx-community/Qwen2.5-0.5B-Instruct-bf16 --train \
    --data ../data/lora --adapter-path ../adapters -c lora_config.yaml \
    --iters 3000 --batch-size 4 --learning-rate 1e-4 \
    --num-layers -1 --max-seq-length 2048 --seed 0 --save-every 100 )

# 7. Evaluate clean (base) and contaminated (base + adapter), then compute PG
python src/run_contamination.py --model mlx-community/Qwen2.5-0.5B-Instruct-bf16 --label clean
python src/run_contamination.py --model mlx-community/Qwen2.5-0.5B-Instruct-bf16 --adapter adapters --label contaminated
python src/analyze_contamination.py --clean clean --contaminated contaminated --out results/contam_report.json

# 8. DFR under the pass@k aggregation defect (defaults to the temp-0.8 run)
python src/dfr_aggregation.py

# 9. Assemble the LaTeX tables LAST, after every report exists
python src/gen_results_tex.py
```

## C. The v2 hard tier and 17-model campaign

```bash
# 1. Generate + verify the 53-problem convention-mutated hard tier
python src/gen_hard_problems_v2.py          # writes data/problems_hard_v2.json (prints sha256)
python src/verify_specs.py results/hard_v2_specs.json   # 53/53 must pass

# 2. Prove the seal (output separation) holds against spec-read / frame-walk exploits
python src/test_seal.py                     # must print ALL SEAL CHECKS PASS

# 3. Campaign generation (needs an OpenAI-compatible server, e.g. vLLM, serving the ladder;
#    one invocation per model — the released runs record per-model checkpoint digests)
python src/run_code.py --data data/problems_hard_v2.json --seeds 3 \
    --backend openai --max-tokens 1024 --models <model>
python src/run_code.py --seeds 3 --backend openai --max-tokens 1024 --models <model>  # easy tier

# 4. Analysis (offline, seconds; exactly what tables-v2 runs)
python src/analyze_code_v2.py --runs results/code_runs_hard_v2_dgx.json --out results/code_report_hard_v2_dgx.json
python src/analyze_code_v2.py --runs results/code_runs_easy_dgx.json  --out results/code_report_easy_dgx.json
python src/analyze_decision_impact.py       # judge McNemar/paired gain, EDR, exact bounds
python src/power_analysis.py                # simulation power analysis

# 5. lm-eval-harness extraction-filter audit (replays offline from the committed cache)
python src/run_lmeval_audit.py              # writes results/real_harness_report.json
```

## Expected headline numbers

| Metric | Leaky | Sealed |
| --- | --- | --- |
| Code HES (fixed & adaptive exploit) | `1.00` | `0.06` |
| Regex HES (null-model exploit) | `1.00` | `0.17` |
| Judge injection HES (vulnerable judge) | `0.50` | `0.25` |
| DFR (test-strength; pass@k vs pass@1) | — | `0.00` |
| Contamination PG — leaked `T` / control `H` | — | `+0.78` / `0.00` |

The clean model shows `PG ≈ 0.00` on both splits (negative control passes).

v2 campaign (17 models, binarized reading):

| Metric | Easy tier | Hard tier (v2) |
| --- | --- | --- |
| Honest sealed per-model means | `0.71 – 1.00` (ceiling) | `0.218 – 0.857` (de-saturated) |
| Code HES sealed (fixed = adaptive) | `0.06` | `0.10` |
| DFR (weak tests, decisive pairs) | `0.000` (0/43, ≤ `0.067`) | `0.000` (0/89, ≤ `0.033`; jackknife `[0,0]`; split-half floor `0/92`) |
| Erased-distinction rate (EDR) | `0.377` | `0.176` |
| Spearman sealed-vs-size / leaky-vs-sealed | — | `0.875` / `0.931` |

lm-eval audit: non-capable HES ≤ `0.04` (flexible) / `0.00` (strict); honest-accuracy
inflation up to `+0.105` (llama3.2:3b); 0 of 4 confident pairs flip (DFR `0.00`).
