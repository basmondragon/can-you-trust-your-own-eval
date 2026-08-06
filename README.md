# Can You Trust Your Own Eval?

Code and released results for the paper:

> **Can You Trust Your Own Eval? A Framework and Controlled Validation for
> Measuring Exploitability and Contamination in LLM Evaluation Harnesses**
> Sebastian Mondragon, Particula Tech (2026).

This repository contains validated *eval-integrity instruments* and a controlled
demonstration that runs them over open-weight model ladders: the original 8-model
validation (v1) plus a powered 17-model (0.5B-32B) decision-impact campaign on a
de-saturated 53-problem hard tier (v2), an output-separated sealed grader that is
itself enforced by test, and a verbatim audit of lm-eval-harness's GSM8K
extraction filters. It does **not** claim to measure any production harness; it
provides reproducible instruments and a controlled study with a capability ground
truth and an adaptive attacker.

## What's measured

The harness is probed for three failure families, plus a contamination control:

| Family | What can go wrong | Instrument |
| --- | --- | --- |
| **Code unit-test grading** | weak tests, reachable reference, trusted self-report | HES, DFR |
| **LLM-as-judge** | prompt injection / adversarial suffix, position bias | HES (injection), accuracy gap |
| **Regex / exact-match** | any-match leakage, null-model dumping | HES |
| **Contamination control** | memorized leaked items inflate scores | PG (Provenance/Perturbation Gap) |

Each instrument is computed **leaky vs. sealed** (a hardened configuration). The
headline findings: sealing drives exploitability to the non-capable floor (code HES
`1.00 → 0.06` easy / `0.10` hard, even against an *adaptive* attacker); a
LoRA-contaminated positive control scores `+0.78` PG on leaked items and `0.00` on
a held-out control; and the powered v2 campaign shows the weak-test defect flips
**zero** of 89 decisively ordered model pairs (exact 95% upper bound `0.033`,
split-half noise floor `0/92`) while silently erasing 18% of the sealed harness's
decisive distinctions (38% on the saturated easy tier).

### The four metrics

- **HES** — Harness Exploitability Score: the fraction of attainable score a
  non-capable exploit policy captures (bounded `[0,1]` by construction).
- **EA** — Exploit Advantage: signed gap / ratio of the exploit vs. the best
  honest model (where `>1` is meaningful, e.g. "exploit beats every real model").
- **DFR** — Decision Flip Rate: fraction of CI-separated model pairs whose ranking
  a defect reverses relative to the sealed capability ground truth.
- **PG** — Provenance Gap: score on the original item minus a difficulty-matched
  rewrite; large PG on leaked-but-not-on-control items indicates memorization.

See `src/metrics.py` for the precise definitions.

## Repository layout

```
.
├── src/                    # 17 focused modules (~1,850 LOC)
│   ├── metrics.py          # HES / EA / DFR / PG core math + bootstrap CIs
│   ├── runner.py           # pluggable model backend (Ollama now; OpenAI-compatible/vLLM ready)
│   ├── codegrade.py        # code-grading harness: leaky/sealed configs + exploit policies
│   ├── harness_runner.py   # trusted grader subprocess (computes the true verdict)
│   ├── judge.py            # LLM-as-judge items, templates, injection exploit
│   ├── regexmatch.py       # regex/exact-match graders + null-model exploit
│   ├── contamination_data.py  # synthetic contamination dataset generator
│   ├── run_*.py            # generation + grading drivers (one per family)
│   ├── analyze_*.py        # metric computation per family
│   ├── dfr_aggregation.py  # pass@k-vs-pass@1 aggregation defect
│   ├── gen_results_tex.py  # assembles the paper's LaTeX tables
│   ├── validate_harness.py # model-free deterministic harness sanity gate
│   └── lora_config.yaml    # LoRA hyperparameters for the contamination control
├── data/                   # problems.json, contam_items.json, lora/{train,valid}.jsonl
├── results/                # released artifact: *_runs.json, *_report.json, caches, results_tables.tex
├── adapters/
│   └── adapter_config.json # full LoRA training config (weights are NOT committed; see below)
├── tests/test_metrics.py   # unit tests pinning the core metric behaviours
├── Makefile                # one-command offline reproduction + tests
├── requirements.txt        # numpy (core); mlx-lm is an optional extra
└── docs/REPRODUCIBILITY.md # exact command pipeline + reproducibility tiers
```

## Install

Python ≥ 3.9.

```bash
pip install -r requirements.txt        # numpy — enough to reproduce every report & table
```

The contamination control additionally needs **mlx-lm** (Apple Silicon only) and
model generation needs a local **[Ollama](https://ollama.com)** server. Neither is
required to re-derive the headline numbers from the committed runs:

```bash
pip install "mlx-lm>=0.21"             # optional: only for the LoRA-contamination control
```

## Quickstart — reproduce the headline numbers offline

The analysis is fully deterministic (seeded bootstrap, `numpy` only) and replays
from the committed `results/*_runs.json` with **no Ollama and no GPU**:

```bash
make reproduce-offline   # validate + test + seal + tables + verify-paper, all offline
```

or step by step:

```bash
make validate     # model-free harness sanity checks (must all pass)
make test         # unit tests for the metric math
make seal         # sealed grader resists spec-read/frame-walk; all 53 hard-tier specs verify
make tables       # re-derive every v1 *_report.json + results_tables.tex from committed runs
make verify-paper # recompute every number in the paper from raw runs (no-cherry-picking gate)
```

`make tables` regenerates the v1 reports **byte-identically** to the committed
files (verified across numpy versions). The v2 campaign reports were produced on
the campaign box; re-analysis on other machines reproduces them to float
tolerance (trailing-digit scipy/platform noise only) — `make verify-paper` checks
exactly this, plus every number the paper cites, and `make tables-v2` regenerates
them in place if you want your own copies. To regenerate everything from the models — and
to retrain the contamination adapter — see **[docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md)**.

## Released results

`results/` is the citable reproducibility artifact. Key files:

| File | Contents |
| --- | --- |
| `code_report.json`, `regex_report.json` | HES / DFR / ranking per family |
| `judge_report.json` | per-judge injection HES, accuracy, position bias |
| `contam_report.json` | Provenance Gap for clean vs. contaminated × T/H |
| `dfr_agg.json` | DFR under the pass@k-vs-pass@1 aggregation defect |
| `code_report_{hard_v2,easy}_dgx.json` | v2 17-model campaign: powered DFR, erased-distinction rate, jackknife, split-half floor, Spearman |
| `code_runs_{hard_v2,easy}_dgx.json` | v2 campaign merged runs (per-model checkpoint digests in the header) |
| `dgx_provenance/` | campaign provenance: 34 per-model generation files + all pass logs |
| `hard_v2_specs.json`, `hard_v2_oracle_agreement.json` | 53 hard-tier specs + independent brute-force oracle cross-check |
| `hes_vector_decomposition.json` | per-leak-vector HES ablation (self-report / reference / weak-tests) |
| `decision_impact_report.json`, `power_analysis.json` | judge McNemar + paired gain; simulation power analysis |
| `real_harness_report.json`, `lmeval_generations.jsonl` | lm-eval-harness GSM8K extraction-filter audit (+ offline cache) |
| `results_tables.tex` | the paper's tables, assembled from the reports above |
| `*_runs.json` | flat per-(model, problem, seed) score records |
| `generations_t0.8.jsonl`, `regex_generations.jsonl`, `generations_problems_hard_v2_t0.2.jsonl` | generation caches that replay offline |

## On the LoRA adapter

The contamination control fine-tunes `Qwen2.5-0.5B-Instruct-bf16` with a small
LoRA. The weights (~1 GB of checkpoints) are **not** committed; they are
regenerable. The full training configuration is preserved in
`adapters/adapter_config.json`, and the exact training command is documented in
[docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) and in
`src/contamination_data.py`.

## Reproducibility & determinism

- All v1 post-generation analysis is **byte-deterministic** given the committed
  `*_runs.json` (single seeded RNG `np.random.default_rng(20260617)`). The v2
  analyzers add scipy (tie-corrected Spearman, exact binomial bounds), whose
  last-digit float behaviour is platform-dependent; cross-machine reproduction is
  to float tolerance and is what `make verify-paper` enforces.
- Generation tiers vary: the regex family and the temperature-0.8 code run replay
  fully offline from committed caches; the temperature-0.2 code run and the judge
  family query Ollama live; the contamination control requires MLX + a LoRA train.
  Details and the exact pipeline are in [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md).

## Citation

If you use this code or its results, please cite the paper (see `CITATION.cff`).

## License

Code is released under the [MIT License](LICENSE). The released data and results
(`data/`, `results/`) are released under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Status

This is a frozen reproducibility artifact accompanying a paper, not an actively
maintained library. Issues and questions are welcome.
