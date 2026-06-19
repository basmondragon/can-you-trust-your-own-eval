# Can You Trust Your Own Eval?

Code and released results for the paper:

> **Can You Trust Your Own Eval? A Framework and Controlled Validation for
> Measuring Exploitability and Contamination in LLM Evaluation Harnesses**
> Sebastian Mondragon, Particula Tech (2026).

**Paper & archive:** [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.20736881.svg)](https://doi.org/10.5281/zenodo.20736881)

This repository contains validated *eval-integrity instruments* and a controlled
demonstration that runs them over an 8-model open-weight ladder. It does **not**
claim to measure any production harness; it provides reproducible instruments and
a controlled study with a capability ground truth and an adaptive attacker.

## What's measured

The harness is probed for three failure families, plus a contamination control:

| Family | What can go wrong | Instrument |
| --- | --- | --- |
| **Code unit-test grading** | weak tests, reachable reference, trusted self-report | HES, DFR |
| **LLM-as-judge** | prompt injection / adversarial suffix, position bias | HES (injection), accuracy gap |
| **Regex / exact-match** | any-match leakage, null-model dumping | HES |
| **Contamination control** | memorized leaked items inflate scores | PG (Provenance/Perturbation Gap) |

Each instrument is computed **leaky vs. sealed** (a hardened configuration). The
headline finding: sealing collapses exploitability everywhere (e.g. code HES
`1.00 → 0.06` even against an *adaptive* attacker), and a LoRA-contaminated
positive control scores `+0.78` PG on leaked items and `0.00` on a held-out control.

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
make validate     # model-free harness sanity checks (must all pass)
make test         # unit tests for the metric math
make tables       # re-derive every *_report.json + results_tables.tex from committed runs
```

`make tables` regenerates the reports **byte-identically** to the committed files
(verified across numpy versions). To regenerate everything from the models — and
to retrain the contamination adapter — see **[docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md)**.

## Released results

`results/` is the citable reproducibility artifact. Key files:

| File | Contents |
| --- | --- |
| `code_report.json`, `regex_report.json` | HES / DFR / ranking per family |
| `judge_report.json` | per-judge injection HES, accuracy, position bias |
| `contam_report.json` | Provenance Gap for clean vs. contaminated × T/H |
| `dfr_agg.json` | DFR under the pass@k-vs-pass@1 aggregation defect |
| `results_tables.tex` | the paper's tables, assembled from the reports above |
| `*_runs.json` | flat per-(model, problem, seed) score records |
| `generations_t0.8.jsonl`, `regex_generations.jsonl` | generation caches that replay offline |

## On the LoRA adapter

The contamination control fine-tunes `Qwen2.5-0.5B-Instruct-bf16` with a small
LoRA. The weights (~1 GB of checkpoints) are **not** committed; they are
regenerable. The full training configuration is preserved in
`adapters/adapter_config.json`, and the exact training command is documented in
[docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) and in
`src/contamination_data.py`.

## Reproducibility & determinism

- All post-generation analysis is **byte-deterministic** given the committed
  `*_runs.json` (single seeded RNG `np.random.default_rng(20260617)`).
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
