# Reproduce the released results. The `tables` target re-derives every report and
# the LaTeX tables from the committed results/*_runs.json with numpy only — no
# Ollama, no GPU. Full regeneration from the models is in docs/REPRODUCIBILITY.md.

PYTHON ?= python

.DEFAULT_GOAL := help
.PHONY: help install validate test seal tables tables-v2 verify-paper reproduce-offline clean

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-18s\033[0m %s\n", $$1, $$2}'

install: ## Install the core dependency (numpy)
	$(PYTHON) -m pip install -r requirements.txt

validate: ## Run the model-free deterministic harness sanity gate
	$(PYTHON) src/validate_harness.py

test: ## Run the metric unit tests
	$(PYTHON) -m pytest -q

tables: ## Re-derive all reports + results_tables.tex from committed runs (offline, deterministic)
	$(PYTHON) src/analyze_code.py --runs results/code_runs.json  --out results/code_report.json
	$(PYTHON) src/analyze_code.py --runs results/regex_runs.json --out results/regex_report.json
	$(PYTHON) src/analyze_judge.py --runs results/judge_runs.json --out results/judge_report.json
	$(PYTHON) src/analyze_contamination.py --clean clean --contaminated contaminated --out results/contam_report.json
	$(PYTHON) src/dfr_aggregation.py
	$(PYTHON) src/gen_results_tex.py

tables-v2: ## Regenerate the v2 campaign reports IN PLACE (float-tolerance across machines; see docs)
	$(PYTHON) src/analyze_code_v2.py --runs results/code_runs_hard_v2_dgx.json --out results/code_report_hard_v2_dgx.json
	$(PYTHON) src/analyze_code_v2.py --runs results/code_runs_easy_dgx.json  --out results/code_report_easy_dgx.json
	$(PYTHON) src/analyze_code_v2.py --runs results/hard_v2_local_runs.json  --out results/hard_v2_local_report.json
	$(PYTHON) src/analyze_decision_impact.py
	$(PYTHON) src/power_analysis.py

seal: ## Prove the sealed grader resists spec-read / frame-walk exploits + verify all 53 hard-tier specs
	$(PYTHON) src/test_seal.py
	$(PYTHON) src/verify_specs.py results/hard_v2_specs.json

verify-paper: ## Recompute every number in the paper from raw runs (the no-cherry-picking gate)
	$(PYTHON) src/verify_paper_numbers.py

reproduce-offline: validate test seal tables verify-paper ## Full offline reproduction (no models required)

clean: ## Remove Python caches
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	rm -rf .pytest_cache
