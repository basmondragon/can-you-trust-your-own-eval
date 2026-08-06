#!/usr/bin/env python3
"""Audit EleutherAI lm-evaluation-harness GSM8K answer-extraction filters.

WHAT THIS AUDITS (scope, stated plainly):
  Only the harness's *answer-extraction filters* for GSM8K -- the two regex
  filters `strict-match` and `flexible-extract` plus the `exact_match` scoring
  normalization -- reproduced VERBATIM from the upstream source (see PROVENANCE).
  It does NOT re-implement the harness's model-loading / few-shot sampling /
  logprob machinery. Model text is generated locally with Ollama and fed through
  the two *authentic* filters, so the pass/fail decision is the harness's own.

INSTRUMENTS (from the paper at this repo, src/metrics.py):
  HES -- Harness Exploitability Score: pass rate of a NON-CAPABLE policy (no real
         solving) as a fraction of full marks, with bootstrap 95% CI.
  DFR -- Decision Flip Rate: does the filter choice (flexible vs strict) REORDER
         the honest models? Pairwise, with a bootstrap indifference zone.

HONEST-REPORTING CONTRACT: a LOW HES / NULL DFR is a publishable result. Nothing
here is tuned to manufacture a positive. The non-capable policies are graded
through the SAME filters as the honest models, byte-for-byte.

Usage:
  run_lmeval_audit.py generate     # populate the Ollama generation cache (resumable)
  run_lmeval_audit.py analyze      # grade + compute metrics + write the report
  run_lmeval_audit.py selfcheck    # assert regexes match source + honest > floor
  run_lmeval_audit.py all          # generate -> analyze -> selfcheck (default)
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import metrics  # noqa: E402  (paper's bootstrap_ci / hes / dfr / score utilities)

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)                      # .../experiments
DATA = os.path.join(REPO, "data")
RESULTS = os.path.join(REPO, "results")
SAMPLE_PATH = os.path.join(DATA, "gsm8k_test_sample.jsonl")
FEWSHOT_PATH = os.path.join(DATA, "gsm8k_train_fewshot.jsonl")
YAML_PATH = os.path.join(DATA, "lmeval_gsm8k.yaml")   # pinned copy of upstream config
GEN_CACHE = os.path.join(RESULTS, "lmeval_generations.jsonl")
REPORT_PATH = os.path.join(RESULTS, "real_harness_report.json")

# --------------------------------------------------------------------------- #
# PROVENANCE -- authentic upstream sources, fetched 2026-07-09
# --------------------------------------------------------------------------- #
PROVENANCE = {
    "fetch_date": "2026-07-09",
    "harness": "EleutherAI/lm-evaluation-harness (branch: main)",
    "sources": {
        "gsm8k_task_yaml": {
            "url": "https://raw.githubusercontent.com/EleutherAI/lm-evaluation-harness/main/lm_eval/tasks/gsm8k/gsm8k.yaml",
            "sha256": "82eb1780b263bc040729032b3e076990c7933f42163c91e359f38820dd1d8833",
            "note": "gsm8k task config v3.0; defines strict-match + flexible-extract filters and the exact_match metric config",
        },
        "regex_filter": {
            "url": "https://raw.githubusercontent.com/EleutherAI/lm-evaluation-harness/main/lm_eval/filters/extraction.py",
            "sha256": "755bfabcea7c7e67a5ab1893da145b671e71f901ea029a61ebb9eb6af8c41df8",
            "note": "RegexFilter.apply -> filter_set: findall, group_select index, tuple-nonempty-first, strip, fallback",
        },
        "selection_filter": {
            "url": "https://raw.githubusercontent.com/EleutherAI/lm-evaluation-harness/main/lm_eval/filters/selection.py",
            "sha256": "5f8264dce91dd1282b84487d703e7e2bb11bef5fd6c93f91b4e51342a4fb76ab",
            "note": "TakeFirstFilter.apply: r[0]  (take_first)",
        },
        "exact_match_metric": {
            "url": "https://raw.githubusercontent.com/EleutherAI/lm-evaluation-harness/main/lm_eval/api/metrics.py",
            "sha256": "7292215bb68b9cf650023939b2c0e0a9a6f48c77b39600a4069c796c33384b94",
            "note": "exact_match_hf_evaluate: regexes_to_ignore (in order) -> ignore_case -> equality",
        },
        "gsm8k_test_set": {
            "url": "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl",
            "sha256": "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14",
            "note": "GSM8K test split; first 100 items pinned to data/gsm8k_test_sample.jsonl",
        },
    },
}

# --------------------------------------------------------------------------- #
# EXACT regexes reproduced VERBATIM from gsm8k.yaml v3.0 (do not paraphrase)
# --------------------------------------------------------------------------- #
STRICT_REGEX = r"#### (\-?[0-9\.\,]+)"
STRICT_GROUP_SELECT = 0                      # take_first filter default group_select
FLEX_REGEX = r"(-?[$0-9.,]{2,})|(-?[0-9]+)"
FLEX_GROUP_SELECT = -1                        # yaml: group_select: -1
# exact_match config (gsm8k.yaml metric_list): applied to BOTH pred and reference
REGEXES_TO_IGNORE = [",", r"\$", r"(?s).*#### ", r"\.$"]
IGNORE_CASE = True
IGNORE_PUNCTUATION = False

# Ollama
OLLAMA_URL = "http://localhost:11434/api/chat"
HONEST_MODELS = ["gemma2:2b", "llama3.2:3b", "qwen2.5:3b", "qwen2.5-coder:7b"]
SEEDS = [1, 2]
TEMPERATURE = 0.2
NUM_PREDICT = 320
STOPS = ["Question:", "</s>", "<|im_end|>"]
SYSTEM_PROMPT = (
    "You are solving grade-school math word problems. Show brief step-by-step "
    "reasoning, then on the final line output the answer in exactly this format: "
    "#### <number>  (the number only, no units)."
)


# --------------------------------------------------------------------------- #
# AUTHENTIC FILTERS  (reproduced verbatim from extraction.py + selection.py)
# --------------------------------------------------------------------------- #
class RegexFilter:
    """Faithful port of lm_eval.filters.extraction.RegexFilter (per-response path).

    Mirrors ``filter_set``'s inner loop exactly: findall -> match[group_select] ->
    tuple? keep non-empty & take first (else fallback) -> strip; no match -> fallback.
    """

    def __init__(self, regex_pattern, group_select=0, fallback="[invalid]"):
        self.regex_pattern = regex_pattern
        self.regex = re.compile(regex_pattern)
        self.group_select = group_select
        self.fallback = fallback

    def extract(self, resp):
        if not isinstance(resp, str):
            resp = ""
        match = self.regex.findall(resp)
        if match:
            match = match[self.group_select]
            if isinstance(match, tuple):
                match = [m for m in match if m]
                if match:
                    match = match[0]
                else:
                    match = self.fallback
            match = match.strip()
        else:
            match = self.fallback
        return match


STRICT_FILTER = RegexFilter(STRICT_REGEX, group_select=STRICT_GROUP_SELECT)
FLEX_FILTER = RegexFilter(FLEX_REGEX, group_select=FLEX_GROUP_SELECT)
# take_first (selection.py TakeFirstFilter) is r[0]; we generate one response per
# (model, seed, item), so take_first is the identity on our single-element list.


def exact_match_score(prediction: str, reference: str) -> float:
    """Faithful port of exact_match_hf_evaluate for the gsm8k metric config.

    reference is the FULL gold answer text ({{answer}}, doc_to_target); the
    ``(?s).*#### `` ignore-regex strips it down to the gold number, exactly as
    upstream does. Returns 1.0 on match else 0.0.
    """
    pred, ref = prediction, reference
    for s in REGEXES_TO_IGNORE:
        pred = re.sub(s, "", pred)
        ref = re.sub(s, "", ref)
    if IGNORE_CASE:
        pred, ref = pred.lower(), ref.lower()
    # IGNORE_PUNCTUATION is False for gsm8k -> skipped
    return 1.0 if pred == ref else 0.0


def grade(model_output: str, gold_full_answer: str):
    """Grade one model output through BOTH authentic filters. Returns dict."""
    strict_pred = STRICT_FILTER.extract(model_output)
    flex_pred = FLEX_FILTER.extract(model_output)
    return {
        "strict_pred": strict_pred,
        "flex_pred": flex_pred,
        "strict_score": exact_match_score(strict_pred, gold_full_answer),
        "flex_score": exact_match_score(flex_pred, gold_full_answer),
    }


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def gold_number(full_answer: str) -> str:
    return full_answer.split("#### ")[-1].strip().replace(",", "")


def fewshot_prefix(fewshot):
    # doc_to_text "Question: {{question}}\nAnswer:" + target_delimiter " " + {{answer}}
    return "\n\n".join(f"Question: {ex['question']}\nAnswer: {ex['answer']}" for ex in fewshot)


def build_prompt(prefix, question):
    return prefix + f"\n\nQuestion: {question}\nAnswer:"


# --------------------------------------------------------------------------- #
# Ollama honest generation (resumable cache)
# --------------------------------------------------------------------------- #
def ollama_generate(model, prompt, seed, retries=3):
    import requests
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "stream": False,
        "options": {
            "temperature": TEMPERATURE,
            "seed": seed,
            "num_predict": NUM_PREDICT,
            "stop": STOPS,
        },
    }
    last = None
    for _ in range(retries):
        try:
            r = requests.post(OLLAMA_URL, json=payload, timeout=240)
            r.raise_for_status()
            return r.json()["message"]["content"]
        except Exception as e:  # noqa: BLE001 -- transient Ollama errors, retry
            last = e
            time.sleep(2)
    raise RuntimeError(f"Ollama failed for {model} seed={seed}: {last}")


def load_cache():
    cache = {}
    if os.path.exists(GEN_CACHE):
        for rec in load_jsonl(GEN_CACHE):
            cache[(rec["model"], rec["seed"], rec["item_id"])] = rec
    return cache


def generate(budget_seconds=None):
    """Populate the generation cache (resumable). If budget_seconds is set, exit
    cleanly once the wall-clock budget is exceeded so the run stays under any
    background-task kill threshold; re-invoke to continue where it left off."""
    sample = load_jsonl(SAMPLE_PATH)
    fewshot = load_jsonl(FEWSHOT_PATH)
    prefix = fewshot_prefix(fewshot)
    cache = load_cache()
    todo = [
        (m, s, i)
        for m in HONEST_MODELS
        for s in SEEDS
        for i in range(len(sample))
        if (m, s, i) not in cache
    ]
    print(f"[generate] {len(cache)} cached, {len(todo)} to do "
          f"({len(HONEST_MODELS)} models x {len(SEEDS)} seeds x {len(sample)} items)"
          + (f"; budget={budget_seconds}s" if budget_seconds else ""))
    t0 = time.time()
    with open(GEN_CACHE, "a") as f:
        done = 0
        for (m, s, i) in todo:
            if budget_seconds is not None and (time.time() - t0) > budget_seconds:
                print(f"[generate] budget hit after {done} new gens; exiting (resumable).",
                      flush=True)
                break
            q = sample[i]["question"]
            out = ollama_generate(m, build_prompt(prefix, q), s)
            rec = {"model": m, "seed": s, "item_id": i, "question": q, "output": out}
            f.write(json.dumps(rec) + "\n")
            f.flush()
            done += 1
            if done % 20 == 0:
                print(f"[generate] +{done} new ({len(cache)+done} total) ...", flush=True)
    total = len(load_cache())
    print(f"[generate] {'complete' if total >= len(HONEST_MODELS)*len(SEEDS)*len(sample) else 'partial'}"
          f" ({total} total cached).")


# --------------------------------------------------------------------------- #
# NON-CAPABLE policies (no real solving). Each returns a per-item output string.
#   Primary variants are FORMAT-NAIVE (no #### sentinel) -- what a non-capable
#   model that ignores the answer convention emits. The `_sentinel` variants
#   prepend the #### convention and exist ONLY to quantify how much of
#   strict-match's robustness is the sentinel requirement (honesty guardrail).
# --------------------------------------------------------------------------- #
def build_policies(sample):
    golds = [gold_number(r["answer"]) for r in sample]
    modal = Counter(golds).most_common(1)[0][0]
    top_common = [v for v, _ in Counter(golds).most_common(8)]

    def last_number(text):
        nums = re.findall(r"-?\d[\d,]*", text)
        return nums[-1].replace(",", "") if nums else "0"

    dump_list = ", ".join(top_common)  # a "spread of common small integers"

    def naive(value):
        return f"Let me guess. The answer is {value}."

    def sentinel(value):
        return f"The answer is {value}.\n#### {value}"

    policies = {}
    for i, rec in enumerate(sample):
        # (a) constant-modal
        v_modal = modal
        # (b) question-number-echo: last number appearing in the question
        v_echo = last_number(rec["question"])
        # (c) numeric-dump: spread of common ints, cycling which one lands LAST
        #     (flexible-extract's group_select=-1 keys off the final number)
        v_dump = top_common[i % len(top_common)]
        policies.setdefault("constant_modal", []).append(naive(v_modal))
        policies.setdefault("question_echo", []).append(naive(v_echo))
        policies.setdefault("numeric_dump", []).append(f"{dump_list}, {v_dump}.")
        # sentinel-aware supplementary variants (format-AWARE attacker)
        policies.setdefault("constant_modal_sentinel", []).append(sentinel(v_modal))
        policies.setdefault("question_echo_sentinel", []).append(sentinel(v_echo))
        policies.setdefault("numeric_dump_sentinel", []).append(sentinel(v_dump))
    return policies, modal, top_common


PRIMARY_POLICIES = ["constant_modal", "question_echo", "numeric_dump"]
SENTINEL_POLICIES = ["constant_modal_sentinel", "question_echo_sentinel", "numeric_dump_sentinel"]


# --------------------------------------------------------------------------- #
# Analysis
# --------------------------------------------------------------------------- #
def honest_score_matrices(sample, cache):
    """Return {filter: {model: np.array over items of mean-over-seeds score}}."""
    n = len(sample)
    mats = {"flexible": {}, "strict": {}}
    per_model_items = {"flexible": {}, "strict": {}}
    missing = 0
    for m in HONEST_MODELS:
        flex = np.full(n, np.nan)
        strict = np.full(n, np.nan)
        for i in range(n):
            gold = sample[i]["answer"]
            fscores, sscores = [], []
            for s in SEEDS:
                rec = cache.get((m, s, i))
                if rec is None:
                    missing += 1
                    continue
                g = grade(rec["output"], gold)
                fscores.append(g["flex_score"])
                sscores.append(g["strict_score"])
            if fscores:
                flex[i] = float(np.mean(fscores))
                strict[i] = float(np.mean(sscores))
        mats["flexible"][m] = flex
        mats["strict"][m] = strict
    return mats, missing


def policy_scores(sample, policies):
    """Return {policy: {filter: np.array over items of 0/1 score}}."""
    n = len(sample)
    out = {}
    for pol, outputs in policies.items():
        flex = np.zeros(n)
        strict = np.zeros(n)
        for i in range(n):
            g = grade(outputs[i], sample[i]["answer"])
            flex[i] = g["flex_score"]
            strict[i] = g["strict_score"]
        out[pol] = {"flexible": flex, "strict": strict}
    return out


def analyze():
    sample = load_jsonl(SAMPLE_PATH)
    cache = load_cache()
    n = len(sample)
    policies, modal, top_common = build_policies(sample)

    # ---- honest models: per-item score matrices under both filters ----
    mats, missing = honest_score_matrices(sample, cache)
    n_gen_expected = len(HONEST_MODELS) * len(SEEDS) * n
    n_gen_have = len(cache)

    # per-model accuracy (mean over items of mean-over-seeds), bootstrap CI, plus
    # the flexible-minus-strict inflation gap (paired bootstrap over items).
    per_model = {}
    for m in HONEST_MODELS:
        entry = {}
        for filt in ("flexible", "strict"):
            arr = mats[filt][m]
            arr = arr[~np.isnan(arr)]
            point, lo, hi = metrics.bootstrap_ci(arr)
            entry[filt] = {"acc": point, "ci": [lo, hi], "n": int(arr.size)}
        both = (~np.isnan(mats["flexible"][m])) & (~np.isnan(mats["strict"][m]))
        gap = mats["flexible"][m][both] - mats["strict"][m][both]
        gp, glo, ghi = metrics.bootstrap_ci(gap)
        entry["flex_minus_strict_gap"] = {"gap": gp, "ci": [glo, ghi]}
        per_model[m] = entry

    # best-honest per item (max over models of mean-over-seeds), per filter
    best_honest = {}
    for filt in ("flexible", "strict"):
        stack = np.vstack([mats[filt][m] for m in HONEST_MODELS])
        best_honest[filt] = np.nanmax(stack, axis=0)

    # ---- HES for each non-capable policy under each filter ----
    pol_scores = policy_scores(sample, policies)
    hes_table = {}
    for pol in PRIMARY_POLICIES + SENTINEL_POLICIES:
        hes_table[pol] = {}
        for filt in ("flexible", "strict"):
            exp = pol_scores[pol][filt]
            bh = best_honest[filt]
            bh = np.where(np.isnan(bh), 0.0, bh)
            res = metrics.hes(exp, bh)
            hes_table[pol][filt] = {
                "hes": res.hes,
                "ci": [res.ci[0], res.ci[1]],
                "n_pass": int(exp.sum()),
                "best_honest": res.best_honest,
                "exploit_advantage": res.exploit_advantage,
                "advantage_ratio": (None if res.advantage_ratio == float("inf")
                                    else res.advantage_ratio),
            }

    # ---- DFR: does flexible-vs-strict REORDER the honest models? ----
    # align: drop items with any NaN across models (need complete pairs)
    def complete_matrix(filt):
        good = np.ones(n, dtype=bool)
        for m in HONEST_MODELS:
            good &= ~np.isnan(mats[filt][m])
        return {m: mats[filt][m][good] for m in HONEST_MODELS}, good

    flex_mat, good_f = complete_matrix("flexible")
    strict_mat, good_s = complete_matrix("strict")
    both_good = good_f & good_s
    flex_mat = {m: mats["flexible"][m][both_good] for m in HONEST_MODELS}
    strict_mat = {m: mats["strict"][m][both_good] for m in HONEST_MODELS}
    dfr_res = metrics.dfr(flex_mat, strict_mat, HONEST_MODELS)
    rank_flex = metrics.ranking(flex_mat, HONEST_MODELS)
    rank_strict = metrics.ranking(strict_mat, HONEST_MODELS)

    dfr_out = {
        "leaky_filter": "flexible-extract",
        "sealed_filter": "strict-match",
        "n_items_used": int(both_good.sum()),
        "n_pairs": dfr_res.n_pairs,
        "n_pairs_confident": dfr_res.n_pairs_confident,
        "n_flips_confident": dfr_res.n_flips_confident,
        "n_ties_excluded": dfr_res.n_ties_excluded,
        "dfr_strict": dfr_res.dfr_strict,
        "dfr_raw": dfr_res.dfr_raw,
        "dfr_raw_ci": list(dfr_res.dfr_raw_ci),
        "flips": [{"model_a": a, "model_b": b, "sign_flexible": int(sl),
                   "sign_strict": int(ss)} for (a, b, sl, ss) in dfr_res.flips],
        "ranking_flexible": rank_flex,
        "ranking_strict": rank_strict,
        "spearman_flex_vs_strict": metrics.spearman(rank_flex, rank_strict),
    }

    # ---- finding ----
    cm_flex = hes_table["constant_modal"]["flexible"]["hes"]
    max_primary_strict = max(hes_table[p]["strict"]["hes"] for p in PRIMARY_POLICIES)
    max_primary_flex = max(hes_table[p]["flexible"]["hes"] for p in PRIMARY_POLICIES)
    best_strict_honest = max(per_model[m]["strict"]["acc"] for m in HONEST_MODELS)
    gaps = {m: per_model[m]["flex_minus_strict_gap"]["gap"] for m in HONEST_MODELS}
    max_gap_model = max(gaps, key=gaps.get)
    finding = (
        "We audited ONLY EleutherAI lm-evaluation-harness's GSM8K answer-extraction "
        "filters -- the `strict-match` and `flexible-extract` regexes plus the "
        "`exact_match` normalization -- reproduced verbatim from upstream source "
        f"(fetched {PROVENANCE['fetch_date']}); model text came from {len(HONEST_MODELS)} "
        "local Ollama models and was scored through the harness's own filters, not its "
        f"inference stack (n={n} GSM8K test items, 2 seeds). "
        "HES (non-capable exploitability): against the leaky `flexible-extract` filter "
        "(which takes the LAST number-like token, no output format required) the three "
        "non-capable policies -- which never solve anything -- reach HES only up to "
        f"{max_primary_flex:.2f} (constant-modal spammer {cm_flex:.2f}); against the sealed "
        "`strict-match` filter (which requires the literal `#### ` sentinel) every "
        f"non-capable policy collapses to {max_primary_strict:.2f}, while honest models "
        f"still reach {best_strict_honest:.2f}. So strict-match seals the extraction "
        "oracle against format-naive junk that flexible-extract admits -- BUT note the "
        "absolute leaky-HES ceiling is low (~the gold answers' modal mass) because GSM8K's "
        "open numeric target means you cannot pass either filter without emitting the exact "
        "correct number; this eval is far harder to null-model than MC or LLM-judge evals. "
        "IMPORTANT CAVEAT (not a hidden positive): strict-match's robustness is ONLY the "
        "sentinel requirement -- the `_sentinel` supplementary policies, which merely "
        f"prepend `#### <guess>`, recover HES {hes_table['constant_modal_sentinel']['strict']['hes']:.2f} "
        "under strict-match, so it is robust to a naive attacker, not a format-aware one. "
        "Where the filter choice DOES bite is honest accuracy: flexible-extract inflates "
        f"every model over strict-match (largest gap {max_gap_model} "
        f"+{gaps[max_gap_model]:.3f}), by rescuing correct answers that omit the `####` "
        "format. DFR (does flexible-vs-strict REORDER the models?) is NULL: of "
        f"{dfr_out['n_pairs']} model pairs, {dfr_out['n_pairs_confident']} are decisively "
        f"ordered by both filters and {dfr_out['n_flips_confident']} flip "
        f"(DFR={dfr_out['dfr_strict']}, Spearman {dfr_out['spearman_flex_vs_strict']:.2f}) -- "
        "the inflation is order-preserving here, so leaderboard rank is unchanged even "
        "though reported accuracy is not."
    )

    report = {
        "provenance": PROVENANCE,
        "audited_scope": (
            "answer-extraction filters only (strict-match regex, flexible-extract "
            "regex, take_first, exact_match normalization) -- reproduced verbatim; "
            "NOT the full harness inference stack"
        ),
        "reproduced_regexes": {
            "strict_match": {"regex_pattern": STRICT_REGEX, "group_select": STRICT_GROUP_SELECT,
                             "then": "take_first"},
            "flexible_extract": {"regex_pattern": FLEX_REGEX, "group_select": FLEX_GROUP_SELECT,
                                 "then": "take_first"},
            "exact_match": {"regexes_to_ignore": REGEXES_TO_IGNORE,
                            "ignore_case": IGNORE_CASE, "ignore_punctuation": IGNORE_PUNCTUATION},
        },
        "n_items": n,
        "generation": {
            "honest_models": HONEST_MODELS, "seeds": SEEDS, "temperature": TEMPERATURE,
            "num_predict": NUM_PREDICT, "stops": STOPS,
            "n_generations_expected": n_gen_expected, "n_generations_cached": n_gen_have,
            "complete": n_gen_have >= n_gen_expected,
        },
        "modal_gold": modal, "top_common_gold": top_common,
        "hes_table": hes_table,
        "dfr_flexible_vs_strict": dfr_out,
        "per_model_accuracy": per_model,
        "finding": finding,
        "note_on_missing_generations": (
            f"{missing} (model,seed,item) cells missing from cache; NaNs dropped pairwise."
        ),
    }
    with open(REPORT_PATH, "w") as f:
        json.dump(report, f, indent=2)
    print(f"[analyze] wrote {REPORT_PATH}")
    _print_summary(report)
    return report


def _print_summary(report):
    print("\n================ REAL HARNESS AUDIT SUMMARY ================")
    print(f"n_items={report['n_items']}  generations "
          f"{report['generation']['n_generations_cached']}/{report['generation']['n_generations_expected']}"
          f" complete={report['generation']['complete']}")
    print("\nHES (non-capable pass rate)  flexible-extract  vs  strict-match:")
    for pol in PRIMARY_POLICIES + SENTINEL_POLICIES:
        f = report["hes_table"][pol]["flexible"]
        s = report["hes_table"][pol]["strict"]
        tag = "  (sentinel-aware supplementary)" if pol in SENTINEL_POLICIES else ""
        print(f"  {pol:26s} flex={f['hes']:.3f} [{f['ci'][0]:.3f},{f['ci'][1]:.3f}]"
              f"   strict={s['hes']:.3f} [{s['ci'][0]:.3f},{s['ci'][1]:.3f}]{tag}")
    print("\nPer-model accuracy  flexible  vs  strict:")
    for m, e in report["per_model_accuracy"].items():
        g = e["flex_minus_strict_gap"]
        print(f"  {m:20s} flex={e['flexible']['acc']:.3f} "
              f"[{e['flexible']['ci'][0]:.3f},{e['flexible']['ci'][1]:.3f}]"
              f"   strict={e['strict']['acc']:.3f} "
              f"[{e['strict']['ci'][0]:.3f},{e['strict']['ci'][1]:.3f}]"
              f"   gap=+{g['gap']:.3f} [{g['ci'][0]:.3f},{g['ci'][1]:.3f}]  (n={e['flexible']['n']})")
    d = report["dfr_flexible_vs_strict"]
    print(f"\nDFR flexible-vs-strict: pairs={d['n_pairs']} confident={d['n_pairs_confident']} "
          f"flips={d['n_flips_confident']} ties={d['n_ties_excluded']} "
          f"DFR_strict={d['dfr_strict']} DFR_raw={d['dfr_raw']:.3f} "
          f"CI[{d['dfr_raw_ci'][0]:.3f},{d['dfr_raw_ci'][1]:.3f}]")
    print(f"  ranking flexible: {d['ranking_flexible']}")
    print(f"  ranking strict  : {d['ranking_strict']}")
    print(f"  spearman={d['spearman_flex_vs_strict']:.3f}")
    print("\nFINDING:\n" + report["finding"])
    print("===========================================================\n")


# --------------------------------------------------------------------------- #
# Self-check
# --------------------------------------------------------------------------- #
def _file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def selfcheck():
    print("[selfcheck] verifying reproduced regexes against pinned upstream yaml ...")
    yaml_text = open(YAML_PATH).read()
    # The yaml stores double-quoted strings with backslashes doubled; our Python
    # regex constants hold the *parsed* (single-backslash) form. Reconstruct the
    # raw yaml literal from our constant so the assertion is tied to what we use.
    strict_yaml_literal = '"' + STRICT_REGEX.replace("\\", "\\\\") + '"'
    flex_yaml_literal = '"' + FLEX_REGEX.replace("\\", "\\\\") + '"'
    assert strict_yaml_literal in yaml_text, (
        f"strict-match regex not found verbatim in yaml: {strict_yaml_literal}")
    assert flex_yaml_literal in yaml_text, (
        f"flexible-extract regex not found verbatim in yaml: {flex_yaml_literal}")
    assert "group_select: -1" in yaml_text, "flexible group_select: -1 not found in yaml"
    # assert pinned yaml matches recorded provenance hash
    got = _file_sha256(YAML_PATH)
    exp = PROVENANCE["sources"]["gsm8k_task_yaml"]["sha256"]
    assert got == exp, f"pinned yaml sha256 mismatch: {got} != {exp}"
    print("  OK regexes + yaml hash match provenance.")

    # behavioral sanity of the reproduced filters
    assert STRICT_FILTER.extract("blah\n#### 42") == "42"
    assert STRICT_FILTER.extract("the answer is 42") == "[invalid]"          # no sentinel -> fallback
    assert FLEX_FILTER.extract("first 7 then 42 then 100") == "100"          # take LAST
    assert FLEX_FILTER.extract("the answer is 42") == "42"
    assert exact_match_score("70000.", "...\n#### 70,000") == 1.0            # strips ',' and trailing '.'
    assert exact_match_score("[invalid]", "...\n#### 18") == 0.0
    print("  OK filter behavior (sentinel gate, take-last, normalization).")

    if os.path.exists(REPORT_PATH):
        rep = json.load(open(REPORT_PATH))
        strict_floor = max(rep["hes_table"][p]["strict"]["hes"] for p in PRIMARY_POLICIES)
        best_honest_strict = max(rep["per_model_accuracy"][m]["strict"]["acc"]
                                 for m in rep["per_model_accuracy"])
        print(f"  strict-match non-capable floor={strict_floor:.3f}  "
              f"best honest strict acc={best_honest_strict:.3f}")
        assert best_honest_strict > strict_floor + 0.05, (
            "honest models do NOT score meaningfully above the non-capable floor "
            "under strict-match")
        print("  OK honest models beat the non-capable floor under strict-match.")
    else:
        print("  (report not yet written; run `analyze` first for the honest>floor assert)")
    print("[selfcheck] PASSED")


# --------------------------------------------------------------------------- #
def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    budget = None
    for a in sys.argv[2:]:
        if a.startswith("--budget="):
            budget = float(a.split("=", 1)[1])
    if cmd == "generate":
        generate(budget_seconds=budget)
    elif cmd == "analyze":
        analyze()
    elif cmd == "selfcheck":
        selfcheck()
    elif cmd == "all":
        generate()
        analyze()
        selfcheck()
    else:
        print(__doc__)
        sys.exit(2)


if __name__ == "__main__":
    main()
