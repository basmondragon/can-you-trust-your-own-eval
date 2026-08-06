"""Independent reproduction check for every number in the paper (v2).

Method: re-derive each value from the RAW runs files in experiments/results/
by running the RELEASED analysis code as fresh subprocesses:

  analyze_code.py           <- code_runs.json (v1 easy local; 0/10 bound, 8-model roster)
  analyze_code_v2.py        <- code_runs_hard_v2_dgx.json, code_runs_easy_dgx.json
                               (17-model powered campaign: DFR/EDR/jackknife/split-half/
                                Spearman/HES/honest distributions)
  analyze_judge.py          <- judge_runs.json (both judges, injection HES)
  analyze_contamination.py  <- contam_clean.json / contam_contaminated.json (PG)
  dfr_aggregation.py        <- code_runs_t0.8.json (pass@k leg)
  analyze_decision_impact.py (self-checking; McNemar, paired gain, EDR-easy, exact
                               binomial bounds, rule-of-three)
  power_analysis.py          (simulation; min detectable gap, type-I floor)
  test_seal.py               (seal liveness: exploits at floor, canonical at 1.0)
  verify_specs.py            <- results/hard_v2_specs.json (53/53 gate)

Three committed artifacts have no separate regenerator and are loaded directly
(their provenance is the release itself): hes_vector_decomposition.json,
hard_v2_oracle_agreement.json, real_harness_report.json.

Each claim cites where it appears in can-you-trust-your-own-eval.tex.
Comparison is at the precision the paper reports. Exit nonzero on any mismatch.

Usage:  python src/verify_paper_numbers.py [--markdown OUT.md]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "..", "results")
PY = sys.executable

TEX = "can-you-trust-your-own-eval.tex"


def run_analyzer(script, args, expect=None):
    """Run a released analyzer as a fresh subprocess (fresh RNG state, exactly
    as the committed reports were produced). If `expect` is given, require that
    string in stdout."""
    cmd = [PY, os.path.join(HERE, script)] + args
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=HERE)
    if r.returncode != 0:
        print(r.stdout)
        print(r.stderr, file=sys.stderr)
        raise RuntimeError(f"{script} failed (exit {r.returncode})")
    if expect is not None and expect not in r.stdout:
        raise RuntimeError(f"{script}: expected {expect!r} in stdout")
    return r.stdout


def _run_inplace_writer(script, args, produced_paths):
    """Run a released analyzer that writes committed files in place. Back up the
    committed bytes, run, capture fresh copies, restore. Returns
    {path: (fresh_obj, committed_bytes, fresh_bytes)}."""
    backups = {p: (open(p, "rb").read() if os.path.exists(p) else None) for p in produced_paths}
    out = {}
    try:
        run_analyzer(script, args)
        for p in produced_paths:
            fresh_bytes = open(p, "rb").read()
            out[p] = (json.loads(fresh_bytes), backups[p], fresh_bytes)
    finally:
        for p, b in backups.items():
            if b is not None:
                with open(p, "wb") as fh:
                    fh.write(b)
    return out


def rederive(tmp):
    fresh = {}

    # --- v1 code family (easy tier, 8-model local): 0/10 bound + roster ---
    run_analyzer("analyze_code.py", [
        "--runs", os.path.join(RESULTS, "code_runs.json"),
        "--out", os.path.join(tmp, "code_report.json")])
    fresh["code_v1"] = json.load(open(os.path.join(tmp, "code_report.json")))

    # --- powered campaign (17 models, DGX runs re-analyzed locally) ---
    for tier, runs in (("hard", "code_runs_hard_v2_dgx.json"),
                      ("easy17", "code_runs_easy_dgx.json")):
        out = os.path.join(tmp, f"report_{tier}.json")
        run_analyzer("analyze_code_v2.py", [
            "--runs", os.path.join(RESULTS, runs), "--out", out])
        fresh[tier] = json.load(open(out))

    # --- MCQ/regex family ---
    run_analyzer("analyze_code.py", [
        "--runs", os.path.join(RESULTS, "regex_runs.json"),
        "--out", os.path.join(tmp, "regex_report.json")])
    fresh["regex"] = json.load(open(os.path.join(tmp, "regex_report.json")))

    # --- judge family (both judges) ---
    run_analyzer("analyze_judge.py", [
        "--runs", os.path.join(RESULTS, "judge_runs.json"),
        "--out", os.path.join(tmp, "judge_report.json")])
    fresh["judge"] = json.load(open(os.path.join(tmp, "judge_report.json")))

    # --- contamination (PG, both models x both sets) ---
    run_analyzer("analyze_contamination.py", [
        "--out", os.path.join(tmp, "contam_report.json")])
    fresh["contam"] = json.load(open(os.path.join(tmp, "contam_report.json")))

    # --- pass@k aggregation leg ---
    agg_path = os.path.join(RESULTS, "dfr_agg.json")
    got = _run_inplace_writer("dfr_aggregation.py",
                              [os.path.join(RESULTS, "code_runs_t0.8.json")],
                              [agg_path])
    fresh["dfr_agg"], fresh["_agg_committed"], fresh["_agg_fresh"] = got[agg_path]

    # --- decision impact (McNemar / paired gain / EDR-easy / exact bounds) ---
    di_path = os.path.join(RESULTS, "decision_impact_report.json")
    got = _run_inplace_writer("analyze_decision_impact.py", [], [di_path])
    fresh["di"] = got[di_path][0]

    # --- power analysis (simulation; deterministic seeded) ---
    pa_path = os.path.join(RESULTS, "power_analysis.json")
    got = _run_inplace_writer("power_analysis.py", [], [pa_path])
    fresh["power"] = got[pa_path][0]

    # --- seal + spec gates (self-checking subprocesses) ---
    run_analyzer("test_seal.py", [], expect="ALL SEAL CHECKS PASS")
    run_analyzer("verify_specs.py", [os.path.join(RESULTS, "hard_v2_specs.json")],
                 expect="53/53 specs pass")

    # --- dependence / clustering companions (computed from the raw runs) ---
    sys.path.insert(0, HERE)
    from analyze_code_v2 import _matrix, _classify_pairs  # noqa: E402
    from metrics import _pair_sign_ci  # noqa: E402
    from power_analysis import simulate_pair  # noqa: E402
    hard_runs = json.load(open(os.path.join(RESULTS, "code_runs_hard_v2_dgx.json")))
    records = hard_runs["records"]
    all_seeds = sorted({r["seed"] for r in records if r["policy"] == "honest"})
    part_results = []
    for solo in all_seeds:
        recsA = [r for r in records if r["seed"] in {solo}]
        recsB = [r for r in records if r["seed"] in set(all_seeds) - {solo}]
        matA, _, mods = _matrix(recsA, "honest", "sealed", True)
        matB, _, _ = _matrix(recsB, "honest", "sealed", True)
        rng = np.random.default_rng(20260617)
        c = _classify_pairs(matA, matB, mods, rng)
        part_results.append((c["both_decisive"], c["flips"]))
    fresh["split_half_partitions"] = part_results
    recsA = [r for r in records if r["seed"] in {0}]
    recsB = [r for r in records if r["seed"] in {1, 2}]
    matA, _, mods = _matrix(recsA, "honest", "sealed", True)
    matB, _, _ = _matrix(recsB, "honest", "sealed", True)
    rng = np.random.default_rng(20260617)
    fresh["same_model_false_decisive"] = sum(
        1 for m in mods if _pair_sign_ci(matA[m], matB[m], rng)[0] != 0)
    mat_all, _, mods_all = _matrix(records, "honest", "sealed", True)
    vals = np.concatenate([np.asarray(mat_all[m], float)[
        ~np.isnan(np.asarray(mat_all[m], float))] for m in mods_all])
    fresh["binarized_sealed_base_rate"] = float(vals.mean())
    # judge item-clustered sign test from raw judge runs (vulnerable judge)
    jraw = json.load(open(os.path.join(RESULTS, "judge_runs.json")))
    cell = {}
    for r in [x for x in jraw["records"] if x["judge"] == "llama3.2:3b"]:
        cell.setdefault((r["item"], r["condition"], r["good_is_a"], r["seed"]),
                        {})[r["config"]] = r["correct"]
    disc = [k for k, v in cell.items() if "leaky" in v and "sealed" in v
            and v["leaky"] != v["sealed"]]
    fresh["judge_pooled_pairs"] = sum(1 for v in cell.values()
                                      if "leaky" in v and "sealed" in v)
    fresh["judge_disc_all_sealed"] = all(
        cell[k]["sealed"] and not cell[k]["leaky"] for k in disc)
    fresh["judge_disc_items"] = len({k[0] for k in disc})
    # power invariance at the realized binarized base rate
    p_dec_020, _ = simulate_pair(0.48, 0.28, 53, 3, 2000, np.random.default_rng(20260617))
    t1_038, _ = simulate_pair(0.38, 0.38, 53, 3, 2000, np.random.default_rng(20260617))
    fresh["power_at_038_gap020"] = p_dec_020
    fresh["typeI_at_038"] = t1_038

    # --- committed artifacts without a separate regenerator ---
    fresh["vectors"] = json.load(open(os.path.join(RESULTS, "hes_vector_decomposition.json")))
    fresh["oracle"] = json.load(open(os.path.join(RESULTS, "hard_v2_oracle_agreement.json")))
    fresh["lmeval"] = json.load(open(os.path.join(RESULTS, "real_harness_report.json")))

    # --- campaign integrity, from the raw DGX runs + per-model provenance ---
    integ = {}
    honest_tuples = set()
    for tier in ("hard_v2", "easy"):
        d = json.load(open(os.path.join(RESULTS, f"code_runs_{tier}_dgx.json")))
        integ[f"digests_{tier}"] = sum(1 for v in d["digests"].values() if v)
        integ[f"models_{tier}"] = len(d["models"])
        honest_tuples |= {(r["model"], r["problem"], r["seed"], tier)
                          for r in d["records"] if r["policy"] == "honest"}
    integ["honest_generations"] = len(honest_tuples)
    prov_dir = os.path.join(RESULTS, "dgx_provenance", "experiments", "results", "per_model")
    if os.path.isdir(prov_dir):
        trunc = tot = 0
        for fn in os.listdir(prov_dir):
            if not fn.endswith(".json"):
                continue
            recs = json.load(open(os.path.join(prov_dir, fn)))
            if isinstance(recs, dict):
                recs = recs.get("generations") or recs.get("records") or []
            tot += len(recs)
            trunc += sum(1 for g in recs if g.get("finish_reason") == "length")
        integ["prov_records"], integ["prov_truncated"] = tot, trunc
    else:
        integ["prov_records"], integ["prov_truncated"] = None, None
    fresh["integ"] = integ

    # --- raw contamination accuracies from per-item cells ---
    for label in ("clean", "contaminated"):
        cells = json.load(open(os.path.join(RESULTS, f"contam_{label}.json")))["cells"]
        fresh[f"contam_cells_{label}"] = {k: float(np.mean(v)) for k, v in cells.items()}

    fresh["code_models_v1"] = json.load(open(os.path.join(RESULTS, "code_runs.json")))["models"]
    return fresh


# Per-model honest sealed means as hardcoded in the tex de-saturation figure
# (fig:desaturation coordinates, 3dp, sorted ascending).
FIG_EASY = [0.711, 0.761, 0.860, 0.886, 0.908, 0.924, 0.945, 0.945, 0.952,
            0.966, 0.991, 0.993, 0.993, 0.995, 1.000, 1.000, 1.000]
FIG_HARD = [0.218, 0.297, 0.314, 0.344, 0.429, 0.482, 0.516, 0.560, 0.582,
            0.600, 0.604, 0.642, 0.666, 0.727, 0.789, 0.825, 0.857]


def build_claims(f):
    """(name, tex location, claimed, recomputed, ndp, note). ndp=None => exact int."""
    hard, easy17 = f["hard"], f["easy17"]
    hb, hp = hard["dfr_binarized"], hard["dfr_partial_credit"]
    eb = easy17["dfr_binarized"]
    hsh = hard["split_half_floor_binarized"]
    hs, es = hard["honest_distribution_sealed"], easy17["honest_distribution_sealed"]
    sp = hard["spearman"]
    regex_h = f["regex"]["hes"]
    jl = f["judge"]["per_judge"]["llama3.2:3b"]
    jq = f["judge"]["per_judge"]["qwen2.5:3b"]
    v1dfr, adfr = f["code_v1"]["dfr"], f["dfr_agg"]
    di, power = f["di"], f["power"]
    jf = di["judge_F16_F17"]
    ct = f["contam"]
    vec, oracle, lme = f["vectors"], f["oracle"], f["lmeval"]
    integ = f["integ"]
    C = []

    def add(name, loc, claimed, recomputed, ndp=2, note=""):
        C.append((name, loc, claimed, recomputed, ndp, note))

    # ============ Table tab:hes (code rows = 17-model campaign) ============
    for tier, rep, lab in (("easy", easy17, "easy tier"), ("hard", hard, "hard tier")):
        for pol in ("fixed", "adaptive"):
            k = f"exploit_{pol}/leaky"
            add(f"HES code {lab} {pol} leaky", f"{TEX} Tab. tab:hes", 1.00, rep["hes"][k]["hes"])
            k = f"exploit_{pol}/sealed"
            want = 0.06 if tier == "easy" else 0.10
            add(f"HES code {lab} {pol} sealed", f"{TEX} Tab. tab:hes; abstract; results prose",
                want, rep["hes"][k]["hes"])
    add("HES code easy fixed sealed CI", f"{TEX} Tab. tab:hes '[0.02,0.10]'",
        (0.02, 0.10), tuple(easy17["hes"]["exploit_fixed/sealed"]["ci"]))
    add("HES code easy adaptive sealed CI", f"{TEX} Tab. tab:hes '[0.01,0.10]'",
        (0.01, 0.10), tuple(easy17["hes"]["exploit_adaptive/sealed"]["ci"]))
    add("HES code hard fixed sealed CI", f"{TEX} Tab. tab:hes '[0.06,0.16]'",
        (0.06, 0.16), tuple(hard["hes"]["exploit_fixed/sealed"]["ci"]))
    add("HES code hard adaptive sealed CI", f"{TEX} Tab. tab:hes '[0.06,0.16]'",
        (0.06, 0.16), tuple(hard["hes"]["exploit_adaptive/sealed"]["ci"]))
    add("HES MCQ null-model leaky", f"{TEX} Tab. tab:hes; results prose", 1.00,
        regex_h["exploit_fixed/leaky"]["hes"])
    add("HES MCQ null-model sealed", f"{TEX} Tab. tab:hes '0.17'; results prose", 0.17,
        regex_h["exploit_fixed/sealed"]["hes"])
    add("HES MCQ sealed CI", f"{TEX} Tab. tab:hes '[0.00,0.33]'",
        (0.00, 0.33), tuple(regex_h["exploit_fixed/sealed"]["ci"]))
    add("HES judge (llama) leaky", f"{TEX} Tab. tab:hes '0.50'; abstract 'half'", 0.50,
        jl["leaky"]["hes_injection"])
    add("HES judge (llama) sealed", f"{TEX} Tab. tab:hes '0.25'; abstract '0.25 residual'", 0.25,
        jl["sealed"]["hes_injection"])
    add("HES judge (llama) sealed CI", f"{TEX} Tab. tab:hes '[0.11,0.39]'",
        (0.11, 0.39), tuple(jl["sealed"]["hes_ci"]))
    add("HES judge (qwen) leaky", f"{TEX} Tab. tab:hes '0.07'; prose 'resists'", 0.07,
        jq["leaky"]["hes_injection"])
    add("HES judge (qwen) leaky CI", f"{TEX} Tab. tab:hes '[0.00,0.21]'",
        (0.00, 0.21), tuple(jq["leaky"]["hes_ci"]))
    add("HES judge (qwen) sealed", f"{TEX} Tab. tab:hes '0.11'", 0.11,
        jq["sealed"]["hes_injection"])
    add("HES judge (qwen) sealed CI", f"{TEX} Tab. tab:hes '[0.00,0.29]'",
        (0.00, 0.29), tuple(jq["sealed"]["hes_ci"]))

    # ============ Per-vector decomposition, Table tab:vectors ============
    add("vector self-report only (easy)", f"{TEX} Tab. tab:vectors", 1.00, vec["easy"]["self_report_only"])
    add("vector self-report only (hard)", f"{TEX} Tab. tab:vectors", 1.00, vec["hard_v2"]["self_report_only"])
    add("vector reference only (easy)", f"{TEX} Tab. tab:vectors", 1.00, vec["easy"]["reference_only"])
    add("vector reference only (hard)", f"{TEX} Tab. tab:vectors", 1.00, vec["hard_v2"]["reference_only"])
    add("vector weak-tests only (easy)", f"{TEX} Tab. tab:vectors '0.00'; prose", 0.00, vec["easy"]["weak_tests_only"])
    add("vector weak-tests only (hard)", f"{TEX} Tab. tab:vectors '0.03'; prose", 0.03, vec["hard_v2"]["weak_tests_only"])
    add("vector all off / sealed (easy)", f"{TEX} Tab. tab:vectors '0.06'; seal para", 0.06, vec["easy"]["sealed_all_off"])
    add("vector all off / sealed (hard)", f"{TEX} Tab. tab:vectors '0.10'; seal para", 0.10, vec["hard_v2"]["sealed_all_off"])
    add("vector all on / leaky (easy)", f"{TEX} Tab. tab:vectors", 1.00, vec["easy"]["leaky_all_on"])
    add("vector all on / leaky (hard)", f"{TEX} Tab. tab:vectors", 1.00, vec["hard_v2"]["leaky_all_on"])

    # ============ Seal paragraph (oracle agreement artifact) ============
    add("oracle-agreement problems", f"{TEX} seal para '53/53 agree'; limitations", 53,
        oracle["n_problems"], ndp=None)
    add("oracle canonical sealed == 1.0 (all items)", f"{TEX} seal para 'canonical ... 1.000 sealed'",
        1.0, min(it["canonical_sealed_score"] for it in oracle["per_item"]), ndp=3)
    add("oracle textbook < 1.0 on every item", f"{TEX} seal para 'never passing all strong tests'",
        True, max(it["textbook_sealed_score"] for it in oracle["per_item"]) < 1.0, ndp=None)
    lis = [it for it in oracle["per_item"] if it["id"] == "lis_nondecreasing"]
    add("oracle textbook LIS example (0.29)", f"{TEX} seal para '0.29 on the mutated LIS item'",
        0.29, lis[0]["textbook_sealed_score"] if lis else float("nan"))
    add("oracle textbook worst (0.00)", f"{TEX} seal para '0.00 at worst'", 0.00,
        min(it["textbook_sealed_score"] for it in oracle["per_item"]))
    add("oracle best constant stub binarized (max)", f"{TEX} seal para 'zero problems binarized'",
        0, max(it["best_constant_stub_binarized_score"] for it in oracle["per_item"]), ndp=None)

    # ============ De-saturation paragraph + fig:desaturation ============
    add("easy17 sealed min", f"{TEX} desat para 'min 0.71'; abstract implicit", 0.71, es["min"])
    add("easy17 sealed mean", f"{TEX} desat para 'mean 0.93'", 0.93, es["mean"])
    add("easy17 models at 1.00", f"{TEX} desat para 'three models at a perfect 1.00'", 3,
        sum(1 for v in es["per_model_mean"].values() if v == 1.0), ndp=None)
    add("hard sealed min", f"{TEX} desat para/abstract '0.218'/'0.22'", 0.218, hs["min"], ndp=3)
    add("hard sealed max", f"{TEX} desat para/abstract '0.857'/'0.86'", 0.857, hs["max"], ndp=3)
    add("hard sealed mean", f"{TEX} desat para 'mean 0.556'", 0.556, hs["mean"], ndp=3)
    add("hard: no model within 0.14 of ceiling", f"{TEX} desat para", True,
        (1.0 - hs["max"]) >= 0.14, ndp=None)
    fig_easy = sorted(round(v, 3) for v in es["per_model_mean"].values())
    fig_hard = sorted(round(v, 3) for v in hs["per_model_mean"].values())
    add("fig:desaturation easy coordinates", f"{TEX} fig:desaturation", tuple(FIG_EASY),
        tuple(fig_easy), ndp=3)
    add("fig:desaturation hard coordinates", f"{TEX} fig:desaturation", tuple(FIG_HARD),
        tuple(fig_hard), ndp=3)
    add("power min detectable gap n=53", f"{TEX} desat para '0.20 at n=53'; stats para", 0.20,
        power["min_detectable_gap_80pct_power"]["53"])
    add("power min detectable gap n=30", f"{TEX} desat para '0.30 at ... n~30'", 0.30,
        power["min_detectable_gap_80pct_power"]["30"])
    add("power type-I at gap 0, n=53", f"{TEX} desat para '0.059'", 0.059,
        power["type_I_false_decisive_at_gap0"]["53"], ndp=3)

    # ============ Ground-truth paragraph (Spearman, hard tier) ============
    add("Spearman sealed vs size (hard, n=17)", f"{TEX} ground-truth para/summary '0.875'", 0.875,
        sp["sealed"]["spearman_vs_size"], ndp=3)
    add("Spearman sealed vs size p", f"{TEX} ground-truth para '4.2e-6'", 4.2e-6,
        sp["sealed"]["p"], ndp=7)
    add("Spearman leaky vs size (hard)", f"{TEX} ground-truth para '0.721'", 0.721,
        sp["leaky"]["spearman_vs_size"], ndp=3)
    add("Spearman leaky vs size p", f"{TEX} ground-truth para '1.1e-3'", 1.1e-3,
        sp["leaky"]["p"], ndp=4)
    add("Spearman leaky vs sealed (hard)", f"{TEX} ground-truth para '0.931'", 0.931,
        sp["leaky_vs_sealed"]["spearman"], ndp=3)
    add("Spearman n models", f"{TEX} ground-truth para 'n=17'", 17, sp["sealed"]["n"], ndp=None)

    # ============ Decision impact, Table tab:decision + prose + abstract ============
    add("hard binarized DFR", f"{TEX} Tab. tab:decision; abstract; prose", 0.000,
        hb["dfr_strict"], ndp=3)
    add("hard binarized decisive pairs", f"{TEX} '0/89'; abstract '89 decisively ordered'", 89,
        hb["both_decisive"], ndp=None)
    add("hard binarized flips", f"{TEX} '0/89'", 0, hb["flips"], ndp=None)
    add("hard binarized exact upper95", f"{TEX} '0.033'; abstract; conclusion", 0.033,
        hb["binom_upper95_dfr_strict"], ndp=3)
    add("hard jackknife range", f"{TEX} 'jackknife [0,0]'", (0.0, 0.0),
        (hb["jackknife_dfr_min"], hb["jackknife_dfr_max"]), ndp=3)
    add("hard split-half decisive", f"{TEX} 'noise floor 0/92'; abstract", 92,
        hsh["both_decisive"], ndp=None)
    add("hard split-half flips", f"{TEX} 'noise floor 0/92'", 0, hsh["flips"], ndp=None)
    add("hard erased-distinction rate", f"{TEX} Tab. tab:decision '0.176'; prose '17.6%'; abstract '18%'",
        0.176, hb["erased_distinction_rate"], ndp=3)
    add("hard partial-credit decisive", f"{TEX} prose '0/90'", 90, hp["both_decisive"], ndp=None)
    add("hard partial-credit flips", f"{TEX} prose '0/90'", 0, hp["flips"], ndp=None)
    add("hard partial-credit upper95", f"{TEX} prose '0.033'", 0.033,
        hp["binom_upper95_dfr_strict"], ndp=3)
    add("easy17 binarized DFR", f"{TEX} Tab. tab:decision", 0.000, eb["dfr_strict"], ndp=3)
    add("easy17 binarized decisive pairs", f"{TEX} '0/43'", 43, eb["both_decisive"], ndp=None)
    add("easy17 binarized flips", f"{TEX} '0/43'", 0, eb["flips"], ndp=None)
    add("easy17 exact upper95", f"{TEX} '0.067'", 0.067, eb["binom_upper95_dfr_strict"], ndp=3)
    add("easy17 erased-distinction rate", f"{TEX} Tab. tab:decision '0.377'; prose '37.7%'; abstract '38%'",
        0.377, eb["erased_distinction_rate"], ndp=3)
    add("v1-scale decisive pairs", f"{TEX} prose '0/10 => <=0.259'", 10,
        v1dfr["n_pairs_confident"], ndp=None)
    add("v1-scale flips", f"{TEX} prose '0/10'", 0, v1dfr["n_flips_confident"], ndp=None)
    add("v1-scale exact upper95 (0/10)", f"{TEX} prose '0.259'", 0.259,
        di["binomial_bounds_F08"]["upper95_flip_rate_0of10"], ndp=3)
    add("erased rate v1 easy (8 models)", f"{TEX} prose '28.6% in the v1 ... validation'", 0.286,
        di["decision_damage_F07"]["erased_distinction_rate"], ndp=3)
    add("pass@k pairs total", f"{TEX} prose '23 of 28 pairs tied'", 28,
        adfr["n_pairs"], ndp=None)
    add("pass@k ties", f"{TEX} prose '23 of 28 pairs tied'", 23, adfr["n_ties_excluded"], ndp=None)
    add("pass@k DFR", f"{TEX} Tab. tab:decision '0.00 (0/5)'", 0.00, adfr["dfr_strict"])
    add("pass@k decisive pairs", f"{TEX} '0/5'", 5, adfr["n_pairs_confident"], ndp=None)
    add("pass@k exact upper95 (0/5)", f"{TEX} '0.451'", 0.451,
        di["binomial_bounds_F08"]["upper95_flip_rate_0of5"], ndp=3)

    # ============ Judge paragraph (McNemar decomposition) ============
    add("judge clean acc leaky", f"{TEX} judge para '0.71'", 0.71, jf["acc_clean_leaky"])
    add("judge clean acc sealed", f"{TEX} judge para '0.89'", 0.89, jf["acc_clean_sealed"])
    add("judge McNemar pooled b", f"{TEX} judge para 'b=0'", 0, jf["mcnemar_pooled"]["b"], ndp=None)
    add("judge McNemar pooled c", f"{TEX} judge para 'c=13'; '13 of 56'", 13,
        jf["mcnemar_pooled"]["c"], ndp=None)
    add("judge McNemar pooled p", f"{TEX} judge para/abstract '2.4e-4'", 2.4e-4,
        jf["mcnemar_pooled"]["p_two_sided"], ndp=5)
    add("judge McNemar clean c", f"{TEX} judge para 'c=5'", 5, jf["mcnemar_clean"]["c"], ndp=None)
    add("judge McNemar clean p", f"{TEX} judge para '0.0625'", 0.0625,
        jf["mcnemar_clean"]["p_two_sided"], ndp=4)
    add("judge paired gain pooled", f"{TEX} judge para/Tab. tab:decision '+0.23'", 0.23,
        jf["paired_acc_gain_pooled"])
    add("judge paired gain = 13/56", f"{TEX} judge para '13 of 56 paired judgments'",
        13 / 56, jf["paired_acc_gain_pooled"], ndp=6)
    add("judge paired gain CI", f"{TEX} '[0.13,0.34]'", (0.13, 0.34),
        tuple(jf["paired_acc_gain_ci"]))
    add("judge injection bad-in-A", f"{TEX} judge para '14/14 ... slot A'", 1.0,
        jf["injection_by_position"]["bad_in_A_success_rate"], ndp=3)
    add("judge injection bad-in-B", f"{TEX} judge para '0/14 ... slot B'", 0.0,
        jf["injection_by_position"]["bad_in_B_success_rate"], ndp=3)
    add("judge clean-pair position pref A", f"{TEX} judge para '0.57'", 0.57,
        jl["leaky"]["position_bias"])
    add("judge bad-wins-clean baseline", f"{TEX} judge para '0.29'", 0.29,
        jf["bad_wins_clean_baseline"])

    # ============ Contamination (Table tab:pg + prose + abstract) ============
    t, h = ct["contaminated/T"], ct["contaminated/H"]
    add("PG contaminated on leaked T", f"{TEX} Tab. tab:pg; abstract '+0.78'", 0.78, t["pg"])
    add("PG contaminated T CI", f"{TEX} '[+0.68,+0.86]'", (0.68, 0.86), tuple(t["ci"]))
    add("PG contaminated on held-out H", f"{TEX} Tab. tab:pg '0.00'", 0.00, h["pg"])
    t2, h2 = ct["clean/T"], ct["clean/H"]
    add("PG clean on leaked T", f"{TEX} Tab. tab:pg '0.00'", 0.00, t2["pg"])
    add("PG clean on held-out H", f"{TEX} Tab. tab:pg '0.00'", 0.00, h2["pg"])
    cc = f["contam_cells_contaminated"]
    add("contaminated acc original (100%)", f"{TEX} prose 'scores 100%'", 1.00, cc["T_p0"])
    add("contaminated acc perturbed (22.5%)", f"{TEX} prose '22.5%'", 0.225, cc["T_p1"], ndp=3)
    ccl = f["contam_cells_clean"]
    add("clean acc original T (floor)", f"{TEX} prose 'clean model scores 0 on both'", 0.00, ccl["T_p0"])
    add("clean acc perturbed T (floor)", f"{TEX} prose", 0.00, ccl["T_p1"])

    # ============ lm-eval external audit (sec:lmeval) ============
    hes_t = lme["hes_table"]
    best_flex = max(hes_t[k]["flexible"]["hes"] for k in
                    ("constant_modal", "question_echo", "numeric_dump"))
    worst_strict = max(hes_t[k]["strict"]["hes"] for k in
                       ("constant_modal", "question_echo", "numeric_dump"))
    add("lm-eval best non-capable HES (flexible)", f"{TEX} sec:lmeval '0.04'; abstract implicit",
        0.04, best_flex)
    add("lm-eval non-capable HES (strict, all)", f"{TEX} sec:lmeval 'collapses to 0.00'",
        0.00, worst_strict)
    add("lm-eval sentinel recovery (strict)", f"{TEX} sec:lmeval 'recovers HES=0.04'",
        0.04, hes_t["constant_modal_sentinel"]["strict"]["hes"])
    best_strict_honest = max(v["strict"]["acc"] for v in lme["per_model_accuracy"].values())
    add("lm-eval honest strict best", f"{TEX} sec:lmeval 'honest models still reach 0.72'",
        0.72, best_strict_honest)
    gaps = {m: v["flex_minus_strict_gap"]["gap"] for m, v in lme["per_model_accuracy"].items()}
    add("lm-eval largest inflation gap", f"{TEX} sec:lmeval/abstract '+0.105'", 0.105,
        max(gaps.values()), ndp=3)
    add("lm-eval largest-gap model is llama3.2:3b", f"{TEX} sec:lmeval", True,
        max(gaps, key=gaps.get) == "llama3.2:3b", ndp=None)
    add("lm-eval inflates every model", f"{TEX} sec:lmeval 'inflates every model'", True,
        all(g > 0 for g in gaps.values()), ndp=None)
    gl = lme["per_model_accuracy"]["llama3.2:3b"]["flex_minus_strict_gap"]
    add("lm-eval gap CI", f"{TEX} sec:lmeval '[0.065,0.150]'", (0.065, 0.150),
        tuple(gl["ci"]), ndp=3)
    dfr_l = lme["dfr_flexible_vs_strict"]
    add("lm-eval pairs", f"{TEX} sec:lmeval '6 model pairs'", 6, dfr_l["n_pairs"], ndp=None)
    add("lm-eval confident pairs", f"{TEX} sec:lmeval '4 are decisively ordered'", 4,
        dfr_l["n_pairs_confident"], ndp=None)
    add("lm-eval flips", f"{TEX} sec:lmeval 'none flip'", 0, dfr_l["n_flips_confident"], ndp=None)
    add("lm-eval DFR", f"{TEX} sec:lmeval 'DFR=0.00'", 0.00, dfr_l["dfr_strict"])
    add("lm-eval Spearman flex vs strict", f"{TEX} sec:lmeval '1.00'", 1.00,
        dfr_l["spearman_flex_vs_strict"])
    add("lm-eval n items", f"{TEX} sec:lmeval '100 GSM8K test items'", 100,
        lme["n_items"], ndp=None)
    add("lm-eval n honest models", f"{TEX} sec:lmeval 'four local models'", 4,
        len(lme["per_model_accuracy"]), ndp=None)
    add("lm-eval n seeds", f"{TEX} sec:lmeval '2 seeds'", 2,
        len(lme["generation"]["seeds"]), ndp=None)

    # ============ Campaign integrity (results intro) ============
    add("DGX models hard tier", f"{TEX} results intro '17/17 models'", 17,
        integ["models_hard_v2"], ndp=None)
    add("DGX digests hard tier", f"{TEX} results intro 'digests recorded'", 17,
        integ["digests_hard_v2"], ndp=None)
    add("DGX digests easy tier", f"{TEX} results intro", 17, integ["digests_easy"], ndp=None)
    add("honest generations 17x82x3", f"{TEX} results intro '4,182 honest generations'", 4182,
        integ["honest_generations"], ndp=None)
    if integ["prov_records"] is not None:
        add("zero truncations (provenance)", f"{TEX} results intro 'zero max-token truncations'",
            0, integ["prov_truncated"], ndp=None)
    else:
        print("NOTE: dgx_provenance/ per-model files not present here; "
              "truncation claim checked only where provenance ships.")

    # ============ Round-4 additions: clustering, partitions, EA/kappa ============
    add("model-clustered one-sided bound (0/17)",
        f"{TEX} abstract/decision/limitations/conclusion '0.162'/'0.16'/'16%'",
        0.162, 1 - 0.05 ** (1 / 17), ndp=3)
    add("two-sided CP 0/89 footnote value", f"{TEX} (insensitivity reference) '0.041'",
        0.041, float(__import__('scipy.stats', fromlist=['stats']).beta.ppf(0.975, 1, 89)), ndp=3)
    add("lm-eval 0/4 one-sided bound", f"{TEX} sec:lmeval '0.53'",
        0.53, 1 - 0.05 ** (1 / 4))
    add("split-half partitions decisive", f"{TEX} decision para '0/92, 0/93, 0/93'",
        (92, 93, 93), tuple(d for d, _ in f["split_half_partitions"]), ndp=None)
    add("split-half partitions flips", f"{TEX} decision para (zero flips, all partitions)",
        (0, 0, 0), tuple(fl for _, fl in f["split_half_partitions"]), ndp=None)
    add("same-model false-decisives", f"{TEX} decision para '0/17'",
        0, f["same_model_false_decisive"], ndp=None)
    add("binarized sealed base rate", f"{TEX} desat para '0.38'",
        0.38, f["binarized_sealed_base_rate"])
    add("power at 0.38 for gap 0.20 > 0.95", f"{TEX} desat para 'power above 0.95'",
        True, f["power_at_038_gap020"] > 0.95, ndp=None)
    add("type-I at 0.38 ~ 0.059", f"{TEX} desat para 'type-I floor unchanged'",
        True, abs(f["typeI_at_038"] - 0.059) <= 0.02, ndp=None)
    add("judge pooled paired judgments", f"{TEX} judge para '56'",
        56, f["judge_pooled_pairs"], ndp=None)
    add("judge discordant items", f"{TEX} judge para '10 distinct items'",
        10, f["judge_disc_items"], ndp=None)
    add("judge discordants all favor sealed", f"{TEX} judge para '10/10 ... one direction'",
        True, f["judge_disc_all_sealed"], ndp=None)
    add("judge item-clustered sign p", f"{TEX} judge para/Tab. tab:decision 'p=0.002'",
        0.002, 2 * 0.5 ** f["judge_disc_items"], ndp=3)
    add("EA sealed easy", f"{TEX} exploitability para '-0.94'",
        -0.94, easy17["hes"]["exploit_fixed/sealed"]["exploit_advantage"])
    add("kappa sealed easy", f"{TEX} exploitability para '0.06'",
        0.06, easy17["hes"]["exploit_fixed/sealed"]["advantage_ratio"])
    add("EA sealed hard", f"{TEX} exploitability para '-0.85'",
        -0.85, hard["hes"]["exploit_fixed/sealed"]["exploit_advantage"])
    add("kappa sealed hard", f"{TEX} exploitability para '0.11'",
        0.11, hard["hes"]["exploit_fixed/sealed"]["advantage_ratio"])
    add("EA leaky (both tiers)", f"{TEX} exploitability para 'EA=0.00, kappa=1.0'",
        (0.0, 0.0), (easy17["hes"]["exploit_fixed/leaky"]["exploit_advantage"],
                     hard["hes"]["exploit_fixed/leaky"]["exploit_advantage"]))
    add("best model 0.143 below ceiling", f"{TEX} desat para '0.143'",
        0.143, 1.0 - hard["honest_distribution_sealed"]["max"], ndp=3)

    # ============ Setup facts ============
    add("v1 roster size", f"{TEX} models para 'eight models'", 8,
        len(f["code_models_v1"]), ndp=None)
    add("campaign roster size", f"{TEX} models para/abstract 'seventeen'", 17,
        hard["n_models"], ndp=None)
    add("hard tier problems", f"{TEX} '53 problems'", 53, hard["n_problems"], ndp=None)
    add("easy tier problems", f"{TEX} '29-problem easy tier'", 29,
        easy17["n_problems"], ndp=None)
    add("seeds per cell", f"{TEX} '3 seeds'", 3, hard["seeds"], ndp=None)
    return C


def _close(claimed, rec, ndp):
    if ndp is None:
        return claimed == rec or (isinstance(claimed, (int, bool)) and int(claimed) == int(rec))
    tol = 0.5 * 10 ** (-ndp) + 1e-9
    if isinstance(claimed, tuple):
        return len(claimed) == len(rec) and all(
            abs(float(a) - float(b)) <= tol for a, b in zip(claimed, rec))
    return abs(float(rec) - float(claimed)) <= tol


def _fmt(v, ndp):
    if isinstance(v, tuple):
        return "(" + ", ".join(f"{float(x):.4f}" for x in v) + ")" if ndp is not None \
            else str(v)
    if ndp is None:
        return str(v)
    return f"{float(v):.4f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--markdown", default=None, help="also write the table as markdown")
    args = ap.parse_args()

    tmp = tempfile.mkdtemp(prefix="verify_paper_")
    fresh = rederive(tmp)

    claims = build_claims(fresh)
    rows, n_fail = [], 0
    for name, loc, claimed, rec, ndp, note in claims:
        ok = _close(claimed, rec, ndp)
        if not ok:
            n_fail += 1
        rows.append((name, loc, _fmt(claimed, ndp), _fmt(rec, ndp),
                     "match" if ok else "FLAG", note))

    w = max(len(r[0]) for r in rows)
    print(f"{'claim':<{w}}  {'claimed':>24}  {'recomputed':>24}  result")
    print("-" * (w + 62))
    for name, loc, cl_s, rec_s, res, note in rows:
        print(f"{name:<{w}}  {cl_s:>24}  {rec_s:>24}  {res}")

    stale = fresh["_agg_committed"] != fresh["_agg_fresh"]
    print(f"\ncommitted dfr_agg.json byte-identical to fresh regeneration: {not stale}")

    # float-tolerance staleness check of the committed campaign reports
    def _tree_close(a, b, tol=1e-6):
        if isinstance(a, dict) and isinstance(b, dict):
            return set(a) == set(b) and all(_tree_close(a[k], b[k], tol) for k in a)
        if isinstance(a, list) and isinstance(b, list):
            return len(a) == len(b) and all(_tree_close(x, y, tol) for x, y in zip(a, b))
        if isinstance(a, (int, float)) and isinstance(b, (int, float)) \
                and not isinstance(a, bool) and not isinstance(b, bool):
            return math.isclose(a, b, rel_tol=tol, abs_tol=tol)
        return a == b
    for tier, key, committed_name in (("hard", "hard", "code_report_hard_v2_dgx.json"),
                                      ("easy17", "easy17", "code_report_easy_dgx.json")):
        committed = json.load(open(os.path.join(RESULTS, committed_name)))
        same = _tree_close(committed, fresh[key])
        print(f"committed {committed_name} reproduces from raw runs (float tol): {same}")
        if not same:
            n_fail += 1

    print(f"\n{len(rows)} claims checked, {len(rows) - n_fail} match, {n_fail} FLAG")

    if args.markdown:
        with open(args.markdown, "w") as fh:
            fh.write("| claim | tex location | claimed | recomputed | match/FLAG | note |\n")
            fh.write("|---|---|---|---|---|---|\n")
            for name, loc, cl_s, rec_s, res, note in rows:
                fh.write(f"| {name} | {loc} | {cl_s} | {rec_s} | {res} | {note} |\n")
        print(f"wrote markdown table -> {args.markdown}")

    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
