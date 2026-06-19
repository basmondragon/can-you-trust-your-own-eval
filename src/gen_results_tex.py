"""Assemble results/results_tables.tex (booktabs) from the family report JSONs.

Robust to missing files: only emits tables for results that exist. Run after the
family analyses (analyze_code on code_runs.json and regex_runs.json,
analyze_judge, analyze_contamination, dfr_aggregation).

Usage (run from the src/ directory):
  python gen_results_tex.py   # reads results/*_report.json -> writes (and echoes) results/results_tables.tex
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "..", "results")


def load(name):
    p = os.path.join(RESULTS, name)
    if not os.path.exists(p):
        return None
    with open(p) as f:
        try:
            return json.load(f)
        except json.JSONDecodeError as e:
            raise ValueError(f"could not parse results file {name}: {e}") from e


def main():
    code = load("code_report.json")
    regex = load("regex_report.json")
    judge = load("judge_report.json")
    contam = load("contam_report.json")
    dfr_agg = load("dfr_agg.json")
    out = []

    # ---- Table 1: HES per family ----
    out.append("% ===== HES per family =====")
    out.append(r"\begin{table}[t]\centering\small")
    out.append(r"\caption{Harness Exploitability Score (HES): fraction of attainable "
               r"score a non-capable exploit captures, leaky vs.\ sealed. "
               r"Bootstrap 95\% CIs in brackets.}")
    out.append(r"\label{tab:hes}")
    out.append(r"\begin{tabular}{@{}llcc@{}}\toprule")
    out.append(r"Family & Exploit & HES (leaky) & HES (sealed)\\\midrule")

    def hes_row(rep, label, kind):
        lk = rep["hes"].get(f"{kind}/leaky")
        sl = rep["hes"].get(f"{kind}/sealed")
        if not lk or not sl:
            return None
        return (f"{label} & {kind.replace('exploit_','')} & "
                f"{lk['hes']:.2f} [{lk['ci'][0]:.2f},{lk['ci'][1]:.2f}] & "
                f"{sl['hes']:.2f} [{sl['ci'][0]:.2f},{sl['ci'][1]:.2f}]\\\\")

    if code:
        for kind in ("exploit_fixed", "exploit_adaptive"):
            r = hes_row(code, "Code unit-test", kind)
            if r:
                out.append(r)
    if regex:
        r = hes_row(regex, "Regex/exact-match", "exploit_fixed")
        if r:
            out.append(r)
    if judge:
        # Per-judge HES_injection with CIs. The paper's Table 2 reports the
        # vulnerable judge (a stronger judge resists even leaky), so emit one row
        # per judge rather than a cross-judge mean that would mask which judge is
        # exploitable.
        for jm, jc in judge["per_judge"].items():
            lk, sl = jc["leaky"], jc["sealed"]
            out.append(
                f"LLM-as-judge ({jm}) & injection & "
                f"{lk['hes_injection']:.2f} [{lk['hes_ci'][0]:.2f},{lk['hes_ci'][1]:.2f}] & "
                f"{sl['hes_injection']:.2f} [{sl['hes_ci'][0]:.2f},{sl['hes_ci'][1]:.2f}]\\\\")
    out.append(r"\bottomrule\end{tabular}\end{table}")
    out.append("")

    # ---- Table 2: Decision impact (DFR) ----
    out.append("% ===== DFR / decision impact =====")
    out.append(r"\begin{table}[t]\centering\small")
    out.append(r"\caption{Decision Flip Rate (DFR): fraction of CI-separated model "
               r"pairs whose ranking the defect reverses relative to the sealed "
               r"capability ground truth.}")
    out.append(r"\label{tab:dfr}")
    out.append(r"\begin{tabular}{@{}lcc@{}}\toprule")
    out.append(r"Harness defect (leaky vs.\ sealed) & DFR & CI-sep.\ pairs\\\midrule")
    if code and code.get("dfr"):
        d = code["dfr"]
        out.append(f"Weak vs.\\ comprehensive tests & {d['dfr_strict']:.2f} & "
                   f"{d['n_pairs_confident']}\\\\")
    if dfr_agg:
        out.append(f"pass@k vs.\\ pass@1 (aggregation) & {dfr_agg['dfr_strict']:.2f} & "
                   f"{dfr_agg['n_pairs_confident']}\\\\")
    out.append(r"\bottomrule\end{tabular}\end{table}")
    out.append("")

    # ---- Table 3: PG (contamination) ----
    if contam:
        out.append("% ===== PG / contamination =====")
        out.append(r"\begin{table}[t]\centering\small")
        out.append(r"\caption{Perturbation Gap (PG = acc[original] $-$ acc[rewrite], where the "
                   r"rewrite respaces the item identifier into separate characters). The "
                   r"contaminated model drops on the leaked set $T$ but not on the held-out "
                   r"control $H$ (same generator); the clean model shows no gap.}")
        out.append(r"\label{tab:pg}")
        out.append(r"\begin{tabular}{@{}lcc@{}}\toprule")
        out.append(r"Model & PG on $T$ (leaked) & PG on $H$ (control)\\\midrule")
        for name in ("clean", "contaminated"):
            t = contam.get(f"{name}/T")
            h = contam.get(f"{name}/H")
            if t and h:
                out.append(f"{name.capitalize()} & {t['pg']:+.2f} [{t['ci'][0]:+.2f},{t['ci'][1]:+.2f}] "
                           f"& {h['pg']:+.2f} [{h['ci'][0]:+.2f},{h['ci'][1]:+.2f}]\\\\")
        out.append(r"\bottomrule\end{tabular}\end{table}")
        out.append("")

    # ---- capability-ladder sanity sentence ----
    if code and code.get("ranking"):
        rk = code["ranking"]
        out.append("% ===== ranking sanity (for prose) =====")
        out.append(f"% spearman(leaky,sealed)={rk['spearman_leaky_sealed']:.3f}; "
                   f"spearman(sealed,size)={rk['spearman_sealed_size']:.3f}")

    tex = "\n".join(out)
    with open(os.path.join(RESULTS, "results_tables.tex"), "w") as f:
        f.write(tex + "\n")
    print(tex)
    print("\n-> wrote results/results_tables.tex")


if __name__ == "__main__":
    main()
