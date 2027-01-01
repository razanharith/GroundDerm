"""Side-by-side encoder table (E6 and D1). Cells with no result yet print as '--' and are listed."""
import json
import numpy as np
from r3.stats import ci, strat_weights
from r3.verify import ROOT
from r3.analyze_diagnosis import boot, point
A, RES, P = ROOT / "analysis_r3", ROOT / "results_r3", ROOT / "tables"
P.mkdir(exist_ok=True)
ENC = (("biomedclip", "BiomedCLIP"), ("monet", "MONET"), ("dermlip", "DermLIP"))
rng3 = lambda x, s="": f"${x[0]:{s}.3f}$ {{\\scriptsize $[{x[1]:{s}.3f}, {x[2]:{s}.3f}]$}}"
au = lambda q: rng3((q["auroc"], *q["ci"]))
di = lambda q: rng3((q["diff"], *q["ci"]), "+")
X = json.load(open(A / "explanation.json"))                    # D5, from analyze_explanation.py
CONCEPT = (("Concept detection, macro AUROC", lambda D: au(D["detector"]["macro"])),
           ("Present calls that are correct (\\%)", lambda D: f"${100 * D['validity']['present']['n_correct'] / D['validity']['present']['n']:.1f}$ {{\\scriptsize of ${D['validity']['present']['n']:,}$}}".replace(",", "{,}")),
           ("\\quad after verification", lambda D: (lambda q: f"${q['est']:.1f}$ {{\\scriptsize $[{q['ci'][0]:.1f}, {q['ci'][1]:.1f}]$}}")(X[f"{D['dataset']}/{D['encoder']}"]["all_concepts"]["precision"]["kept"])),
           ("$r_k$ for correct calls, AUROC", lambda D: au(D["validity"]["present"]["r"])),
           ("\\quad minus lesion area", lambda D: di(D["validity"]["present"]["r_minus_area"])),
           ("\\quad same, no \\emph{regular streaks}", lambda D: di(D["validity"]["present_no_rstr"]["r_minus_area"])),
           ("Lesion-dependent present calls (\\%)", lambda D: f"${100 * D['causal']['mean']['lesion_dependent']:.1f}$"),
           ("Coverage for lesion dependence, AUROC", lambda D: au(D["causal"]["mean"]["coverage"])),
           ("\\quad minus lesion area", lambda D: di(D["causal"]["mean"]["coverage_minus_area"])))
DX = (("Sensitivity, GroundDerm (\\%)", "full", "sens"), ("Specificity, GroundDerm (\\%)", "full", "spec"),
      ("BAcc, GroundDerm (\\%)", "full", "bacc"), ("BAcc, Two-Step (\\%)", "twostep", "bacc"), ("BAcc, direct diagnosis (\\%)", "direct", "bacc"),
      ("Diagnosis AUROC, GroundDerm", "full", "auroc"), ("Diagnosis AUROC, direct diagnosis", "direct", "auroc"))


def dx(ds, e, cond, m, memo={}):
    if cond == "direct":                                     # D4, from analyze_direct.py
        q = json.load(open(A / "direct.json"))[f"{ds}/{e}"]["direct"][m]
        return rng3((q["est"], *q["ci"])) if m == "auroc" else f"${q['est']:.1f}$ {{\\scriptsize $[{q['ci'][0]:.1f}, {q['ci'][1]:.1f}]$}}"
    f = RES / f"{ds}__mmed_q3__{'' if e == 'biomedclip' else e + '-'}{cond}.json"
    if not f.exists():
        return None
    if f not in memo:
        d = json.load(open(f)); r = d["rows"]
        d["y"] = np.array([x["label"] for x in r]); d["pred"] = np.array([x["answer"] == "B" for x in r]); d["p"] = np.array([x["p_b"] for x in r])
        memo[f] = point(d), boot(d, strat_weights(d["y"]))
    p, b = memo[f]; c = ci(b[m])
    if m == "auroc":
        return rng3((p[m], *c))
    return f"${p[m]:.1f}$ {{\\scriptsize $[{c[0]:.1f}, {c[1]:.1f}]$}}"


def main():
    miss, L = [], [r"\begin{table*}[!t]", r"\centering",
        r"\caption{The pipeline with three frozen encoders. Brackets give $95\%$ intervals.}",
        r"\label{tab:encoders}", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}", r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{@{}lccc@{}}", r"\toprule",
        " & " + " & ".join(n for _, n in ENC) + r" \\"]
    for ds, nm in (("ph2", "PH$^2$"), ("derm7pt", "Derm7pt")):
        L += [r"\midrule", rf"\multicolumn{{4}}{{@{{}}l}}{{\textbf{{{nm}}}}} \\"]
        D = {e: json.load(open(A / f"enc_{ds}_{e}.json")) if (A / f"enc_{ds}_{e}.json").exists() else None for e, _ in ENC}
        for t, f in CONCEPT:
            L.append(t + " & " + " & ".join(f(D[e]) if D[e] else "--" for e, _ in ENC) + r" \\")
        miss += [f"{ds}/{e} concepts" for e, _ in ENC if not D[e]]
        for t, c, m in DX:
            v = [dx(ds, e, c, m) for e, _ in ENC]
            miss += [f"{ds}/{e} {c}" for (e, _), x in zip(ENC, v) if x is None]
            L.append(t + " & " + " & ".join(x or "--" for x in v) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}}", r"\end{table*}"]
    (P / "tab_encoders.tex").write_text("\n".join(L) + "\n")
    print("missing:", sorted(set(miss)))


if __name__ == "__main__":
    main()
