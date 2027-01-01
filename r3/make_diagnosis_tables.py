"""Diagnosis, ablation and attribution tables, written from the analysis files only."""
import json
from r3.verify import ROOT
A, P = ROOT / "analysis_r3", ROOT / "tables"
P.mkdir(exist_ok=True)
D = json.load(open(A / "diagnosis.json")); DS = ("ph2", "derm7pt")
M = ("sens", "spec", "bacc", "auroc")
v = lambda m, x: f"{x:.3f}" if m == "auroc" else f"{x:.1f}"
s = lambda m, x: f"{x:+.3f}" if m == "auroc" else f"{x:+.1f}"
HEAD = r" & \multicolumn{4}{c}{PH$^2$} & \multicolumn{4}{c}{Derm7pt} \\ \cmidrule(lr){2-5}\cmidrule(l){6-9}" + "\n" + r" & Sens & Spec & BAcc & AUROC & Sens & Spec & BAcc & AUROC \\"


def row(name, key, mark=False):
    out = []
    for d in DS:
        r = D[d]["runs"].get(key)
        for m in M:
            if r is None:
                out.append("--"); continue
            t = v(m, r[m]["est"])
            if mark and key in D[d]["vs_full"]:
                c = D[d]["vs_full"][key][m]["ci"]
                if c[0] > 0 or c[1] < 0:
                    t += r"$^{\ast}$"
            out.append(t)
    return f"{name} & " + " & ".join(out) + r" \\"


def write(name, L):
    (P / name).write_text("\n".join(L) + "\n")


def main():
    T = [r"\begin{table*}", r"\centering",
         r"\caption{Zero-shot diagnosis with BiomedCLIP and MMed-Llama-3 (Q3\_K\_M). Top: performance, with three reference points below the line. Bottom: paired differences with $95\%$ intervals. Sens, Spec and BAcc in \%.}",
         r"\label{tab:diagnosis}", r"\footnotesize", r"\setlength{\tabcolsep}{4pt}", r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{@{}lcccccccc@{}}", r"\toprule", HEAD, r"\midrule",
         row("Two-Step", "mmed_q3/twostep"), row("No verification", "mmed_q3/noverify"), row("GroundDerm", "mmed_q3/full"),
         r"\midrule", row("BiomedCLIP, direct diagnosis", "nollm/direct_vlm"), row("Concept count, no language model", "nollm/rule"), row("Expert concepts", "mmed_q3/expert"),
         r"\bottomrule", r"\end{tabular}}", "", r"\vspace{6pt}", r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{@{}llcccc@{}}", r"\toprule",
         r"GroundDerm minus & Dataset & Sens & Spec & BAcc & AUROC \\", r"\midrule"]
    for k, n in (("twostep", "Two-Step"), ("noverify", "No verification")):
        for d, nm in zip(DS, ("PH$^2$", "Derm7pt")):
            c = D[d]["vs_full"][f"mmed_q3/{k}"]
            T.append(f"{n if d == 'ph2' else ''} & {nm} & " + " & ".join(f"${s(m, c[m]['diff'])}$ $[{s(m, c[m]['ci'][0])}, {s(m, c[m]['ci'][1])}]$" for m in M) + r" \\")
    write("tab_diagnosis.tex", T + [r"\bottomrule", r"\end{tabular}}", r"\end{table*}"])

    T = [r"\begin{table*}", r"\centering",
         r"\caption{Ablation of the verification stage (top) and of the other components (bottom). Each row changes one choice; the mismatched configuration also uses $\rho=0.35$ and the fallback. $^{\ast}$ $95\%$ interval of the paired difference from GroundDerm excludes zero. --: not run or not applicable.}",
         r"\label{tab:ablation}", r"\footnotesize", r"\setlength{\tabcolsep}{4pt}", r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{@{}lcccccccc@{}}", r"\toprule", HEAD, r"\midrule",
         row("GroundDerm ($\\rho=0.5$)", "mmed_q3/full"), r"\midrule"]
    for n, k in (("$\\rho=0.3$", "rho30"), ("$\\rho=0.4$", "rho40"), ("$\\rho=0.6$", "rho60"), ("Fallback restored", "fallback"),
                 ("Binary tags after verification", "binary"), ("Otsu masks", "otsu"), ("Mismatched configuration", "r2config")):
        T.append(row(n, "mmed_q3/" + k, True))
    T.append(r"\midrule")
    for n, k in (("gScoreCAM instead of GradCAM", "gscore"), ("Occlusion instead of GradCAM", "occ"), ("Calibrated concept thresholds", "calibrated"),
                 ("One retrieved example ($K=1$)", "k1"), ("Three retrieved examples ($K=3$)", "k3"),
                 ("Chain of thought", "cot"), ("Chain of thought, $5$ samples", "cotsc")):
        T.append(row(n, "mmed_q3/" + k, True))
    write("tab_ablation.tex", T + [r"\bottomrule", r"\end{tabular}}", r"\end{table*}"])

    T = [r"\begin{table*}[!t]", r"\centering",
         r"\caption{Diagnosis with other language models and precisions. $^{\ast}$ $95\%$ interval of the paired difference from GroundDerm excludes zero.}",
         r"\label{tab:llms}", r"\footnotesize", r"\setlength{\tabcolsep}{4pt}", r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{@{}lcccccccc@{}}", r"\toprule", HEAD]
    for l, n in (("mmed_q3", r"MMed-Llama-3, Q3\_K\_M"), ("mmed_q4", r"MMed-Llama-3, Q4\_K\_M"), ("mmed_q8", r"MMed-Llama-3, Q8\_0"), ("mistral_q4", r"Mistral-7B, Q4\_K\_M")):
        T += [r"\midrule", rf"\multicolumn{{9}}{{@{{}}l}}{{\emph{{{n}}}}} \\"]
        for c, m in (("twostep", "Two-Step"), ("noverify", "No verification"), ("full", "GroundDerm")):
            T.append(row(r"\quad " + m, f"{l}/{c}", True))
            if "--" in T[-1]: print("missing", l, c)
    write("tab_llms.tex", T + [r"\bottomrule", r"\end{tabular}}", r"\end{table*}"])

    T = [r"\begin{table}", r"\centering",
         r"\caption{Attribution methods on the same BiomedCLIP calls. AUROC of $r_k$ for correct present calls and of coverage for lesion dependence, with the difference from lesion area and $95\%$ intervals.}",
         r"\label{tab:attribution}", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}", r"\resizebox{\linewidth}{!}{%", r"\begin{tabular}{@{}llcccc@{}}", r"\toprule",
         r" & & \multicolumn{2}{c}{Correct call} & \multicolumn{2}{c}{Lesion dependence} \\ \cmidrule(lr){3-4}\cmidrule(l){5-6}", r"Dataset & Attribution & AUROC & minus area & AUROC & minus area \\", r"\midrule"]
    a = lambda q: f"${q['auroc']:.3f}$ {{\\scriptsize $[{q['ci'][0]:.3f}, {q['ci'][1]:.3f}]$}}"
    e = lambda q: f"${q['diff']:+.3f}$ {{\\scriptsize $[{q['ci'][0]:+.3f}, {q['ci'][1]:+.3f}]$}}"
    for d, nm in zip(DS, ("PH$^2$", "Derm7pt")):
        R = json.load(open(A / f"attr_{d}.json"))
        for i, (t, n) in enumerate((("gradcam", "GradCAM"), ("gscore", "gScoreCAM"), ("occ", "Occlusion"))):
            x = R[t]; T.append(f"{nm if i == 0 else ''} & {n} & " + " & ".join((a(x["present"]["r"]), e(x["present"]["r_minus_area"]), a(x["causal_mean"]["coverage"]), e(x["causal_mean"]["coverage_minus_area"]))) + r" \\")
        if d == "ph2":
            T.append(r"\midrule")
    write("tab_attribution.tex", T + [r"\bottomrule", r"\end{tabular}}", r"\end{table}"])


if __name__ == "__main__":
    main()
