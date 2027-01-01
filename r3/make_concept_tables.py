"""LaTeX table for E1, from analysis_r3/concepts.json. Writes tables/tab_alignment.tex."""
import json
from r3.verify import ROOT
P = ROOT / "tables"; P.mkdir(exist_ok=True)
D = json.load(open(ROOT / "analysis_r3" / "concepts.json"))
a = lambda x: f"${x['auroc']:.3f}$ {{\\scriptsize $[{x['ci'][0]:.3f}, {x['ci'][1]:.3f}]$}}"
def d(x):
    s = f"{x['diff']:+.3f}"
    return f"${s}$ {{\\scriptsize $[{x['ci'][0]:+.3f}, {x['ci'][1]:+.3f}]$}}"
rows = [("Cosine", "Crop", "crop_cos_sig", None), ("Cosine", "Full", "full_cos_sig", "full_cos_sig"),
        ("Decision logit", "Crop", "crop_dec_conf", None), ("\\textbf{Decision logit}", "\\textbf{Full}", "aligned", "aligned")]
L = [r"\begin{table}", r"\centering",
     r"\caption{AUROC of $r_k$ for correct present calls, with $95\%$ intervals. The mismatched configuration is the first cosine row of each dataset, and cosine rows use a sigmoid of the cosine as confidence. Scoring on the crop changes the calls ($286$ present). The last block refers to the aligned method.}",
     r"\label{tab:alignment}", r"\footnotesize", r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{@{}llcc@{}}", r"\toprule",
     r"Attribution target & Scored on & PH$^2$ ($n=270$) & Derm7pt ($n=2{,}021$) \\", r"\midrule"]
for t, s, p, q in rows:
    c = [a(D["ph2"]["E1"][p]["present"]["r"]), a(D["derm7pt"]["E1"][q]["present"]["r"]) if q else "--"]
    L.append(f"{t} & {s} & {c[0]} & {c[1]} \\\\")
A = {k: D[k]["E1"]["aligned"] for k in ("ph2", "derm7pt")}
L += [r"\midrule"]
for n, f in (("Aligned minus mismatched", lambda k: d(D[k]["E1_aligned_minus_r2"]["all_concepts"])),
             ("\\quad without \\emph{regular streaks}", lambda k: d(D[k]["E1_aligned_minus_r2"]["no_rstr"])),
             ("Coverage alone", lambda k: a(A[k]["present"]["coverage"])), ("Confidence alone", lambda k: a(A[k]["present"]["confidence"])),
             ("Lesion area alone", lambda k: a(A[k]["present"]["area"])), ("$r_k$ minus lesion area", lambda k: d(A[k]["present"]["r_minus_area"])),
             ("\\quad without \\emph{regular streaks}", lambda k: d(A[k]["present_no_rstr"]["r_minus_area"])),
             ("$r_k$, present and absent calls", lambda k: a(A[k]["all"]["r"]))):
    L.append(f"\\multicolumn{{2}}{{@{{}}l}}{{{n}}} & {f('ph2')} & {f('derm7pt')} \\\\")
L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
(P / "tab_alignment.tex").write_text("\n".join(L) + "\n")
