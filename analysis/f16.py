"""The medical language model at 16 bits, next to 3, 4 and 8 bits. Writes analysis_r3/f16.json."""
import json

from analysis.diagnosis import OUT, compare, runs, summary
from r3.stats import strat_weights


def main():
    R, D = runs(), {}
    for ds in ("derm7pt", "ph2"):
        W = strat_weights(R[ds, "mmed_q3", "full"]["y"]); D[ds] = {}
        for l in ("mmed_q3", "mmed_q4", "mmed_q8", "mmed_f16"):
            a = R[ds, l, "full"]
            o = D[ds][l] = {c: summary(R[ds, l, c], W) for c in ("full", "noverify", "twostep")}
            for c in ("noverify", "twostep"): o["full_minus_" + c] = compare(a, R[ds, l, c], W)
            o["same_answer_as_f16"] = {c: float(100 * (R[ds, l, c]["pred"] == R[ds, "mmed_f16", c]["pred"]).mean()) for c in ("full", "noverify", "twostep")}
            print(ds, l, {c: [round(o[c][m]["est"], 3 if m == "auroc" else 1) for m in ("sens", "spec", "bacc", "auroc")] for c in ("full", "noverify", "twostep")}, "same as f16", o["same_answer_as_f16"])
            for c in ("noverify", "twostep"):
                x = o["full_minus_" + c]
                print("   minus", c, " ".join(f"{m} {x[m]['diff']:+.3f} [{x[m]['ci'][0]:+.3f},{x[m]['ci'][1]:+.3f}]" for m in ("sens", "spec", "bacc", "auroc")))
    json.dump(D, open(OUT / "f16.json", "w"), indent=1)


if __name__ == "__main__":
    main()
