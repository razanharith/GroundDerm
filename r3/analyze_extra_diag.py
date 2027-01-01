"""Paired differences that analyze_diagnosis does not print or compute:
E3 at matched precision, E6 between encoders, E5, E9. Writes diagnosis_extra.json.
Every line is variant a minus variant b."""
import json
from r3.analyze_diagnosis import OUT, compare, runs
from r3.stats import strat_weights

Q3 = "mmed_q3"
PAIRS = [(f"{Q3}/{e}-full", f"{Q3}/{e}-{v}") for e in ("monet", "dermlip") for v in ("twostep", "noverify")]
PAIRS += [(f"{Q3}/{e}-{v}", f"{Q3}/{v}") for e in ("monet", "dermlip") for v in ("full", "twostep", "noverify")]
PAIRS += [(f"mistral_q4/{v}", f"mmed_q4/{v}") for v in ("full", "twostep", "noverify")]
PAIRS += [(f"{l}/full", f"{l}/{v}") for l in ("mmed_q4", "mmed_q8", "mistral_q4") for v in ("twostep", "noverify")]
PAIRS += [(f"{Q3}/{v}", f"{Q3}/full") for v in ("cot", "cotsc", "k1", "k3", "calibrated", "gscore", "occ")]


def main():
    R, D = runs(), {}
    for ds in ("ph2", "derm7pt"):
        W = strat_weights(R[ds, Q3, "full"]["y"]); D[ds] = {}
        print(ds)
        for a, b in PAIRS:
            x, y = R.get((ds, *a.split("/"))), R.get((ds, *b.split("/")))
            if x is None or y is None:
                continue
            c = D[ds][f"{a} minus {b}"] = compare(x, y, W)
            s = lambda m, k=1: f"{c[m]['diff']:+.{k}f}[{c[m]['ci'][0]:+.{k}f},{c[m]['ci'][1]:+.{k}f}]"
            print(f"  {a:22s} - {b:22s} Se {s('sens')} Sp {s('spec')} BA {s('bacc')} AUC {s('auroc', 3)}")
    json.dump(D, open(OUT / "diagnosis_extra.json", "w"), indent=1)


if __name__ == "__main__":
    main()
