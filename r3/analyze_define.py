"""Deviation D2 analysis -> analysis_r3/define.json. Comparisons as fixed in protocol_freeze.md."""
import json

import numpy as np

from r3.analyze_audit import OUT, POW, RES
from r3.analyze_diagnosis import compare, point, runs
from r3.stats import strat_weights


def reading(rows, p):
    """Effect of a withdrawn and of an absent finding, relative to the same finding present."""
    x = np.array([(p[i], q, p[i - POW[int(k)]]) for i, r in enumerate(rows) for k, q in r["inconclusive"].items()])
    m = x[:, 0] > .5
    return {"n": len(x), "melanoma_answers": int(m.sum()),
            **{n: {"mean_change": float((x[:, j] - x[:, 0]).mean()), "lowered": float((x[:, j] < x[:, 0]).mean()),
                   "to_nevus": int((x[m, j] <= .5).sum())} for j, n in ((1, "inconclusive"), (2, "absent"))}}


def main():
    R, out = runs(), {}
    for ds in ("ph2", "derm7pt"):
        g = lambda c: R[ds, "mmed_q3", c]
        W = strat_weights(g("full")["y"])
        out[ds] = {"points": {c: point(g(c)) for c in ("full", "deffull", "noverify", "defnoverify", "twostep")}}
        for a, b in (("deffull", "full"), ("defnoverify", "noverify"), ("deffull", "defnoverify"), ("deffull", "twostep")):
            c = out[ds][f"{a} minus {b}"] = compare(g(a), g(b), W)
            print(ds, a, "minus", b, {m: (round(c[m]["diff"], 3), np.round(c[m]["ci"], 3).tolist()) for m in ("sens", "spec", "bacc", "auroc")}, "changed", c["changed"])
        print({c: {k: round(float(x), 3) for k, x in v.items()} for c, v in out[ds]["points"].items()})
    for n, f in (("undefined", "audit__mmed_q3.json"), ("defined", "auditdef__mmed_q3.json")):
        rows = json.load(open(RES / f))["rows"]; p = np.array([r["graduated"] for r in rows])
        out[n] = reading(rows, p) | {"melanoma_states": int((p > .5).sum())}
        print(n, out[n])
    json.dump(out, open(OUT / "define.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
