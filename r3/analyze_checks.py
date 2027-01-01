"""Deviation D7 (exploratory): two checks of statements in the paper. No model is called.
 (1) absent_calls: AUROC of r_k and its factors for a correct call, on absent calls alone.
 (2) withdrawal: a withdrawn present finding against the same finding absent, and against an
     unknown finding, taken as the mean of P(melanoma) with the finding present and absent.
Writes analysis_r3/checks.json."""
import json

import numpy as np

from r3.analyze_audit import OUT, POW, RES
from r3.stats import ci, cluster_aurocs
from r3.verify import load, verification


def absent(ds, e):
    V = load(ds, e); v = verification(V); i, k = np.where(~v["present"]); y = ~(V["concepts"][i, k] > 0)
    R = cluster_aurocs(y, {"r": v["r"][i, k], "coverage": v["cov"][i, k], "confidence": v["conf"][i, k], "area": v["area"][i]}, i, len(V["id"]))
    return {"n": len(y), "n_correct": int(y.sum()), "withdrawn": int((v["r"][i, k] < .25).sum()), **{a: {"auroc": s, "ci": ci(d)} for a, (s, d) in R.items()}}


def withdrawal(name):
    rows = json.load(open(RES / f"{name}.json"))["rows"]; p = np.array([r["graduated"] for r in rows])
    P, Q, A = np.array([(p[i], q, p[i - POW[int(k)]]) for i, r in enumerate(rows) for k, q in r["inconclusive"].items()]).T
    M = (P + A) / 2; m = P > .5
    return {"n": len(P), "melanoma_answers": int(m.sum()), **{a: {"mean_change": float((x - P).mean()), "to_nevus": int((x[m] <= .5).sum())}
            for a, x in (("withdrawn", Q), ("absent", A), ("unknown", M))}, "below_unknown": float((Q < M).mean())}


if __name__ == "__main__":
    D = {"absent_calls": {f"{d}/{e}": absent(d, e) for d in ("ph2", "derm7pt") for e in ("biomedclip", "monet", "dermlip")},
         "withdrawal": {n: withdrawal(n) for n in ("audit__mmed_q3", "audit__mmed_q4", "audit__mmed_q8", "audit__mistral_q4", "auditdef__mmed_q3")}}
    json.dump(D, open(OUT / "checks.json", "w"), indent=1)
    for a, x in D["absent_calls"].items(): print(a, x["n"], round(x["r"]["auroc"], 3), np.round(x["r"]["ci"], 3))
    for a, x in D["withdrawal"].items(): print(a, x)
