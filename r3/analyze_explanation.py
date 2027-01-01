"""Deviation D5 (exploratory): what verification does to the concepts that a reader sees.
Precision of the present calls before and after the withdrawal of unverified ones (r_k < 0.25),
and after withdrawing the same number of calls by lowest lesion area or lowest confidence.
Intervals resample images. No language model is used. Writes analysis_r3/explanation.json."""
import json

import numpy as np

from r3.analyze_concepts import OUT, RSTR
from r3.stats import B, ci
from r3.verify import load, verification


def summary(V, v, drop):
    C, P, r = V["concepts"] > 0, v["present"].copy(), v["r"]
    if drop:
        P[:, RSTR] = False
    n = len(P); keep = P & (r >= .25); out = P & ~keep; idx = np.argwhere(P); k = int(out.sum())

    def control(score):                      # withdraw the k calls with the lowest score
        ok = np.ones(len(idx), bool); ok[np.argsort(score, kind="stable")[:k]] = False
        M = np.zeros_like(P); M[tuple(idx[ok].T)] = True
        return M
    S = {"all": P, "kept": keep, "verified": P & (r >= .5), "by_area": control(v["area"][idx[:, 0]]), "by_confidence": control(v["conf"][tuple(idx.T)])}
    W = np.random.default_rng(0).multinomial(n, np.full(n, 1 / n), size=B).astype(float)
    q = {a: (W @ (M & C).sum(1)) / (W @ M.sum(1)) * 100 for a, M in S.items()}
    e = {a: 100 * float((M & C).sum() / M.sum()) for a, M in S.items()}
    d = lambda a, b: {"diff": e[a] - e[b], "ci": ci(q[a] - q[b])}
    return {"present": int(P.sum()), "withdrawn": k, "correct": int((P & C).sum()), "correct_kept": int((keep & C).sum()),
            "wrong": int((P & ~C).sum()), "wrong_withdrawn": int((out & ~C).sum()),
            "precision": {a: {"est": e[a], "ci": ci(q[a])} for a in S},
            "kept_minus_all": d("kept", "all"), "kept_minus_by_area": d("kept", "by_area"), "kept_minus_by_confidence": d("kept", "by_confidence")}


if __name__ == "__main__":
    D = {}
    for ds in ("ph2", "derm7pt"):
        for e in ("biomedclip", "monet", "dermlip"):
            V = load(ds, e); v = verification(V)
            D[f"{ds}/{e}"] = {"all_concepts": summary(V, v, False), "no_rstr": summary(V, v, True)}
    json.dump(D, open(OUT / "explanation.json", "w"), indent=1)
    f = lambda x: f"{x['diff']:+.1f} [{x['ci'][0]:+.1f}, {x['ci'][1]:+.1f}]"
    for k, d in D.items():
        for s, x in d.items():
            print(k, s, f"{x['precision']['all']['est']:.1f} -> {x['precision']['kept']['est']:.1f} (verified {x['precision']['verified']['est']:.1f})", f(x["kept_minus_all"]),
                  "| vs area", f(x["kept_minus_by_area"]), "| vs confidence", f(x["kept_minus_by_confidence"]), f"| correct kept {x['correct_kept']}/{x['correct']}, wrong withdrawn {x['wrong_withdrawn']}/{x['wrong']}")
