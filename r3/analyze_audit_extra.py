"""Exploratory additions to E10 (not in the frozen protocol), for every audited model:
 (1) is a withdrawn call treated like an absent one, (2) how far one concept decides the answer.
-> analysis_r3/audit_extra.json"""
import json
import numpy as np
from r3.analyze_audit import OUT, POW, RES, STATES
from r3.verify import CONCEPTS, load, verification

TN = CONCEPTS.index("typical pigment network")
R = {}
for f in sorted(RES.glob("audit__*.json")):
    A = json.load(open(f))["rows"]; p = np.array([r["graduated"] for r in A])
    x = np.array([(p[i], q, p[i - POW[int(k)]]) for i, r in enumerate(A) for k, q in r["inconclusive"].items()])
    m = x[:, 0] > .5; o = {"n": len(x), "melanoma_answers": int(m.sum())}
    for j, n in ((1, "inconclusive"), (2, "absent")):
        o[n] = {"mean_change": float((x[:, j] - x[:, 0]).mean()), "to_nevus": int((x[m, j] <= .5).sum())}
    for fam in ("binary", "graduated"):
        q = np.array([r[fam] for r in A]) > .5; t = STATES[:, TN] == 1
        o[f"{fam}_melanoma_if_typical_network"] = [int(q[t].sum()), int(t.sum())]
        o[f"{fam}_melanoma_if_no_typical_network"] = [int(q[~t].sum()), int((~t).sum())]
    R[f.stem.split("__")[1]] = o
for ds in ("ph2", "derm7pt"):
    V = load(ds); R[f"{ds}_typical_network"] = {"called": float(verification(V)["present"][:, TN].mean()), "annotated": float((V["concepts"][:, TN] > 0).mean())}
json.dump(R, open(OUT / "audit_extra.json", "w"), indent=1); print(json.dumps(R))
