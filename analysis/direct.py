"""Secondary analysis, added after the main results: direct zero-shot diagnosis with each encoder against GroundDerm
with the same encoder. No model is called. Writes direct.json."""
import json

import numpy as np

from analysis.diagnosis import OUT, compare, runs, summary
from r3.stats import strat_weights
from r3.verify import load

if __name__ == "__main__":
    R, D = runs(), {}
    for ds in ("ph2", "derm7pt"):
        W = None
        for e in ("biomedclip", "monet", "dermlip"):
            P = R[ds, "mmed_q3", "full" if e == "biomedclip" else f"{e}-full"]
            V = load(ds, e)
            assert [str(i) for i in V["id"]] == [str(i) for i in P["ids"]]
            W = strat_weights(P["y"]) if W is None else W
            s = (V["dx_full"][:, 0] - V["dx_full"][:, 1]).astype(float)
            q = dict(P, p=s, pred=s > 0, distinct_prompts=0)
            D[f"{ds}/{e}"] = {"direct": summary(q, W), "grounderm_minus_direct": compare(P, q, W)}
    json.dump(D, open(OUT / "direct.json", "w"), indent=1)
    for k, v in D.items():
        c = v["grounderm_minus_direct"]
        print(k, {m: v["direct"][m] for m in ("sens", "spec", "bacc", "auroc")})
        print("   GroundDerm minus direct", {m: (round(c[m]["diff"], 3), [round(x, 3) for x in c[m]["ci"]]) for m in ("sens", "spec", "bacc", "auroc")})
