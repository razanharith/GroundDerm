"""E9 detail: how far the answer follows the label of the retrieved example, and E5
detail: how many chain-of-thought replies hit the token limit. Writes retrieval.json."""
import json
import numpy as np
from r3.analyze_diagnosis import OUT, compare, runs, summary
from r3.stats import strat_weights
from r3.verify import ROOT, load


def main():
    R, D = runs(), {}
    for ds in ("ph2", "derm7pt"):
        V = load(ds); Z = V["z_full"]; y = V["label"].astype(int); n = len(y); o = D[ds] = {}
        nn = np.zeros((n, 3), int)
        for i in range(n):
            tr = np.where(V["fold"] != V["fold"][i])[0]
            nn[i] = tr[np.argsort(-(Z[tr] @ Z[i]), kind="stable")[:3]]
        W = strat_weights(R[ds, "mmed_q3", "full"]["y"]); lab = y[nn]
        f, k1 = R[ds, "mmed_q3", "full"], R[ds, "mmed_q3", "k1"]
        assert list(map(str, V["id"])) == list(map(str, k1["ids"]))
        o["k1_equals_example_label"] = float(100 * (k1["pred"] == (lab[:, 0] == 1)).mean())
        o["k0_equals_example_label"] = float(100 * (f["pred"] == (lab[:, 0] == 1)).mean())
        for v in (0, 1):
            s = lab[:, 0] == v
            o[f"example_{'melanoma' if v else 'other'}"] = {"n": int(s.sum()), "k0_melanoma_pct": float(100 * f["pred"][s].mean()), "k1_melanoma_pct": float(100 * k1["pred"][s].mean())}
        q = dict(f, p=lab[:, 0].astype(float), pred=lab[:, 0] == 1, distinct_prompts=0)
        o["copy_1nn"] = summary(q, W); o["k1_minus_copy_1nn"] = compare(k1, q, W)
    # truncation
    for l in open(ROOT / "cache_r3/llm_mmed_q3.jsonl"):
        r = json.loads(l)
        if "cot" in json.dumps({k: v for k, v in r.items() if k not in ("messages", "text", "reasoning")}):
            D.setdefault("keys", list(r)); break
    json.dump(D, open(OUT / "retrieval.json", "w"), indent=1)
    print(json.dumps(D, indent=0)[:6000])


if __name__ == "__main__":
    main()
