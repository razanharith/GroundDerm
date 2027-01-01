"""Secondary analysis, added after the main results: a withdrawn finding is averaged over present and absent, using the saved answers
of the 256-state audit. No language model is called. Writes average.json."""
import itertools, json
import numpy as np
from analysis.diagnosis import OUT, compare, runs, summary
from r3.stats import strat_weights
from r3.verify import ROOT

SET = [("mmed_q3", ""), ("mmed_q4", ""), ("mmed_q8", ""), ("mistral_q4", ""), ("mmed_q3", "monet-"), ("mmed_q3", "dermlip-")]


def average(present, r, s, tab, half=True):
    p = 0.0
    U = [k for k in range(8) if r[k] < .25]
    for c in itertools.product([0, 1], repeat=len(U)):
        st, w = list(present), 1.0
        for k, b in zip(U, c):
            q = .5 if half else s[k]
            st[k] = b; w *= q if b else 1 - q
        p += w * tab[tuple(st)]
    return p


def main():
    R, D = runs(), {}
    T = {l: {tuple(x["state"]): x["graduated"] for x in json.load(open(ROOT / f"results_r3/audit__{l}.json"))["rows"]} for l in ("mmed_q3", "mmed_q4", "mmed_q8", "mistral_q4")}
    # self-checks: with nothing withdrawn the average is the no-verification answer; weights sum to one
    assert abs(average([1] * 8, [0] * 8, [.3] * 8, {k: 1.0 for k in T["mmed_q3"]}, False) - 1) < 1e-9
    for ds in ("ph2", "derm7pt"):
        W = strat_weights(R[ds, "mmed_q3", "full"]["y"])
        for l, e in SET:
            f, n = R[ds, l, e + "full"], R[ds, l, e + "noverify"]
            chk = np.array([average(x["present"], [1] * 8, x["s"], T[l]) for x in f["rows"]])
            assert np.allclose(chk, n["p"], atol=1e-6), (ds, l, e, np.abs(chk - n["p"]).max())
            for v, half in (("half", True), ("score", False)):
                p = np.array([average(x["present"], x["r"], x["s"], T[l], half) for x in f["rows"]])
                q = dict(f, p=p, pred=p > .5, distinct_prompts=0)
                D[f"{ds} {l}/{e or 'biomedclip-'}{v}"] = {"run": summary(q, W), "minus_full": compare(q, f, W), "minus_noverify": compare(q, n, W)}
    for v in ("half", "score"):
        for ref in ("minus_full", "minus_noverify"):
            print(v, ref, {m: {"gain": sum(D[k][ref][m]["ci"][0] > 0 for k in D if k.endswith(v)), "loss": sum(D[k][ref][m]["ci"][1] < 0 for k in D if k.endswith(v))} for m in ("sens", "spec", "bacc", "auroc")})
    s = lambda c, k=1: f"{c['diff']:+.{k}f}[{c['ci'][0]:+.{k}f},{c['ci'][1]:+.{k}f}]"
    for k, d in D.items():
        r = d["run"]; print(f"{k:34s} Se {r['sens']['est']:.1f} Sp {r['spec']['est']:.1f} BA {r['bacc']['est']:.1f} AUC {r['auroc']['est']:.3f}")
        for ref in ("minus_full", "minus_noverify"):
            c = d[ref]; print(f"      {ref:15s} Se {s(c['sens'])} Sp {s(c['spec'])} BA {s(c['bacc'])} AUC {s(c['auroc'], 3)}")
    json.dump(D, open(OUT / "average.json", "w"), indent=1)


if __name__ == "__main__":
    main()
