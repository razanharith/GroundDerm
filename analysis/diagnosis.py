"""Diagnosis-level analyses: E2 to E9, E12, E13 and the reproduction of R2.
Writes analysis_r3/diagnosis.json. Every comparison is paired by image."""
import glob, json

import numpy as np

from r3.stats import ci, holm, mcnemar, strat_weights, wauroc
from r3.verify import CONCEPTS, MAL, ROOT, load

OUT = ROOT / "analysis_r3"; OUT.mkdir(exist_ok=True)


def runs():
    R = {}
    for f in sorted(glob.glob(str(ROOT / "results_r3" / "*__*__*.json"))):
        d = json.load(open(f))
        r = d["rows"]
        d["y"] = np.array([x["label"] for x in r]); d["pred"] = np.array([x["answer"] == "B" for x in r])
        d["p"] = np.array([x["p_b"] for x in r]); d["ids"] = [x["id"] for x in r]
        if d["mode"] != "cotsc":
            tie = np.isclose(d["p"], .5, atol=1e-3)
            assert ((d["p"] > .5) == d["pred"])[~tie].all(), f
        R[d["dataset"], d["llm"], d["condition"]] = d
    return R


def boot(d, W):
    y, p = d["y"] == 1, d["pred"]
    se, sp = (W[:, y] * p[y]).sum(1) / y.sum(), (W[:, ~y] * ~p[~y]).sum(1) / (~y).sum()
    return {"sens": 100 * se, "spec": 100 * sp, "bacc": 50 * (se + sp), "auroc": wauroc(y, d["p"], W)}


def point(d):
    y = d["y"] == 1
    se, sp = d["pred"][y].mean(), (~d["pred"][~y]).mean()
    return {"sens": 100 * se, "spec": 100 * sp, "bacc": 50 * (se + sp),
            "auroc": float(wauroc(y, d["p"], np.ones((1, len(y))))[0]), "acc": 100 * float((d["pred"] == y).mean())}


def compare(a, b, W):
    """a minus b."""
    assert a["ids"] == b["ids"]
    A, B, pa, pb = boot(a, W), boot(b, W), point(a), point(b)
    y, ca, cb = a["y"] == 1, a["pred"] == a["y"], b["pred"] == b["y"]
    o = {m: {"diff": float(pa[m] - pb[m]), "ci": ci(A[m] - B[m])} for m in A}
    for n, s in (("melanoma", y), ("nonmelanoma", ~y)):
        i, j = int((ca & ~cb & s).sum()), int((~ca & cb & s).sum())
        o[n] = {"only_a": i, "only_b": j, "p": mcnemar(i, j)}
    o["changed"] = int((a["pred"] != b["pred"]).sum())
    return o


def summary(d, W):
    p, b = point(d), boot(d, W)
    return {m: {"est": float(p[m]), "ci": ci(b[m])} for m in b} | {"acc": p["acc"], "distinct_prompts": d["distinct_prompts"]} \
        if hasattr(dict, "__or__") else dict({m: {"est": float(p[m]), "ci": ci(b[m])} for m in b}, acc=p["acc"], distinct_prompts=d["distinct_prompts"])


def referral(d, seed=0, n_rand=2000):
    """E12. Fixed rule: refer when a present melanoma-related concept is unverified."""
    rows = d["rows"]; y = d["y"] == 1; err = d["pred"] != y
    pres = np.array([r["present"] for r in rows], bool); r = np.array([x["r"] for x in rows])
    bad = (pres & MAL & (r < .25)).any(1); n = int(bad.sum())
    rng = np.random.default_rng(seed)

    def ev(ref):
        keep = ~ref
        return {"rate": float(ref.mean()), "missed_melanomas_retained": int((err & y & keep).sum()),
                "error_capture": float(err[ref].sum() / max(1, err.sum())),
                "missed_melanoma_capture": float((err & y & ref).sum() / max(1, (err & y).sum())),
                "system_sens": float(100 * (1 - (err & y & keep).sum() / y.sum())),
                "retained_error": float(err[keep].mean()) if keep.any() else None,
                "error_rate_referred": float(err[ref].mean()) if ref.any() else None}
    conf = np.abs(d["p"] - .5) + rng.random(len(y)) * 1e-9
    lowconf = np.zeros(len(y), bool); lowconf[np.argsort(conf)[:n]] = True
    rand = [ev(np.isin(np.arange(len(y)), rng.choice(len(y), n, replace=False))) for _ in range(n_rand)]
    ks = ("missed_melanomas_retained", "error_capture", "missed_melanoma_capture", "system_sens", "retained_error")
    o = {"total_missed": int((err & y).sum()), "total_errors": int(err.sum()), "verification": ev(bad), "llm_confidence": ev(lowconf),
         "random": {k: {"mean": float(np.mean([x[k] for x in rand])), "ci": ci([x[k] for x in rand])} for k in ks}}
    # bootstrap by image of the difference in capture, holding the flags fixed
    W = strat_weights(d["y"], 10000, 1)
    for k, t in (("missed_melanoma_capture", err & y), ("error_capture", err)):
        den = (W * t).sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            df = ((W * (t & bad)).sum(1) - (W * (t & lowconf)).sum(1)) / den
        o[f"{k}_verif_minus_conf"] = {"diff": o["verification"][k] - o["llm_confidence"][k], "ci": ci(df)}
    return o


def main():
    R, D = runs(), {}
    for ds in ("ph2", "derm7pt"):
        E = D[ds] = {"runs": {}, "vs_full": {}, "referral": {}}
        any_ = next(d for (s, _, _), d in R.items() if s == ds)
        W = strat_weights(any_["y"])
        for (s, l, c), d in R.items():
            if s == ds:
                E["runs"][f"{l}/{c}"] = summary(d, W)
        for (s, l, c), d in R.items():
            if s == ds:
                enc = c.split("-")[0] + "-" if "-" in c else ""
                ref = R.get((ds, l, enc + "full")) if c != enc + "full" else None
                if ref is not None:
                    E["vs_full"][f"{l}/{c}"] = compare(ref, d, W)      # full minus variant
        P = R.get((ds, "mmed_q3", "full"))
        if P is None:
            continue
        for (s, l, c), d in R.items():
            if s == ds and c.endswith("full") and d is not P:
                E["vs_full"][f"primary_minus_{l}/{c}"] = compare(P, d, W)
        E["referral"]["mmed_q3/full"] = referral(P)
        for l in ("mmed_q8", "mistral_q4"):
            if (ds, l, "full") in R:
                E["referral"][f"{l}/full"] = referral(R[ds, l, "full"])
        # E13 reference points
        V = load(ds); pres = np.array([r["present"] for r in P["rows"]], bool)
        diff = (pres & MAL).sum(1) - (pres & ~MAL).sum(1)
        for n, sc, cut in (("rule", diff.astype(float), 0), ("direct_vlm", (V["dx_full"][:, 0] - V["dx_full"][:, 1]).astype(float), 0)):
            q = dict(P, p=sc, pred=sc > cut, distinct_prompts=0)
            E["runs"][f"nollm/{n}"] = summary(q, W); E["vs_full"][f"nollm/{n}"] = compare(P, q, W)
        # agreement with the saved R2 decisions
        ref = {r["img_id"]: r["prediction"] == "Melanoma" for f in glob.glob(str(ROOT / f"results/R2_{'PH2_K0' if ds == 'ph2' else 'D7_K0_FULL'}/per_sample_*fold*.json")) for r in json.load(open(f))}
        q = R.get((ds, "mmed_q3", "r2config"))
        if q and ref:                           # only when the earlier results are present
            E["r2_reproduction"] = {"equal": int(sum(ref[i] == bool(p) for i, p in zip(q["ids"], q["pred"]))), "n": len(q["ids"])}
    tests = [(ds, v, cl) for ds in ("ph2", "derm7pt") for v in ("twostep", "noverify") for cl in ("melanoma", "nonmelanoma")
             if f"mmed_q3/{v}" in D[ds]["vs_full"]]
    ps = [D[ds]["vs_full"][f"mmed_q3/{v}"][cl]["p"] for ds, v, cl in tests]
    D["primary_tests"] = [{"dataset": a, "against": b, "class": c, "p": p, "p_holm": h} for (a, b, c), p, h in zip(tests, ps, holm(ps))]
    json.dump(D, open(OUT / "diagnosis.json", "w"), indent=1)
    for ds in ("ph2", "derm7pt"):
        print(ds, D[ds].get("r2_reproduction"))
        for k, v in D[ds]["runs"].items():
            c = D[ds]["vs_full"].get(k)
            f = lambda m: f"{c[m]['diff']:+.1f}[{c[m]['ci'][0]:+.1f},{c[m]['ci'][1]:+.1f}]" if c else ""
            print(f"  {k:28s} BAcc {v['bacc']['est']:.2f} Se {v['sens']['est']:.1f} Sp {v['spec']['est']:.1f} AUC {v['auroc']['est']:.3f} | full-this: Se {f('sens')} Sp {f('spec')} BA {f('bacc')}")


if __name__ == "__main__":
    main()
