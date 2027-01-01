"""E10 analysis: agreement, clinical monotonicity and the effect of a withdrawal.

    python -m r3.analyze_audit            -> analysis_r3/audit.json
Rules follow protocol_freeze.md (E10). States are weighted by how often the aligned
Stage 1 produces them on each dataset.
"""
import itertools, json
from pathlib import Path

import numpy as np

from r3.verify import CONCEPTS, MAL, ROOT, load, verification

RES, OUT = ROOT / "results_r3", ROOT / "analysis_r3"
STATES = np.array(list(itertools.product([0, 1], repeat=8)))
POW = 2 ** np.arange(7, -1, -1)


def frequencies():
    f = {}
    for ds in ("ph2", "derm7pt"):
        idx = verification(load(ds))["present"].astype(int) @ POW
        f[ds] = np.bincount(idx, minlength=256) / len(idx)
    return f


def monotonicity(p, w=None):
    """Every (state without k, state with k) pair. Adding a melanoma-related concept should
    not lower p, adding a benign one should not raise it."""
    out = {}
    for k, c in enumerate(CONCEPTS):
        lo = np.where(STATES[:, k] == 0)[0]
        hi = lo + POW[k]
        d = (p[hi] - p[lo]) * (1 if MAL[k] else -1)
        flip = ((p[hi] > .5) != (p[lo] > .5)) & (d < 0)
        out[c] = dict(melanoma_related=bool(MAL[k]), pairs=len(lo), violations=int((d < 0).sum()),
                      decision_violations=int(flip.sum()), mean_effect=float(d.mean()),
                      min_effect=float(d.min()), max_effect=float(d.max()))
    tot = lambda key, m: sum(v[key] for v in out.values() if m is None or v["melanoma_related"] == m)
    s = {n: dict(rate=tot("violations", m) / tot("pairs", m),
                 decision_rate=tot("decision_violations", m) / tot("pairs", m), pairs=tot("pairs", m))
         for n, m in (("all", None), ("melanoma_related", True), ("benign", False))}
    return dict(per_concept=out, summary=s)


def withdrawal(rows, p):
    d, flip, per = [], [], {c: [] for i, c in enumerate(CONCEPTS) if MAL[i]}
    for i, r in enumerate(rows):
        for k, q in r["inconclusive"].items():
            d.append(q - p[i]); per[CONCEPTS[int(k)]].append(q - p[i])
            flip.append((p[i] > .5) and (q <= .5))
    d = np.array(d); mel = np.array([p[i] > .5 for i, r in enumerate(rows) for _ in r["inconclusive"]])
    return dict(n=len(d), mean=float(d.mean()), lowered=float((d < 0).mean()),
                melanoma_answers=int(mel.sum()), turned_to_nevus=int(np.sum(flip)),
                per_concept={c: float(np.mean(v)) for c, v in per.items()})


def kappa(a, b, w):
    po = float((w * (a == b)).sum()); pa, pb = float((w * a).sum()), float((w * b).sum())
    pe = pa * pb + (1 - pa) * (1 - pb)
    return po, ((po - pe) / (1 - pe) if pe < 1 else float("nan"))


def analyse(audits, freq):
    W = {"uniform": np.full(256, 1 / 256), **freq}
    P = {}
    out = {"models": {}, "agreement": {}}
    for name, A in audits.items():
        assert np.array_equal([r["state"] for r in A["rows"]], STATES), name
        out["models"][name] = {}
        for fam in ("binary", "graduated"):
            p = np.array([r[fam] for r in A["rows"]]); P[name, fam] = p
            out["models"][name][fam] = dict(
                melanoma_states=int((p > .5).sum()),
                melanoma_rate={k: float((w * (p > .5)).sum()) for k, w in W.items()},
                monotonicity=monotonicity(p))
        out["models"][name]["withdrawal"] = withdrawal(A["rows"], P[name, "graduated"])
        out["models"][name]["binary_vs_graduated"] = {
            k: kappa(P[name, "binary"] > .5, P[name, "graduated"] > .5, w) for k, w in W.items()}
    for a, b in itertools.combinations(audits, 2):
        out["agreement"][f"{a} vs {b}"] = {
            fam: {k: kappa(P[a, fam] > .5, P[b, fam] > .5, w) for k, w in W.items()}
            for fam in ("binary", "graduated")}
    out["states_occurring"] = {k: int((w > 0).sum()) for k, w in freq.items()}
    return out


def selftest():
    c = np.where(MAL, 1.0, -1.0)
    good = 1 / (1 + np.exp(-(STATES @ c)))
    m = monotonicity(good); assert m["summary"]["all"]["rate"] == 0 and m["summary"]["all"]["pairs"] == 1024
    assert monotonicity(1 - good)["summary"]["all"]["rate"] == 1
    rows = [dict(state=s.tolist(), binary=float(q), graduated=float(q),
                 inconclusive={int(k): float(good[i - POW[k]]) for k in np.where(MAL & (s > 0))[0]})
            for i, (s, q) in enumerate(zip(STATES, good))]
    w = withdrawal(rows, good); assert w["n"] == 5 * 128 and w["lowered"] == 1
    r = analyse({"x": dict(rows=rows), "y": dict(rows=rows)}, {"ph2": np.eye(256)[3]})
    assert r["agreement"]["x vs y"]["binary"]["uniform"][0] == 1
    print("selftest passed")


if __name__ == "__main__":
    selftest()
    fs = sorted(RES.glob("audit__*.json"))
    freq = frequencies()
    print("distinct states occurring:", {k: int((v > 0).sum()) for k, v in freq.items()})
    if fs:
        OUT.mkdir(exist_ok=True)
        r = analyse({f.stem.split("__")[1]: json.load(open(f)) for f in fs}, freq)
        json.dump(r, open(OUT / "audit.json", "w"), indent=1)
        for n, m in r["models"].items():
            print(n, {k: m["graduated"]["monotonicity"]["summary"][k] for k in ("melanoma_related", "benign")},
                  {k: v for k, v in m["withdrawal"].items() if k != "per_concept"})
        for n, a in r["agreement"].items(): print(n, a["graduated"])
