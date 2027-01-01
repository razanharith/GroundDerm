"""Concept-level analyses that need no LLM: E1, E6 and E7 (reliability and
concept AUROC) and E11 (causal lesion dependence).
Writes analysis_r3/concepts.json."""
import json, sys

import numpy as np

from r3.stats import ci, cluster_aurocs
from r3.verify import CACHE, CONCEPTS, ROOT, coverage, load, mask, sig, verification

OUT = ROOT / "analysis_r3"; OUT.mkdir(exist_ok=True)
RSTR = CONCEPTS.index("regular streaks")


def summ(res):
    return {k: {"auroc": e, "ci": ci(d)} for k, (e, d) in res.items()}


def calls(V, ver, sel):
    i, k = np.where(sel)
    return i, k, V["concepts"][i, k] == ver["present"][i, k]


def validity(V, ver, only="present", drop_rstr=False, extra=None):
    """AUROC of r and its factors for whether the call matches the annotation."""
    sel = ver["present"].copy() if only == "present" else np.ones_like(ver["present"])
    if drop_rstr:
        sel[:, RSTR] = False
    i, k, y = calls(V, ver, sel)
    sc = {"r": ver["r"][i, k], "coverage": ver["cov"][i, k], "confidence": ver["conf"][i, k],
          "area": ver["area"][i], **{n: v[i, k] for n, v in (extra or {}).items()}}
    out = summ(res := cluster_aurocs(y, sc, i, len(V["id"])))
    out.update(n=len(y), n_correct=int(y.sum()), n_images=int(len(set(i))))
    out["r_minus_area"] = {"diff": res["r"][0] - res["area"][0], "ci": ci(res["r"][1] - res["area"][1])}
    r = ver["r"][i, k]
    out["tiers"] = {t: {"n": int(m.sum()), "precision": float(y[m].mean()) if m.any() else None}
                    for t, m in (("verified", r >= .5), ("partly", (r >= .25) & (r < .5)), ("unverified", r < .25))}
    return out


def paired(V, a, b, drop_rstr=False):
    """AUROC(r) of a minus b on present calls. Stage 1 may differ, so each uses its own calls."""
    n, seed, est, dr = len(V["id"]), 0, [], []
    for v in (a, b):
        sel = v["present"].copy()
        if drop_rstr: sel[:, RSTR] = False
        i, k, y = calls(V, v, sel)
        e, d = cluster_aurocs(y, {"r": v["r"][i, k]}, i, n, seed=seed)["r"]
        est.append(e); dr.append(d)
    return {"diff": est[0] - est[1], "ci": ci(dr[0] - dr[1])}


def detector(V):
    """Concept detection AUROC of s_k, per concept and macro (unannotated concepts skipped)."""
    s, n, out, dr = sig(V["d_full"]), len(V["id"]), {}, []
    for k, c in enumerate(CONCEPTS):
        y = V["concepts"][:, k] > 0
        if 0 < y.sum() < n:
            e, d = cluster_aurocs(y, {"s": s[:, k]}, np.arange(n), n)["s"]
            p = s[:, k] >= .5
            out[c] = {"auroc": e, "ci": ci(d), "prevalence": float(y.mean()), "called": float(p.mean()),
                      "f1": float(2 * (p & y).sum() / max(1, p.sum() + y.sum()))}
            dr.append(d)
    M = np.mean(dr, 0)
    out["macro"] = {"auroc": float(np.mean([v["auroc"] for v in out.values()])), "ci": ci(M)}
    return out, M


def dependence(V, ver, which, fill, only="present"):
    """E11. d_edit order: lesion filled (mean), background filled (mean), then both blurred."""
    E = V[f"d_edit_{which}"][:, [0, 1] if fill == "mean" else [2, 3]]
    sgn = np.where(ver["present"], 1, -1)
    d = V["d_full"] * sgn
    drop_les, drop_bg = d - E[:, 0] * sgn, d - E[:, 1] * sgn
    flips = (E[:, 0] * sgn) < 0
    sel = ver["present"] if only == "present" else np.ones_like(ver["present"])
    i, k = np.where(sel); y = flips[i, k]
    res = cluster_aurocs(y, {"coverage": ver["cov"][i, k], "r": ver["r"][i, k], "area": ver["area"][i],
                             "confidence": ver["conf"][i, k], "low_confidence": -ver["conf"][i, k]}, i, len(V["id"]))
    out = summ(res)
    out["coverage_minus_area"] = {"diff": res["coverage"][0] - res["area"][0],
                                  "ci": ci(res["coverage"][1] - res["area"][1])}
    rk = lambda x: np.argsort(np.argsort(x))
    out.update(n=len(y), lesion_dependent=float(y.mean()),
               background_dependent=float((((E[:, 1] * sgn) < 0)[i, k]).mean()),
               median_drop_lesion=float(np.median(drop_les[i, k])), median_drop_background=float(np.median(drop_bg[i, k])),
               spearman_cov_vs_net_drop=float(np.corrcoef(rk(ver["cov"][i, k]), rk((drop_les - drop_bg)[i, k]))[0, 1]))
    return out


def main():
    R = {}
    for ds in ("ph2", "derm7pt"):
        V = load(ds); D = R[ds] = {}
        cells = {"aligned": verification(V)}
        for tgt in ("cos", "dec"):
            for sc in ("sig", "conf"):
                cells[f"full_{tgt}_{sc}"] = verification(V, target=tgt, score=sc)
                if "d_crop" in V:
                    cells[f"crop_{tgt}_{sc}"] = verification(V, frame="crop", target=tgt, score=sc)
        if "d_crop" in V:                       # both stages on the crop
            VC = dict(V, cam_dec_full=V["cam_dec_crop"], mask_gt=V["mask_gt_crop"], cos_full=V["cos_crop"])
            cells["bothcrop_dec_conf"] = verification(VC, frame="crop")
        cells["r2"] = cells["crop_cos_sig" if ds == "ph2" else "full_cos_sig"]
        D["E1"] = {n: {"present": validity(V, v), "present_no_rstr": validity(V, v, drop_rstr=True),
                       "all": validity(V, v, only="all")} for n, v in cells.items()}
        D["E1_aligned_minus_r2"] = {"all_concepts": paired(V, cells["aligned"], cells["r2"]),
                                    "no_rstr": paired(V, cells["aligned"], cells["r2"], True)}
        if ds == "ph2":
            D["E1_otsu"] = validity(V, verification(V, which="otsu"))
            g, o = mask(V, "gt"), mask(V, "otsu")
            D["otsu_dice"] = float(np.mean(2 * (g * o).sum((1, 2)) / (g.sum((1, 2)) + o.sum((1, 2)))))
        det, base = detector(V); D["E6_detector"] = {"biomedclip": det}; D["E6_validity"] = {}; D["E6_macro_diff"] = {}
        for e in ("monet", "dermlip"):
            if (CACHE / f"vision_{ds}_{e}.npz").exists():
                VE = load(ds, e); dt, m = detector(VE)
                D["E6_detector"][e] = dt
                D["E6_macro_diff"][e] = {"diff": dt["macro"]["auroc"] - det["macro"]["auroc"], "ci": ci(m - base)}
                ve = verification(VE)
                D["E6_validity"][e] = {"present": validity(VE, ve), "present_no_rstr": validity(VE, ve, drop_rstr=True)}
        D["E7"], w = {}, ("gt" if ds == "ph2" else "otsu")
        alt = {"gradcam": cells["aligned"]}
        for tag, key in (("gscore", "map_gscore"), ("occ", "map_occ")):
            if (CACHE / f"vision_{ds}_biomedclip_{tag}.npz").exists():
                alt[tag] = verification(V, maps=load(ds, extra=tag)[key])
        for tag, v in alt.items():
            D["E7"][tag] = {"present": validity(V, v), "present_no_rstr": validity(V, v, drop_rstr=True),
                            "dependence_mean": dependence(V, v, w, "mean"), "dependence_blur": dependence(V, v, w, "blur")}
        D["E11"] = {f"{n}_{f}": dependence(V, v, w, f) for n, v in (("aligned", cells["aligned"]), ("cos_target", cells["full_cos_sig"]))
                    for f in ("mean", "blur")}
        D["E11"]["aligned_mean_allcalls"] = dependence(V, cells["aligned"], w, "mean", "all")
        r = cells["aligned"]
        p = r["present"]
        D["tier_counts_present"] = {"present": int(p.sum()), "unverified": int((p & (r["r"] < .25)).sum()),
                                    "partly": int((p & (r["r"] >= .25) & (r["r"] < .5)).sum()), "verified": int((p & (r["r"] >= .5)).sum()),
                                    "empty_maps_present": int((p & (r["cov"] == 0)).sum())}
        print(ds, "done", flush=True)
    json.dump(R, open(OUT / "concepts.json", "w"), indent=1)


if __name__ == "__main__":
    main()
