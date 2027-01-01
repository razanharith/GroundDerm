"""Side-by-side comparison of the encoders (concepts, reliability, causal test): one job per dataset and encoder.

    python -m analysis.encoders DATASET ENCODER   -> analysis_r3/enc_<dataset>_<encoder>.json
"""
import json, sys
import numpy as np
from analysis.concepts import OUT, dependence, detector, paired, validity
from r3.stats import ci
from r3.verify import load, verification


def main(ds, e):
    V = load(ds, e); v = verification(V); w = "gt" if ds == "ph2" else "otsu"
    det, M = detector(V)
    D = {"dataset": ds, "encoder": e, "n_images": len(V["id"]), "detector": det,
         "validity": {"present": validity(V, v), "present_no_rstr": validity(V, v, drop_rstr=True), "all": validity(V, v, only="all")},
         "causal": {"mean": dependence(V, v, w, "mean"), "blur": dependence(V, v, w, "blur"), "mean_allcalls": dependence(V, v, w, "mean", "all")}}
    if e != "biomedclip":
        B = load(ds); assert B["id"] == V["id"]
        b = verification(B); db, MB = detector(B)
        D["minus_biomedclip"] = {"macro": {"diff": det["macro"]["auroc"] - db["macro"]["auroc"], "ci": ci(M - MB)},
                                 "r": paired_two(V, v, B, b), "r_no_rstr": paired_two(V, v, B, b, True)}
    json.dump(D, open(OUT / f"enc_{ds}_{e}.json", "w"), indent=1)
    print(ds, e, "done")


def paired_two(V, v, B, b, drop=False):
    """AUROC(r) difference; labels are shared, each encoder is judged on its own present calls."""
    assert np.array_equal(V["concepts"], B["concepts"])
    return paired(V, v, b, drop)


if __name__ == "__main__":
    main(*sys.argv[1:3])
