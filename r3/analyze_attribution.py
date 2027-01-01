"""Attribution methods compared on the same calls (E7): python -m r3.analyze_attribution DATASET -> analysis_r3/attr_<dataset>.json"""
import json, sys
import numpy as np
from r3.analyze_concepts import OUT, dependence, paired, validity
from r3.verify import load, verification


def main(ds):
    V = load(ds); w = "gt" if ds == "ph2" else "otsu"
    v = {"gradcam": verification(V)}
    for tag, key in (("gscore", "map_gscore"), ("occ", "map_occ")):
        v[tag] = verification(V, maps=load(ds, extra=tag)[key])
        assert np.array_equal(v[tag]["present"], v["gradcam"]["present"])   # same calls, only the map differs
    R = {t: {"present": validity(V, x), "present_no_rstr": validity(V, x, drop_rstr=True),
             "causal_mean": dependence(V, x, w, "mean"), "causal_blur": dependence(V, x, w, "blur"),
             "empty": float((x["cov"][x["present"]] == 0).mean())} for t, x in v.items()}
    for t in ("gscore", "occ"):
        R[t]["minus_gradcam"] = {"r": paired(V, v[t], v["gradcam"]), "r_no_rstr": paired(V, v[t], v["gradcam"], True)}
    json.dump(R, open(OUT / f"attr_{ds}.json", "w"), indent=1); print(ds, "done")


if __name__ == "__main__":
    main(sys.argv[1])
