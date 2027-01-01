"""Exploratory (not in the protocol). Does verification make reasoners agree less, how
concentrated are the concept states, and which images change. Writes settings.json."""
import json
from collections import Counter
import numpy as np
from r3.analyze_diagnosis import OUT, runs
from r3.stats import ci, strat_weights
from r3.verify import CONCEPTS, MAL

ENC = {"biomedclip": "", "monet": "monet-", "dermlip": "dermlip-"}


def main():
    R, D = runs(), {}
    for ds in ("ph2", "derm7pt"):
        o = D[ds] = {}; W = strat_weights(R[ds, "mmed_q3", "full"]["y"])
        for a, b in (("mmed_q4", "mistral_q4"), ("mmed_q3", "mmed_q4"), ("mmed_q3", "mmed_q8"), ("mmed_q4", "mmed_q8")):
            ag = {c: R[ds, a, c]["pred"] == R[ds, b, c]["pred"] for c in ("noverify", "full", "twostep")}
            d = (W * ag["full"]).sum(1) / W.sum(1) - (W * ag["noverify"]).sum(1) / W.sum(1)
            o[f"agree {a} {b}"] = {c: float(100 * v.mean()) for c, v in ag.items()} | {"full_minus_noverify_ci": [100 * x for x in ci(d)]}
        for e, p in ENC.items():
            d = R[ds, "mmed_q3", p + "full"]; y = d["y"] == 1
            pres = np.array([r["present"] for r in d["rows"]], bool); r = np.array([x["r"] for x in d["rows"]]); un = r < .25
            st = Counter(map(tuple, pres.astype(int)))
            o[f"states {e}"] = {"distinct": len(st), "top3_share": float(100 * sum(c for _, c in st.most_common(3)) / len(y)),
                "top": [([CONCEPTS[i] for i in np.flatnonzero(s)], c) for s, c in st.most_common(3)],
                "mal_present_per_image": float((pres & MAL).sum(1).mean()), "ben_present_per_image": float((pres & ~MAL).sum(1).mean()),
                "mal_withdrawn_pct": float(100 * (pres & MAL & un).sum() / max(1, (pres & MAL).sum())),
                "ben_withdrawn_pct": float(100 * (pres & ~MAL & un).sum() / max(1, (pres & ~MAL).sum())),
                "absent_withdrawn_pct": float(100 * (~pres & un).sum() / (~pres).sum()),
                "melanoma_answers_twostep_pct": float(100 * R[ds, "mmed_q3", p + "twostep"]["pred"].mean()),
                "melanoma_answers_noverify_pct": float(100 * R[ds, "mmed_q3", p + "noverify"]["pred"].mean()),
                "melanoma_answers_full_pct": float(100 * d["pred"].mean())}
        # which nevi become melanoma after verification
        for l in ("mmed_q3", "mmed_q4", "mmed_q8", "mistral_q4"):
            a, b = R[ds, l, "full"], R[ds, l, "noverify"]; y = a["y"] == 1
            up, dn = a["pred"] & ~b["pred"], ~a["pred"] & b["pred"]
            pres = np.array([r["present"] for r in a["rows"]], bool); un = np.array([x["r"] for x in a["rows"]]) < .25
            lost = (pres & un).any(1); lostm = (pres & MAL & un).any(1); onlyabs = ~lost & (~pres & un).any(1)
            o[f"flips {l}"] = {"to_melanoma": int(up.sum()), "of_which_nevus": int((up & ~y).sum()), "to_nevus": int(dn.sum()), "of_which_melanoma": int((dn & y).sum()),
                "to_melanoma_only_absent_withdrawn": int((up & onlyabs).sum()), "to_melanoma_lost_present": int((up & lost).sum()), "to_melanoma_lost_malignant": int((up & lostm).sum()),
                "to_nevus_lost_malignant": int((dn & lostm).sum()), "to_nevus_only_absent_withdrawn": int((dn & onlyabs).sum())}
        for k, v in o.items(): print(ds, k, v)
    json.dump(D, open(OUT / "settings.json", "w"), indent=1)


if __name__ == "__main__":
    main()
