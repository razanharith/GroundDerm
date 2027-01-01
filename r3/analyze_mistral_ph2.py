"""Exploratory: nevi that verification turns into melanoma answers with Mistral on PH2, and
what was withdrawn in them. -> analysis_r3/mistral_ph2.json"""
import json
import numpy as np
from r3.verify import ROOT
g = lambda c: json.load(open(ROOT / f"results_r3/ph2__mistral_q4__{c}.json"))["rows"]
up = [f for f, n in zip(g("full"), g("noverify")) if f["label"] == 0 and f["answer"] == "B" and n["answer"] == "A"]
down = [f for f, n in zip(g("full"), g("noverify")) if f["label"] == 0 and f["answer"] == "A" and n["answer"] == "B"]
P, W = np.array([f["present"] for f in up], bool), np.array([f["r"] for f in up]) < .25
o = {"nevus_to_melanoma": len(up), "melanoma_to_nevus": len(down), "with_withdrawn_present": int((P & W).any(1).sum()),
     "only_absent_withdrawn": int((~(P & W).any(1) & (~P & W).any(1)).sum()), "nothing_withdrawn": int((~W.any(1)).sum())}
json.dump(o, open(ROOT / "analysis_r3/mistral_ph2.json", "w"), indent=1); print(o)
