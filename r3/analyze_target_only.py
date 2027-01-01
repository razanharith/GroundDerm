"""E1 detail: only the attribution target (and its score factor) changes, Stage 1 calls fixed."""
import json
from r3.analyze_concepts import OUT, paired
from r3.verify import load, verification
V = load("ph2"); a = verification(V)
R = {"ph2_target_and_factor": paired(V, a, verification(V, target="cos", score="sig")),
     "ph2_target_only": paired(V, a, verification(V, target="cos", score="conf"))}
json.dump(R, open(OUT / "target_only.json", "w"), indent=1); print(R)
