"""E10: the reasoner on every possible concept state (2^8 = 256).

    python -m r3.audit --llm mmed_q3

Three prompt families per LLM: binary tags (Two-Step), graduated tags with all
concepts verified (no verification), and the latter with one present
melanoma-related concept replaced by "inconclusive".
"""
import argparse, itertools, json, time

import numpy as np

from r3.diagnose import OUT, builder
from r3.llm import LLM
from r3.verify import CONCEPTS, MAL, unfiltered


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--llm", required=True); a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    L, g, b = LLM(a.llm), builder(True), builder(False)
    rows, t = [], time.time()
    for bits in itertools.product([0, 1], repeat=8):
        u = unfiltered(bits)
        row = {"state": bits, "binary": L.ask(b.build_messages(u))["p_b"],
               "graduated": L.ask(g.build_messages(u))["p_b"], "inconclusive": {}}
        for k in np.where(MAL & np.array(bits, bool))[0]:
            v = dict(u); v[CONCEPTS[k]] = (False, "unreliable", 0.0)
            row["inconclusive"][int(k)] = L.ask(g.build_messages(v))["p_b"]
        rows.append(row)
        if len(rows) % 32 == 0:
            print(f"{len(rows)}/256 {time.time() - t:.0f} s", flush=True)
    json.dump({"llm": a.llm, "concepts": CONCEPTS, "rows": rows}, open(OUT / f"audit__{a.llm}.json", "w"))
    L.stop()


if __name__ == "__main__":
    main()
