"""Secondary experiment, added after the first results: does defining the tag "INCONCLUSIVE" change what the reasoner does?

    python -m r3.define_tag [--dry]

The definition is appended to the system message of every graduated prompt. Replies go
to their own cache file, so this can run next to the main queue.
Writes results_r3/auditdef__mmed_q3.json and <dataset>__mmed_q3__def{full,noverify}.json.
"""
import argparse, itertools, json, time

import numpy as np

from r3.diagnose import OUT, builder
from r3.llm import LLM, ROOT
from r3.verify import CONCEPTS, MAL, filtered, load, unfiltered, verification

DEFINITION = ("\n\n### Tag Definition\n\nINCONCLUSIVE means that the finding could not be confirmed. "
              "It does not mean that the finding is absent.")


def define(messages):
    s, *rest = messages
    assert s["role"] == "system"
    return [{"role": "system", "content": s["content"] + DEFINITION}, *rest]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dry", action="store_true"); a = ap.parse_args()
    g = builder(True); M = lambda u: define(g.build_messages(u))
    plan = {}
    for ds in ("ph2", "derm7pt"):
        V = load(ds); v = verification(V); N = len(V["id"])
        plan[ds] = V, v, {"deffull": [M(filtered(v, i)) for i in range(N)],
                          "defnoverify": [M(unfiltered(v["present"][i])) for i in range(N)]}
        # sanity: without the definition these are exactly the prompts already answered
        for c, ms in plan[ds][2].items():
            old = json.load(open(OUT / f"{ds}__mmed_q3__{c[3:]}.json"))
            assert old["distinct_prompts"] == len({json.dumps(m) for m in ms}), (ds, c)
            assert [r["id"] for r in old["rows"]] == list(V["id"])
            print(ds, c, "distinct prompts", old["distinct_prompts"])
    if a.dry:
        print(json.dumps(plan["ph2"][2]["deffull"][0], indent=1, ensure_ascii=False)); return
    L = LLM("mmed_q3", port=8192)
    L.file = ROOT / "cache_r3" / "llm_mmed_q3_def.jsonl"
    L.cache = {r["key"]: r for r in map(json.loads, open(L.file))} if L.file.exists() else {}
    for ds, (V, v, cs) in plan.items():
        for c, ms in cs.items():
            t = time.time(); ans = {q: L.ask(m) for q, m in {json.dumps(m): m for m in ms}.items()}
            rows = [{"id": V["id"][i], "fold": int(V["fold"][i]), "label": int(V["label"][i]),
                     "present": v["present"][i].astype(int).tolist(), "s": np.round(v["s"][i], 5).tolist(),
                     "r": np.round(v["r"][i], 5).tolist(), "cov": np.round(v["cov"][i], 5).tolist(),
                     **{k: ans[json.dumps(m)][k] for k in ("answer", "p_b", "key")}} for i, m in enumerate(ms)]
            json.dump({"dataset": ds, "llm": "mmed_q3", "condition": c, "mode": "direct",
                       "distinct_prompts": len(ans), "rows": rows}, open(OUT / f"{ds}__mmed_q3__{c}.json", "w"))
            print(f"{ds} {c}: {time.time() - t:.0f} s", flush=True)
    rows, t = [], time.time()
    for bits in itertools.product([0, 1], repeat=8):
        u = unfiltered(bits)
        row = {"state": bits, "graduated": L.ask(M(u))["p_b"], "inconclusive": {}}
        for k in np.where(MAL & np.array(bits, bool))[0]:
            w = dict(u); w[CONCEPTS[k]] = (False, "unreliable", 0.0)
            row["inconclusive"][int(k)] = L.ask(M(w))["p_b"]
        rows.append(row)
        if len(rows) % 32 == 0:
            print(f"audit {len(rows)}/256 {time.time() - t:.0f} s", flush=True)
    json.dump({"llm": "mmed_q3", "concepts": CONCEPTS, "rows": rows}, open(OUT / "auditdef__mmed_q3.json", "w"))
    L.stop()


if __name__ == "__main__":
    main()
