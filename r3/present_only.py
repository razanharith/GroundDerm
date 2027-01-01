"""Secondary experiment, added after the main results: verification of present calls only. Absent calls keep the tag of the no-verification
prompt, because r_k carries no information about them; present calls are tagged as in GroundDerm.

    python -m r3.present_only --llm mmed_q3 [--dry]        runs (needs llama-server, as r3.diagnose)
    python -m r3.present_only --analyse                    comparisons -> analysis_r3/present_only.json
"""
import argparse, json, time

import numpy as np

from r3.diagnose import OUT, builder
from r3.verify import CONCEPTS, ROOT, filtered, load, verification

SET = {"mmed_q3": ("biomedclip", "monet", "dermlip"), "mmed_q4": ("biomedclip",), "mmed_q8": ("biomedclip",), "mistral_q4": ("biomedclip",)}


def messages(v, g):
    out = []
    for i in range(len(v["present"])):
        f = filtered(v, i)
        for k, c in enumerate(CONCEPTS):
            if not v["present"][i, k]:
                f[c] = (False, "reliable", 1.0)
        out.append(g.build_messages(f))
    return out


def run(llm, dry):
    from r3.llm import LLM
    L, g = LLM(llm), builder(True)
    for ds in ("ph2", "derm7pt"):
        for e in SET[llm]:
            V = load(ds, e); v = verification(V); ms = messages(v, g); uniq = {json.dumps(m): m for m in ms}
            name = ("" if e == "biomedclip" else e + "-") + "presentonly"
            if dry:
                print(ds, llm, name, "distinct prompts", len(uniq)); continue
            t = time.time(); ans = {q: L.ask(m) for q, m in uniq.items()}
            rows = [{"id": V["id"][i], "fold": int(V["fold"][i]), "label": int(V["label"][i]),
                     "present": v["present"][i].astype(int).tolist(), "s": np.round(v["s"][i], 5).tolist(),
                     "r": np.round(v["r"][i], 5).tolist(), "cov": np.round(v["cov"][i], 5).tolist(),
                     **{k: ans[json.dumps(m)][k] for k in ("answer", "p_b", "key")}} for i, m in enumerate(ms)]
            json.dump({"dataset": ds, "llm": llm, "condition": name, "mode": "direct", "distinct_prompts": len(uniq), "rows": rows},
                      open(OUT / f"{ds}__{llm}__{name}.json", "w"))
            print(f"{ds} {llm} {name}: {len(uniq)} prompts, {time.time() - t:.0f} s", flush=True)
    L.stop()


def analyse():
    from analysis.diagnosis import compare, runs, summary
    from r3.stats import strat_weights
    R, D = runs(), {}
    s = lambda c, k: f"{c['diff']:+.{k}f} [{c['ci'][0]:+.{k}f}, {c['ci'][1]:+.{k}f}]"
    for ds in ("ph2", "derm7pt"):
        W = strat_weights(R[ds, "mmed_q3", "full"]["y"])
        for llm, encs in SET.items():
            for e in encs:
                p = "" if e == "biomedclip" else e + "-"; a = R[ds, llm, p + "presentonly"]
                o = D[f"{ds}/{llm}/{e}"] = {"run": summary(a, W), **{f"minus_{b}": compare(a, R[ds, llm, p + b], W) for b in ("full", "noverify", "twostep")}}
                print(ds, llm, e, {m: round(o["run"][m]["est"], 3) for m in ("sens", "spec", "bacc", "auroc")})
                for b in ("full", "noverify", "twostep"):
                    print("   minus", b, {m: s(o[f"minus_{b}"][m], 3 if m == "auroc" else 1) for m in ("sens", "spec", "bacc", "auroc")})
    json.dump(D, open(ROOT / "analysis_r3/present_only.json", "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--llm", choices=list(SET)); ap.add_argument("--dry", action="store_true"); ap.add_argument("--analyse", action="store_true")
    a = ap.parse_args()
    analyse() if a.analyse else run(a.llm, a.dry)
