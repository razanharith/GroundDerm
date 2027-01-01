"""Stages 4 to 6 for every condition in the protocol.

    python -m r3.diagnose --llm mmed_q3 --set main [--dry]

Each condition is written to results_r3/<dataset>__<llm>__<condition>.json with
the concept states, reliabilities, prompt key, answer and P(melanoma) per image.
"""
import argparse, json, time
from pathlib import Path

import numpy as np

from datasets.concepts import PH2_CONCEPT_DESCRIPTIONS, PH2_CLASSES
from llm.prompt_builder import ReliabilityAwarePromptBuilder
from r3.llm import LLM, ROOT
from r3.verify import CONCEPTS, MAL, filtered, load, r2_config, unfiltered, verification

OUT = ROOT / "results_r3"


def builder(graduated=True, k=0, cot=False):
    return ReliabilityAwarePromptBuilder(
        concept_descriptions=PH2_CONCEPT_DESCRIPTIONS, class_names=PH2_CLASSES,
        use_graduated_confidence=graduated, num_few_shot=k,
        prompting_strategy="cot" if cot else "direct")


def demos(V, i, k, b):
    """k nearest training images of i's fold by cosine similarity, with expert concepts."""
    tr = np.where(V["fold"] != V["fold"][i])[0]
    sim = V["z_full"][tr] @ V["z_full"][i]
    out = []
    for j in tr[np.argsort(-sim, kind="stable")[:k]]:
        names = [c for c, p in zip(CONCEPTS, V["concepts"][j]) if p > 0.5]
        out.append(b.build_demonstration(names, int(V["label"][j])))
    return out


def f1_thresholds(V):
    """Per-fold thresholds maximising F1 on the other four folds: strict '>',
    candidates are the training scores plus one below the minimum, ties to the
    highest threshold (the R2 rule)."""
    s = 1 / (1 + np.exp(-V["d_full"].astype(float)))
    thr = np.zeros_like(s)
    for f in range(5):
        tr, te = V["fold"] != f, V["fold"] == f
        for k in range(8):
            y = V["concepts"][tr, k] > 0
            if not y.any():                 # never annotated (regular streaks on PH2)
                thr[te, k] = 2.0
                continue
            best = (-1.0, 0.5)
            for t in np.append(np.unique(s[tr, k]), s[tr, k].min() - 1e-6):
                p = s[tr, k] > t
                tp = (p & y).sum()
                f1 = 2 * tp / max(1, p.sum() + y.sum())
                best = max(best, (f1, t))
            thr[te, k] = best[1] + 1e-12
    return thr


def conditions(dataset, which, encoder="biomedclip"):
    """Returns the cache and a list of (name, verification, messages per image, mode)."""
    V = load(dataset, encoder)
    N = len(V["id"])
    ver = verification(V)
    g, bi = builder(True), builder(False)
    un = [unfiltered(ver["present"][i]) for i in range(N)]

    def full(v, rho=0.5, mc=0, b=g):
        return [b.build_messages(filtered(v, i, rho, mc)) for i in range(N)]

    conds = []
    add = lambda n, v, m, mode="direct": conds.append((n, v, m, mode))
    core = {"full": lambda: add("full", ver, full(ver)),
            "noverify": lambda: add("noverify", ver, [g.build_messages(u) for u in un]),
            "twostep": lambda: add("twostep", ver, [bi.build_messages(u) for u in un])}
    if which in ("core", "main"):
        for f in core.values():
            f()
    if which == "main":
        add("binary", ver, full(ver, b=bi))
        add("fallback", ver, full(ver, mc=3))
        for rho in (0.3, 0.4, 0.6):
            add(f"rho{int(rho * 100):02d}", ver, full(ver, rho))
        r2 = r2_config(V)
        add("r2config", r2, full(r2, 0.35, 3))
        r2u = [unfiltered(r2["present"][i]) for i in range(N)]
        add("r2twostep", r2, [bi.build_messages(u) for u in r2u])
        if dataset == "ph2":
            vo = verification(V, which="otsu")
            add("otsu", vo, full(vo))
        gt = dict(ver, present=V["concepts"] > 0)
        add("expert", gt, [bi.build_messages(unfiltered(V["concepts"][i])) for i in range(N)])
    if which == "attribution":
        for tag, key in (("gscore", "map_gscore"), ("occ", "map_occ")):
            v = verification(V, maps=load(dataset, encoder, tag)[key])
            add(tag, v, full(v))
    if which == "retrieval":
        for k in ((1, 3) if dataset == "ph2" else (1,)):
            b = builder(True, k)
            add(f"k{k}", ver, [b.build_messages(filtered(ver, i), demos(V, i, k, b)) for i in range(N)])
        if dataset == "ph2":
            vc = verification(V, thr=f1_thresholds(V))
            add("calibrated", vc, full(vc))
    if which == "cot":
        m = [builder(True, cot=True).build_messages(filtered(ver, i)) for i in range(N)]
        add("cot", ver, m, "cot")
        if dataset == "ph2":
            add("cotsc", ver, m, "cotsc")
    if which == "encoder":
        core["full"](); core["noverify"](); core["twostep"]()
    return V, conds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", default="mmed_q3")
    ap.add_argument("--set", required=True)
    ap.add_argument("--encoder", default="biomedclip")
    ap.add_argument("--datasets", nargs="+", default=["ph2", "derm7pt"])
    ap.add_argument("--dry", action="store_true", help="count distinct prompts only")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    L = LLM(a.llm)
    for ds in a.datasets:
        V, conds = conditions(ds, a.set, a.encoder)
        for name, v, msgs, mode in conds:
            if a.encoder != "biomedclip":
                name = f"{a.encoder}-{name}"
            uniq = {json.dumps(m): m for m in msgs}
            if a.dry:
                print(ds, name, "distinct prompts", len(uniq)); continue
            t = time.time()
            if mode == "cotsc":
                ans = {}
                for q, m in uniq.items():
                    r = [L.ask(m, mode, s) for s in range(1, 6)]
                    ans[q] = {"key": [x["key"] for x in r], "p_b": float(np.mean([x["answer"] == "B" for x in r]))}
                    ans[q]["answer"] = "B" if ans[q]["p_b"] > 0.5 else "A"
            else:
                ans = {q: L.ask(m, mode) for q, m in uniq.items()}
            rows = [{"id": V["id"][i], "fold": int(V["fold"][i]), "label": int(V["label"][i]),
                     "present": v["present"][i].astype(int).tolist(), "s": np.round(v["s"][i], 5).tolist(),
                     "r": np.round(v["r"][i], 5).tolist(), "cov": np.round(v["cov"][i], 5).tolist(),
                     "answer": ans[json.dumps(m)]["answer"], "p_b": ans[json.dumps(m)]["p_b"],
                     "key": ans[json.dumps(m)]["key"]} for i, m in enumerate(msgs)]
            json.dump({"dataset": ds, "llm": a.llm, "condition": name, "mode": mode,
                       "distinct_prompts": len(uniq), "rows": rows},
                      open(OUT / f"{ds}__{a.llm}__{name}.json", "w"))
            print(f"{ds} {name}: {len(uniq)} prompts, {time.time() - t:.0f} s", flush=True)
    L.stop()


if __name__ == "__main__":
    main()
