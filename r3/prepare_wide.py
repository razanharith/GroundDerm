"""Prompts and drafts for r3/run_wide.py: saves cache_r3/wide_prompts.json.

    python -m r3.prepare_wide [--limit N]

The prompts are those of `r3.diagnose --set core`, as the tokens that llama-server makes from them.
The draft of a prompt is what the 8-bit model writes before the answer letter.
"""
import argparse, hashlib, json

import numpy as np
import requests

from r3.diagnose import conditions
from r3.llm import LLM, ROOT, SCHEMA

OUT = ROOT / "cache_r3" / "wide_prompts.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    P = {}
    for ds in ("derm7pt", "ph2"):
        for _, _, msgs, _ in conditions(ds, "core")[1]:
            for m in msgs:
                P[hashlib.sha256(json.dumps([m, "direct", 0]).encode()).hexdigest()] = {"messages": m}
    if a.limit:
        ks = list(P)
        P = {ks[i]: P[ks[i]] for i in np.unique(np.linspace(0, len(ks) - 1, a.limit).astype(int))}
    L = LLM("mmed_q8"); L.start()
    for p in P.values():
        text = requests.post(L.url + "/apply-template", json={"messages": p["messages"]}).json()["prompt"]
        p["tokens"] = requests.post(L.url + "/tokenize", json={"content": text, "add_special": True, "parse_special": True}).json()["tokens"]
        ch = L._post(messages=p["messages"], max_tokens=64, temperature=0, response_format=SCHEMA, logprobs=True, top_logprobs=20)
        letter, t = json.loads(ch["message"]["content"])["answer"], ch["logprobs"]["content"]
        n = next(i for i, x in enumerate(t) if x["token"].strip() == letter)
        p["draft"] = [x["id"] for x in t[:n]]
    L.stop()
    json.dump(P, open(a.out, "w"))
    print(len(P), "prompts saved in", a.out)


if __name__ == "__main__":
    main()
