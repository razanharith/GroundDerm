"""Zero-shot answers of a language model that is larger than memory, such as the 16-bit one.

    python -m r3.run_wide --llm mmed_f16 --binary ./verify_draft

Needs the output of r3/prepare_wide.py and the compiled r3/verify_draft.cpp. Answers go to
cache_r3/llm_<tag>.jsonl under the keys of r3/llm.py, so that `python -m r3.diagnose --llm <tag>
--set core` then writes the result files. --check TAG compares with a saved cache and writes nothing.
"""
import argparse, json

import numpy as np

from r3.llm import MODELS, ROOT
from r3.wide import Wide


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", default="mmed_f16")
    ap.add_argument("--binary", default="./verify_draft")
    ap.add_argument("--prompts", default=str(ROOT / "cache_r3/wide_prompts.json"))
    ap.add_argument("--check")
    ap.add_argument("--n", type=int, default=4, help="prompts per pass")
    ap.add_argument("--layers", type=int, default=0, help="layers on the GPU")
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    P = json.load(open(a.prompts))
    cache = ROOT / "cache_r3" / f"llm_{a.check or a.llm}.jsonl"
    saved = {r["key"]: r for r in map(json.loads, open(cache))} if cache.exists() else {}
    ks = [k for k in P if (k in saved) == bool(a.check)]
    if not ks:
        return print("all answers are already saved")
    if a.limit:
        ks = [ks[i] for i in np.unique(np.linspace(0, len(ks) - 1, a.limit).astype(int))]
    W = Wide(a.binary, MODELS[a.llm], ROOT / "r3/answer.gbnf", a.layers, a.n)

    def save(k, r):
        with open(cache, "a") as f:
            f.write(json.dumps({**r, "key": k, "mode": "direct", "sample": 0, "messages": P[k]["messages"]}) + "\n")

    R = W.run({k: P[k]["tokens"] for k in ks}, {k: P[k]["draft"] for k in ks}, None if a.check else save)
    W.stop()
    if a.check:
        d = [abs(R[k]["p_b"] - saved[k]["p_b"]) for k in ks]
        print(f"answers equal {sum(R[k]['answer'] == saved[k]['answer'] for k in ks)}/{len(ks)}, "
              f"|difference in P(melanoma)| max {max(d):.4f} mean {np.mean(d):.4f}")
    else:
        print("finished", len(R))


if __name__ == "__main__":
    main()
