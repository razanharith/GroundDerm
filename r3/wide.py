"""Answers of a language model that does not fit in memory, one pass per batch of prompts.

The constrained answer (r3/answer.gbnf, the grammar that llama-server builds from
the schema of r3/llm.py) is {"answer": "A"} or {"answer": "B"}, with varying spaces
and an optional code fence. A draft of the tokens before the letter is appended to
each prompt, and one pass (r3/verify_draft.cpp) gives the token the model would choose at every step.
If it leaves the draft, the draft is corrected and the prompt is run again, so the
result is the greedy constrained answer of r3/llm.py without one pass per token.
"""
import subprocess, time
from collections import Counter
import numpy as np

A, B = 32, 33


def guess(known, c):
    """Next draft after the confirmed tokens c: a known path that starts with c, or c plus
    the rest of a known path after the same last tokens. Only the speed depends on it."""
    for d in known:
        if d[:len(c)] == c and len(d) > len(c): return d
    for n in (3, 2, 1):
        for d in known:
            for j in range(len(d) - n, -1, -1):
                if len(c) >= n and d[j:j + n] == c[-n:] and j + n < len(d): return c + d[j + n:]
    return c


class Wide:
    def __init__(self, binary, model, grammar, layers, n, threads=5, log=None):
        self.n = n
        self.p = subprocess.Popen(["nice", "-n", "10", binary, str(model), str(layers), str(n), str(threads), str(grammar), str(A), str(B)],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True)
        assert self.p.stdout.readline().strip() == "ready", "model not loaded"

    def batch(self, items):
        for k, prompt, draft in items:
            self.p.stdin.write(f"{k} {len(draft)} " + " ".join(map(str, prompt + draft)) + "\n")
        self.p.stdin.write("\n"); self.p.stdin.flush()
        out = {}
        while (line := self.p.stdout.readline().strip()) != "done":
            assert line, "checker stopped"
            k, *r = line.split()
            out[k] = [(int(a), float(b), float(c)) for a, b, c in (x.split(":") for x in r)]
        return out

    def run(self, prompts, drafts, each=None):
        """prompts: key -> tokens; drafts: key -> tokens before the letter. Returns key -> answer."""
        known = [list(d) for d, _ in Counter(map(tuple, drafts.values())).most_common()]
        todo = [(k, t, list(drafts[k])) for k, t in prompts.items()]; res = {}; passes = 0
        while todo:
            now, todo = todo[:self.n], todo[self.n:]
            t0 = time.time(); got = self.batch(now); passes += 1
            for k, prompt, draft in now:
                for i, (best, la, lb) in enumerate(got[k]):
                    if best in (A, B):
                        if draft[:i] not in known: known.append(draft[:i])
                        res[k] = {"answer": "AB"[best == B], "p_b": float(1 / (1 + np.exp(np.clip(la - lb, -700, 700)))),
                                  "path": draft[:i]}
                        if each: each(k, res[k])
                        break
                    if i == len(draft) or best != draft[i]:
                        c = draft[:i] + [best]
                        todo.append((k, prompt, guess(known, c)))
                        break
            print(f"pass {passes}: {len(res)}/{len(prompts)} done, {time.time() - t0:.1f} s", flush=True)
        return res

    def stop(self):
        self.p.stdin.close(); self.p.wait(60)
