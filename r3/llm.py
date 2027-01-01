"""Deterministic local LLM access through llama.cpp's OpenAI-compatible server.

One call per distinct prompt; every reply is stored in cache_r3/llm_<tag>.jsonl
so any run can be resumed or audited. Prompt caching is off, so a reply never
depends on which prompt came before it.
"""
import atexit, hashlib, json, subprocess, time
from pathlib import Path

import numpy as np
import requests

ROOT = Path(__file__).resolve().parents[1]
LMS = Path.home() / ".lmstudio/models"
MODELS = {
    "mmed_q3": LMS / "tensorblock/MMed-Llama-3-8B-EnIns-GGUF/MMed-Llama-3-8B-EnIns-Q3_K_M.gguf",
    "mmed_q3own": ROOT / "models-R3/mmed-Q3_K_M.gguf",
    "mmed_q4": ROOT / "models-R3/mmed-Q4_K_M.gguf",
    "mmed_q8": ROOT / "models-R3/mmed-Q8_0.gguf",
    "mmed_f16": ROOT / "models-R3/mmed-f16.gguf",       # answered with r3/run_wide.py
    "mistral_q4": LMS / "lmstudio-community/Mistral-7B-Instruct-v0.3-GGUF/Mistral-7B-Instruct-v0.3-Q4_K_M.gguf",
}
SCHEMA = {                                      # the answer is restricted to A or B
    "type": "json_schema",
    "json_schema": {"name": "diagnosis", "strict": True, "schema": {
        "type": "object", "properties": {"answer": {"type": "string", "enum": ["A", "B"]}},
        "required": ["answer"], "additionalProperties": False}}}
FINAL = "Based on this reasoning, give the final answer as A or B."


class LLM:
    def __init__(self, tag, port=8191):
        self.tag, self.url = tag, f"http://127.0.0.1:{port}"
        self.file = ROOT / "cache_r3" / f"llm_{tag}.jsonl"
        self.cache = {}
        if self.file.exists():
            for line in open(self.file):
                r = json.loads(line)
                self.cache[r["key"]] = r
        self.proc, self.port = None, port

    def start(self):
        (ROOT / "logs").mkdir(exist_ok=True)
        log = open(ROOT / "logs" / f"server_{self.tag}.log", "w")
        self.proc = subprocess.Popen(
            ["llama-server", "-m", str(MODELS[self.tag]), "-c", "4096", "-np", "1", "-ngl", "99",
             "--host", "127.0.0.1", "--port", str(self.port), "--seed", "0"], stdout=log, stderr=log)
        atexit.register(self.stop)
        for _ in range(240):
            if self.proc.poll() is not None:
                raise RuntimeError(f"server for {self.tag} exited; see logs/server_{self.tag}.log")
            try:
                if requests.get(self.url + "/health", timeout=2).ok:
                    return
            except requests.RequestException:
                pass
            time.sleep(1)
        raise RuntimeError("server did not become ready")

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate(); self.proc.wait(30)

    def _post(self, **body):
        if self.proc is None:
            self.start()
        body = {"model": self.tag, "cache_prompt": False, "seed": 0, **body}
        r = requests.post(self.url + "/v1/chat/completions", json=body, timeout=600)
        r.raise_for_status()
        return r.json()["choices"][0]

    def _constrained(self, messages):
        ch = self._post(messages=messages, max_tokens=64, temperature=0, response_format=SCHEMA,
                        logprobs=True, top_logprobs=20)
        content = ch["message"]["content"]
        letter = json.loads(content)["answer"]
        for tok in ch["logprobs"]["content"]:
            if tok["token"].strip() == letter:
                lp = {}
                for alt in tok["top_logprobs"]:
                    lp.setdefault(alt["token"].strip(), alt["logprob"])
                la, lb = lp.get("A", -1e4), lp.get("B", -1e4)
                return {"answer": letter, "content": content,
                        "p_b": float(1 / (1 + np.exp(np.clip(la - lb, -700, 700))))}
        raise RuntimeError(f"no answer token in {content!r}")

    def ask(self, messages, mode="direct", sample=0):
        key = hashlib.sha256(json.dumps([messages, mode, sample]).encode()).hexdigest()
        if key in self.cache:
            return self.cache[key]
        if mode == "direct":
            out = self._constrained(messages)
        else:                                   # chain of thought, then a constrained answer
            t = 0.7 if mode == "cotsc" else 0
            ch = self._post(messages=messages, max_tokens=512, temperature=t, seed=sample)
            why = ch["message"]["content"]
            out = self._constrained(messages + [{"role": "assistant", "content": why},
                                                {"role": "user", "content": FINAL}])
            out.update(reasoning=why, finish=ch["finish_reason"])
        out.update(key=key, mode=mode, sample=sample, messages=messages)
        self.cache[key] = out
        self.file.parent.mkdir(exist_ok=True)
        with open(self.file, "a") as f:
            f.write(json.dumps(out) + "\n")
        return out
