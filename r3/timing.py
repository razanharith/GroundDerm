"""Wall time per image of the primary pipeline, image by image and without any cache.

    python -m r3.timing [--step 5]

Runs GroundDerm (BiomedCLIP, decision-aligned GradCAM, expert masks, MMed-Llama-3
Q3_K_M) on every fifth PH2 image (40 of 200). Model loading and the text embeddings, which are
computed once, are excluded; two warm-up images are discarded. Every answer is
compared with the saved primary run, so the timed code is the reported method.
Writes analysis_r3/timing.json.
"""
import argparse, json, time

import numpy as np
import torch
from PIL import Image

from r3.diagnose import OUT, builder
from r3.encoders import Encoder
from r3.llm import LLM, ROOT
from r3.scoring import ConceptHead, cam_from, forward_with_acts
from r3.verify import filtered, verification
from r3.vision import samples, to_frame


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", type=int, default=5, help="1 times all 200 images")
    a = ap.parse_args()
    enc = Encoder("biomedclip", "mps")
    head, b, L = ConceptHead(enc), builder(True), LLM("mmed_q3")
    L.start()
    S = samples("ph2")[::a.step]
    ref = {r["id"]: r for r in json.load(open(OUT / "ph2__mmed_q3__full.json"))["rows"]}
    T, same_calls, same_answer, dp = [], 0, 0, 0.0
    for n, (iid, _, _, _, ip, mp) in enumerate(S[:2] + S):
        t = [time.perf_counter()]
        x = enc.normalize(enc.to_rgb(Image.open(ip).convert("RGB")).to("mps")[None])
        m = to_frame(Image.open(mp).convert("L"))
        torch.mps.synchronize(); t.append(time.perf_counter())
        with torch.enable_grad():                                   # Stages 1 and 2
            z, acts = forward_with_acts(enc, x.requires_grad_(True))
            d = head.logits(z)[0]
            cams = [cam_from([v.detach() for v in acts],
                             torch.autograd.grad(d[k], acts, retain_graph=True), enc.grid).cpu() for k in range(8)]
        V = {"d_full": d.detach().cpu().numpy()[None], "cam_dec_full": torch.stack(cams).numpy()[None],
             "mask_gt": np.packbits(m)[None]}
        torch.mps.synchronize(); t.append(time.perf_counter())
        v = verification(V)                                         # Stage 3
        msg = b.build_messages(filtered(v, 0))                      # Stage 4
        t.append(time.perf_counter())
        out = L._constrained(msg)                                   # Stage 5, never cached
        t.append(time.perf_counter())
        if n < 2:
            continue
        T.append(np.diff(t))
        r = ref[iid]
        same_calls += v["present"][0].astype(int).tolist() == r["present"]
        same_answer += out["answer"] == r["answer"]
        dp = max(dp, abs(out["p_b"] - r["p_b"]))
    L.stop()
    T = np.array(T); T = np.c_[T, T.sum(1)]
    res = {"images": len(T), "same_calls": same_calls, "same_answer": same_answer, "max_abs_diff_p": dp,
           "seconds": {k: {"mean": T[:, i].mean(), "sd": T[:, i].std(ddof=1), "median": float(np.median(T[:, i]))}
                       for i, k in enumerate(["load", "score_and_heatmaps", "verify_and_prompt", "llm", "total"])}}
    print(json.dumps(res, indent=1))
    json.dump(res, open(ROOT / "analysis_r3" / "timing.json", "w"), indent=1)


if __name__ == "__main__":
    main()
