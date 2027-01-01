"""Stage 3: coverage, reliability and tiers, computed from the vision cache."""
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from models.reliability import ConceptReliabilityEstimator
from r3.scoring import CONCEPTS

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "cache_r3"
MALIGNANT = ["atypical pigment network", "blue-whitish veil", "irregular streaks",
             "irregular dots and globules", "regression structures"]
MAL = np.array([c in MALIGNANT for c in CONCEPTS])


def sig(x):
    return 1 / (1 + np.exp(-np.asarray(x, float)))


def load(dataset, encoder="biomedclip", extra=None):
    f = CACHE / f"vision_{dataset}_{encoder}{'_' + extra if extra else ''}.npz"
    V = dict(np.load(f))
    V["id"] = [str(i) for i in V["id"]]
    return V


def mask(V, which):
    return np.unpackbits(V[f"mask_{which}"], axis=1).reshape(-1, 224, 224).astype(np.float32)


def coverage(maps, M):
    """maps [N,8,h,w] nonnegative, M [N,224,224] -> [N,8]; an empty map gives 0."""
    out = np.zeros(maps.shape[:2])
    for i in range(0, len(maps), 64):
        H = F.interpolate(torch.tensor(maps[i:i + 64]).float(), size=(224, 224), mode="bilinear",
                          align_corners=False).numpy().astype(np.float64)
        e = H.sum((2, 3))
        out[i:i + 64] = np.where(e > 0, (H * M[i:i + 64, None]).sum((2, 3)) / np.where(e > 0, e, 1), 0)
    return out


def verification(V, *, frame="full", target="dec", score="conf", which=None, thr=0.5, maps=None):
    """Returns dict(s, present, cov, conf, r). `frame` is the Stage 1 frame.
    target 'dec' explains the call (sign follows presence); 'cos' is the R2 target.
    score 'conf' is the probability of the call made; 'sig' is the R2 sigmoid(cosine)."""
    which = which or ("gt" if "mask_gt" in V else "otsu")
    s = sig(V[f"d_{frame}"])
    present = s >= thr
    if maps is None:
        cam = V["cam_dec_full"] * np.where(present, 1, -1)[..., None, None] if target == "dec" else V["cam_cos_full"]
        maps = np.maximum(cam, 0)
    cov = coverage(maps, mask(V, which))
    conf = np.where(present, s, 1 - s) if score == "conf" else sig(V["cos_full"])
    return dict(s=s, present=present, cov=cov, conf=conf, r=cov * conf,
                area=mask(V, which).mean((1, 2)))


def aligned(V, **kw):
    return verification(V, **kw)


def r2_config(V):
    return verification(V, frame="crop" if "d_crop" in V else "full", target="cos", score="sig")


def filtered(ver, i, rho=0.5, min_concepts=0):
    est = ConceptReliabilityEstimator(rho=rho, min_concepts=min_concepts)
    rel = {}
    for k, c in enumerate(CONCEPTS):
        r = float(ver["r"][i, k])
        rel[c] = (r, "reliable" if r >= rho else "uncertain" if r >= rho / 2 else "unreliable")
    return est.filter_concepts({c: bool(ver["present"][i, k]) for k, c in enumerate(CONCEPTS)}, rel)


def unfiltered(present):
    return {c: (bool(p), "reliable", 1.0) for c, p in zip(CONCEPTS, present)}
