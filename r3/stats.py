"""Bootstrap statistics shared by the R3 analyses."""
import math

import numpy as np

B = 10000


def wauroc(y, s, W):
    """AUROC of score s for label y under each row of weights W [B,n]; ties count half."""
    y, s = np.asarray(y, bool), np.asarray(s, float)
    _, g = np.unique(s, return_inverse=True)
    G = g.max() + 1
    o = np.argsort(g, kind="stable")
    st = np.searchsorted(g[o], np.arange(G))
    P = np.add.reduceat((W * y)[:, o], st, axis=1)
    N = np.add.reduceat((W * ~y)[:, o], st, axis=1)
    below = np.cumsum(N, 1) - N
    d = P.sum(1) * N.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (P * (below + 0.5 * N)).sum(1) / d


def cluster_aurocs(y, scores, img, n_img, B=B, seed=0, chunk=500):
    """scores: dict name -> array over concept calls; img: image index of each call.
    Returns name -> (estimate, bootstrap draws), resampling images, same draws for all."""
    rng = np.random.default_rng(seed)
    one = np.ones((1, len(y)))
    out = {k: [float(wauroc(y, v, one)[0]), []] for k, v in scores.items()}
    for i in range(0, B, chunk):
        C = rng.multinomial(n_img, np.full(n_img, 1 / n_img), size=min(chunk, B - i)).astype(np.float32)
        W = C[:, img]
        for k, v in scores.items():
            out[k][1].append(wauroc(y, v, W))
    return {k: (e, np.concatenate(d)) for k, (e, d) in out.items()}


def ci(d, a=95):
    d = np.asarray(d); d = d[np.isfinite(d)]
    return [float(x) for x in np.percentile(d, [(100 - a) / 2, 100 - (100 - a) / 2])]


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def holm(ps):
    o = np.argsort(ps); out = np.empty(len(ps)); run = 0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (len(ps) - r) * ps[i])); out[i] = run
    return out.tolist()


def strat_weights(y, B=B, seed=0):
    """Bootstrap counts resampled within each class (R2 design), [B,n]."""
    rng = np.random.default_rng(seed); y = np.asarray(y)
    W = np.zeros((B, len(y)), np.float32)
    for c in (0, 1):
        i = np.where(y == c)[0]
        W[:, i] = rng.multinomial(len(i), np.full(len(i), 1 / len(i)), size=B)
    return W
