"""Stage 1 scores, decision logits and Stage 2 attribution."""
import torch
import torch.nn.functional as F

from datasets.concepts import PH2_CONCEPT_REFERENCES, PH2_CONCEPT_TEMPLATES

CONCEPTS = list(PH2_CONCEPT_TEMPLATES)


class ConceptHead:
    """Text side of Stage 1: 3 templates x (1 concept + 2 references) per concept."""

    def __init__(self, enc):
        self.T = enc.temperature
        rows = []
        for c in CONCEPTS:
            refs = [t if "pattern" in t else t + " pattern presented in image"
                    for t in PH2_CONCEPT_REFERENCES[c]]
            for v in PH2_CONCEPT_TEMPLATES[c]:
                rows += [v] + refs
        assert len(rows) == 8 * 3 * 3
        self.t = enc.text(rows).view(8, 3, 3, -1).detach()

    def logits(self, z):
        """z [B,D] -> logit(s_k) [B,8], computed in log space so it never saturates."""
        sim = torch.einsum("bd,kjrd->bkjr", z, self.t) / self.T
        lse = torch.logsumexp(sim, -1)
        log_p = torch.logsumexp(sim[..., 0] - lse, -1)                          # log sum_j p_j
        log_q = torch.logsumexp(torch.logsumexp(sim[..., 1:], -1) - lse, -1)    # log sum_j (1-p_j)
        return log_p - log_q

    def cosines(self, z):
        """Raw cosine with the first template: the R2 Stage 2 target and score."""
        return z @ self.t[:, 0, 0].T


def cam_from(acts, grads, grid, n_layers=4):
    """R2 GradCAM: channel weights = mean patch gradient; mean over layers; border
    patches zeroed. Returned signed at low resolution: the map for a target t is
    ReLU(cam), and the map for -t is ReLU(-cam)."""
    n = grid[0] * grid[1]
    cam = 0
    for a, g in list(zip(acts, grads))[-n_layers:]:
        a, g = a[0], g[0]
        assert a.shape[0] == n + 1
        cam = cam + (g[1:].mean(0, keepdim=True) * a[1:]).sum(-1)
    cam = (cam / n_layers).reshape(grid).clone()
    cam[0] = cam[-1] = 0
    cam[:, 0] = cam[:, -1] = 0
    return cam


def forward_with_acts(enc, x, n_layers=4):
    acts, hooks = [], []

    def hook(_, __, out):
        acts.append(out[0] if isinstance(out, tuple) else out)
    for b in list(enc.blocks)[-n_layers:]:
        hooks.append(b.register_forward_hook(hook))
    try:
        z = enc.image(x)
    finally:
        for h in hooks:
            h.remove()
    return z, acts


def gradcams(enc, head, x):
    """Signed GradCAM maps for one image [1,3,224,224] under both targets.
    Returns (logits [8], cosines [8], cams of logit(s_k), cams of the cosine)."""
    with torch.enable_grad():
        x = x.clone().requires_grad_(True)
        z, acts = forward_with_acts(enc, x)
        d, c = head.logits(z)[0], head.cosines(z)[0]
        out = {"dec": [], "cos": []}
        for key, target in (("dec", d), ("cos", c)):
            for k in range(8):
                g = torch.autograd.grad(target[k], acts, retain_graph=True)
                out[key].append(cam_from([a.detach() for a in acts], g, enc.grid).cpu())
    return d.detach().cpu(), c.detach().cpu(), torch.stack(out["dec"]), torch.stack(out["cos"])


def gscorecam(enc, head, x, topk=300, batch=64):
    """gScoreCAM: the top-k channels by mean gradient, each scored by the target
    on the image masked with that channel's activation map (Score-CAM weights).
    The activation layer is the penultimate block output, the last whose patch
    tokens receive a gradient in a CLS-pooled ViT."""
    with torch.enable_grad():
        xx = x.clone().requires_grad_(True)
        z, acts = forward_with_acts(enc, xx, n_layers=2)
        a = acts[0]
        d = head.logits(z)[0]
        sign = torch.where(d >= 0, 1.0, -1.0).detach()
        G = torch.stack([torch.autograd.grad(d[k] * sign[k], a, retain_graph=True)[0][0, 1:].mean(0)
                         for k in range(8)])                      # [8,D]
    A = a.detach()[0, 1:].T.reshape(-1, *enc.grid)                # [D,h,w]
    lo, hi = A.amin((1, 2), keepdim=True), A.amax((1, 2), keepdim=True)
    M = F.interpolate(((A - lo) / (hi - lo + 1e-8))[None], size=(224, 224), mode="bilinear",
                      align_corners=False)[0]
    idx = G.topk(topk, dim=1).indices
    need = torch.unique(idx)
    S = torch.zeros(A.shape[0], 8, device=A.device)
    with torch.no_grad():
        for i in range(0, len(need), batch):
            j = need[i:i + batch]
            S[j] = head.logits(enc.image(x * M[j][:, None])) * sign
    maps = []
    for k in range(8):
        w = torch.softmax(S[idx[k], k], 0)
        m = F.relu((w[:, None, None] * A[idx[k]]).sum(0))
        m[0] = m[-1] = 0
        m[:, 0] = m[:, -1] = 0
        maps.append(m.cpu())
    return torch.stack(maps)


def occlusion(enc, head, rgb, fill, win=48, stride=16, batch=64):
    """Drop in the signed decision logit when a win x win window is painted with
    the fill colour; per-pixel mean of the positive drops, returned at 14 x 14."""
    dev = rgb.device
    pos = [(i, j) for i in range(0, 224 - win + 1, stride) for j in range(0, 224 - win + 1, stride)]
    with torch.no_grad():
        d = head.logits(enc.image(enc.normalize(rgb[None])))[0]
        sign = torch.where(d >= 0, 1.0, -1.0)
        num = torch.zeros(8, 224, 224, device=dev)
        den = torch.zeros(224, 224, device=dev)
        for s in range(0, len(pos), batch):
            ps = pos[s:s + batch]
            X = rgb[None].repeat(len(ps), 1, 1, 1)
            for n, (i, j) in enumerate(ps):
                X[n, :, i:i + win, j:j + win] = fill[:, None, None]
            drop = ((d - head.logits(enc.image(enc.normalize(X)))) * sign).clamp(min=0)
            for n, (i, j) in enumerate(ps):
                num[:, i:i + win, j:j + win] += drop[n][:, None, None]
                den[i:i + win, j:j + win] += 1
    return F.avg_pool2d((num / den.clamp(min=1))[None], 16)[0].cpu()


def upsample(maps):
    """[8,h,w] -> [8,224,224], bilinear, as in R2 (coverage is scale invariant)."""
    return F.interpolate(maps[None].float(), size=(224, 224), mode="bilinear", align_corners=False)[0]
