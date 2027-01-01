"""Run the encoder once per image and cache everything later analyses need.

    python -m r3.vision --dataset ph2 --encoder biomedclip [--extra gscore|occ] [--limit N]

Writes cache_r3/vision_<dataset>_<encoder>.npz. --extra writes only gScoreCAM or
only occlusion maps, to a separate file, because they are far slower. Nothing here uses labels or concept annotations.
"""
import argparse
import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from datasets.derm7pt import Derm7ptDataset
from datasets.derm7pt import load_fold_ids as d7_ids
from datasets.ph2 import PH2Dataset
from datasets.ph2 import load_fold_ids as ph2_ids
from models.segmentation import LesionSegmenter
from r3.encoders import MEAN, STD, Encoder
from r3.scoring import ConceptHead, gradcams, gscorecam, occlusion

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("GROUNDDERM_DATA", ROOT / "data" / "images"))   # holds PH2/ and derm7pt/
CACHE = ROOT / "cache_r3"
DX_TEXT = ["this is dermoscopy of melanoma", "this is dermoscopy of a benign nevus"]


def samples(dataset):
    """Union of the 5 test folds: (id, fold, label, concepts[8], image path, mask path)."""
    out = []
    for k in range(5):
        f = ROOT / "data" / "splits" / f"{'PH2' if dataset == 'ph2' else 'derm7pt'}_test_split_{k}.csv"
        if dataset == "ph2":
            ds = PH2Dataset(DATA / "PH2", image_ids=ph2_ids(f))
            for iid, a in ds.samples:
                out.append((iid, k, int(a["label"]), a["concepts"], ds._find_image(iid), ds._find_mask(iid)))
        else:
            ds = Derm7ptDataset(DATA / "derm7pt", image_ids=d7_ids(f))
            for iid, y, c, mi in ds.samples:
                out.append((iid, k, int(y), c, ds._find_image(mi), None))
    assert len({s[0] for s in out}) == len(out) == {"ph2": 200, "derm7pt": 1011}[dataset]
    return out


def to_frame(mask):
    """PIL mask -> binary 224 frame matching the image geometry (nearest neighbour)."""
    from torchvision import transforms as T
    m = T.CenterCrop(224)(T.Resize(224, interpolation=T.InterpolationMode.NEAREST)(mask))
    return (np.array(m) > 127).astype(np.uint8)


def crop_box(mask, size, pad=0.15):
    """The R2 Stage 1 crop: mask bounding box plus 15% on each side."""
    a = np.array(mask.resize(size, Image.NEAREST))
    ys, xs = np.where(a > 128)
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    hp, wp = int((y1 - y0) * pad), int((x1 - x0) * pad)
    H, W = a.shape
    return max(0, x0 - wp), max(0, y0 - hp), min(W - 1, x1 + wp) + 1, min(H - 1, y1 + hp) + 1


def interventions(rgb, mask):
    """Four edited images: lesion or background replaced, by skin-mean fill or blur.
    The lesion mask is dilated by 5 px so that no border remains visible."""
    m = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))).astype(bool)
    a = rgb.permute(1, 2, 0).cpu().numpy().astype(np.float32)
    skin = a[~m].mean(0) if (~m).sum() >= 50 else a.reshape(-1, 3).mean(0)
    blur = cv2.GaussianBlur(a, (0, 0), 25)
    outs = []
    for fill in (np.broadcast_to(skin, a.shape), blur):
        outs += [np.where(m[..., None], fill, a), np.where(m[..., None], a, fill)]
    x = torch.from_numpy(np.stack(outs).astype(np.float32)).permute(0, 3, 1, 2)
    return x.to(rgb.device), torch.tensor(skin, device=rgb.device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["ph2", "derm7pt"])
    ap.add_argument("--encoder", default="biomedclip")
    ap.add_argument("--extra", choices=["gscore", "occ"], help="only compute these maps")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--device", default="mps")
    a = ap.parse_args()
    enc = Encoder(a.encoder, a.device)
    head = ConceptHead(enc)
    dx = enc.text(DX_TEXT)
    seg = LesionSegmenter(use_gt_masks=False, method="otsu", norm_mean=MEAN, norm_std=STD)
    m0, s0 = torch.tensor(MEAN).view(3, 1, 1), torch.tensor(STD).view(3, 1, 1)
    S = samples(a.dataset)[:a.limit]
    R, t0 = {}, time.time()

    def put(k, v):
        R.setdefault(k, []).append(np.asarray(v.detach().cpu() if torch.is_tensor(v) else v))

    for n, (iid, fold, y, con, ip, mp) in enumerate(S):
        pil = Image.open(ip).convert("RGB")
        rgb = enc.to_rgb(pil)
        put("id", iid); put("fold", fold); put("label", y); put("concepts", np.asarray(con, np.int8))
        otsu = seg.get_mask(image=((rgb - m0) / s0)[None])[0, 0].numpy().astype(np.uint8)
        put("mask_otsu", np.packbits(otsu))
        gt = None
        if mp is not None:
            mpil = Image.open(mp).convert("L")
            gt = to_frame(mpil)
            put("mask_gt", np.packbits(gt))
        rgb = rgb.to(a.device)
        x = enc.normalize(rgb[None])
        if a.extra == "gscore":
            put("map_gscore", gscorecam(enc, head, x).float())
        elif a.extra == "occ":
            _, skin = interventions(rgb, gt if gt is not None else otsu)
            put("map_occ", occlusion(enc, head, rgb, skin).float())
        if a.extra:
            if (n + 1) % 50 == 0 or n + 1 == len(S):
                print(f"{n + 1}/{len(S)}  {(time.time() - t0) / (n + 1):.2f} s/image", flush=True)
            continue
        d, c, md, mc = gradcams(enc, head, x)
        put("d_full", d); put("cos_full", c)
        put("cam_dec_full", md.float()); put("cam_cos_full", mc.float())
        with torch.no_grad():
            z = enc.image(x)
        put("z_full", z[0]); put("dx_full", (z @ dx.T)[0])
        if gt is not None:                      # R2 Stage 1 frame
            box = crop_box(mpil, pil.size)
            xc = enc.normalize(enc.to_rgb(pil.crop(box)).to(a.device)[None])
            d2, c2, md2, _ = gradcams(enc, head, xc)
            put("d_crop", d2); put("cos_crop", c2); put("cam_dec_crop", md2.float())
            put("mask_gt_crop", np.packbits(to_frame(mpil.resize(pil.size, Image.NEAREST).crop(box))))
            with torch.no_grad():
                put("z_crop", enc.image(xc)[0])
        for tag, m in (("gt", gt), ("otsu", otsu)):
            if m is None:
                continue
            X, skin = interventions(rgb, m)
            with torch.no_grad():               # order: lesion-mean, bg-mean, lesion-blur, bg-blur
                put(f"d_edit_{tag}", head.logits(enc.image(enc.normalize(X))))
        if (n + 1) % 50 == 0 or n + 1 == len(S):
            print(f"{n + 1}/{len(S)}  {(time.time() - t0) / (n + 1):.2f} s/image", flush=True)
    CACHE.mkdir(exist_ok=True)
    out = CACHE / f"vision_{a.dataset}_{a.encoder}{f'_{a.extra}' if a.extra else ''}{f'_limit{a.limit}' if a.limit else ''}.npz"
    np.savez_compressed(out, temperature=enc.temperature, **{k: np.stack(v) for k, v in R.items()})
    print("wrote", out)


if __name__ == "__main__":
    main()
