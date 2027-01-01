"""Lesion segmentation module for GroundDerm.

Provides lesion masks from one of two sources, neither of which is trained:
1. "gt":   expert segmentation masks (PH2).
2. "otsu": training-free Otsu thresholding (datasets without masks, e.g. Derm7pt).

R1 also carried a torchvision DeepLabV3 path (COCO/VOC weights, never trained on
dermoscopy). It was never used for any reported result and has been removed.
"""

import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
from torchvision import transforms


class LesionSegmenter:
    """Wrapper for lesion segmentation: expert (GT) masks or training-free Otsu."""

    # OpenAI-CLIP / BiomedCLIP image normalization (used to un-normalize tensors
    # back to RGB for the training-free Otsu segmenter).
    CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
    CLIP_STD = (0.26862954, 0.26130258, 0.27577711)

    def __init__(self, use_gt_masks: bool = True, device: str = "cpu",
                 method: str = None, norm_mean=None, norm_std=None):
        """
        Args:
            use_gt_masks: If True, expect GT masks passed directly.
            device: Torch device.
            method: Segmentation source, one of {"gt", "otsu"}. If None,
                    it is inferred: use_gt_masks=True -> "gt", else "otsu".
                    "otsu" is a training-free unsupervised lesion segmenter used for
                    datasets without GT masks (e.g. Derm7pt), so spatial verification
                    still operates instead of coverage collapsing to 1.0.
            norm_mean/norm_std: normalization used by the VLM transform, needed to
                    un-normalize tensors for Otsu. Defaults to CLIP constants.
        """
        self.use_gt_masks = use_gt_masks
        self.device = torch.device(device)
        self.model = None
        self.method = method or ("gt" if use_gt_masks else "otsu")
        self.norm_mean = norm_mean or self.CLIP_MEAN
        self.norm_std = norm_std or self.CLIP_STD

        if self.method not in ("gt", "otsu"):
            raise ValueError(f"Unknown segmentation method: {self.method} (use 'gt' or 'otsu')")

    def get_mask(
        self,
        image: torch.Tensor = None,
        gt_mask: torch.Tensor = None,
        target_size: int = 224,
    ) -> torch.Tensor:
        """Get a binary lesion mask.

        Args:
            image: Original image tensor [B, 3, H, W] (used if use_gt_masks=False).
            gt_mask: Ground-truth mask tensor [B, 1, H, W] or [B, H, W].
            target_size: Resize mask to this square size.

        Returns:
            Binary mask [B, 1, target_size, target_size] with values in {0, 1}.
        """
        if self.method == "gt":
            if gt_mask is None:
                raise ValueError("method='gt' requires a gt_mask.")
            return self._process_gt_mask(gt_mask, target_size)
        elif self.method == "otsu":
            return self._predict_mask_otsu(image, target_size)
        else:
            raise ValueError(f"Unknown segmentation method: {self.method}")

    def _process_gt_mask(self, mask: torch.Tensor, target_size: int) -> torch.Tensor:
        """Process ground-truth mask: resize and binarize."""
        if mask.dim() == 2:
            mask = mask.unsqueeze(0).unsqueeze(0)
        elif mask.dim() == 3:
            mask = mask.unsqueeze(1)

        mask = mask.float()
        mask = F.interpolate(
            mask, size=(target_size, target_size), mode="nearest"
        )

        # Binarize (threshold at 128 for 0-255 masks, or 0.5 for 0-1 masks)
        threshold = 0.5 if mask.max() <= 1.0 else 128.0
        mask = (mask > threshold).float()

        return mask

    @torch.no_grad()
    def _predict_mask_otsu(self, image: torch.Tensor, target_size: int) -> torch.Tensor:
        """Training-free unsupervised lesion mask via Otsu thresholding.

        Dermoscopic lesions are typically darker than the surrounding skin. We
        un-normalize the VLM tensor to RGB, take the luminance, apply Otsu on the
        inverted image (lesion -> foreground), suppress the dark dermatoscope
        vignette at the border, clean up with morphology, and keep the largest
        connected component with a mild central bias. Falls back to a central
        ellipse when the result is degenerate (near-empty or near-full). Fully
        training-free, so it is consistent with the pipeline's design and gives a
        real per-concept coverage signal instead of an all-ones mask.
        """
        import cv2
        if image.dim() == 3:
            image = image.unsqueeze(0)
        img = image[0].detach().float().cpu()
        mean = torch.tensor(self.norm_mean).view(3, 1, 1)
        std = torch.tensor(self.norm_std).view(3, 1, 1)
        rgb = (img * std + mean).clamp(0, 1)
        arr = (rgb.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        H, W = gray.shape

        # Otsu with inversion: darker lesion becomes foreground (255).
        _, thr = cv2.threshold(gray, 0, 255,
                               cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        # Suppress the circular dermatoscope vignette / dark border ring.
        b = max(2, int(0.06 * min(H, W)))
        thr[:b, :] = 0; thr[-b:, :] = 0; thr[:, :b] = 0; thr[:, -b:] = 0

        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        thr = cv2.morphologyEx(thr, cv2.MORPH_OPEN, k)
        thr = cv2.morphologyEx(thr, cv2.MORPH_CLOSE, k)

        n, lab, stats, cent = cv2.connectedComponentsWithStats(
            (thr > 0).astype(np.uint8), connectivity=8)
        cx, cy = W / 2.0, H / 2.0
        diag = (W ** 2 + H ** 2) ** 0.5
        best, best_score = None, -1.0
        for i in range(1, n):
            area = stats[i, cv2.CC_STAT_AREA]
            ccx, ccy = cent[i]
            dist = (((ccx - cx) ** 2 + (ccy - cy) ** 2) ** 0.5) / diag
            score = area * (1.0 - 0.5 * dist)  # prefer large and central
            if score > best_score:
                best_score, best = score, i

        mask = np.zeros((H, W), np.uint8)
        if best is not None:
            mask[lab == best] = 1

        cov = float(mask.mean())
        if cov < 0.02 or cov > 0.95:
            mask = np.zeros((H, W), np.uint8)
            cv2.ellipse(mask, (int(cx), int(cy)),
                        (int(W * 0.35), int(H * 0.35)), 0, 0, 360, 1, -1)

        m = torch.from_numpy(mask).float().unsqueeze(0).unsqueeze(0)
        m = F.interpolate(m, size=(target_size, target_size), mode="nearest")
        # Match the GT-mask path, which returns a CPU tensor; the reliability stage
        # reconciles device with the heatmaps the same way it does for PH2.
        return m
