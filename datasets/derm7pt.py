"""Derm7pt Dataset Loader for GroundDerm.

Loads the Derm7pt dataset (Kawahara et al.) and maps 7-point dermoscopic
criteria annotations to the same 8 binary PH2-compatible concept vector
used throughout GroundDerm:

  [TPN, APN, BWV, ISTR, RSTR, RDG, IDG, RS]

Supports two split modes:
  1. Original Derm7pt train/valid/test index files (meta/*.csv)
  2. Patrício et al. CSV splits (images,labels) used in the two-step baseline

Reference:
  Kawahara et al. "Seven-Point Checklist and Skin Lesion Classification
  using Multi-Task Multi-Modal Neural Nets", JBHI 2019.
"""

import os
import numpy as np
import pandas as pd
from pathlib import Path
from typing import List, Optional
from PIL import Image
from torch.utils.data import Dataset


# Map Derm7pt diagnoses to binary: Melanoma (1) vs Non-Melanoma (0)
_MELANOMA_KEYWORDS = ["melanoma"]


def _is_melanoma(diagnosis: str) -> int:
    """Binary classification: any diagnosis containing 'melanoma' → 1."""
    return 1 if any(kw in diagnosis.lower() for kw in _MELANOMA_KEYWORDS) else 0


def _parse_derm7pt_concepts(row: pd.Series) -> np.ndarray:
    """Map Derm7pt 7-column annotations to 8-element PH2-compatible binary vector.

    Mapping:
        pigment_network:  "typical" → TPN=1; "atypical" → APN=1; else both 0
        blue_whitish_veil: "present" → BWV=1; else 0
        streaks:          "irregular" → ISTR=1; "regular" → RSTR=1; else both 0
        dots_and_globules: "irregular" → IDG=1; "regular" → RDG=1; else both 0
        regression_structures: not "absent" → RS=1; else 0
        (pigmentation, vascular_structures have no PH2 equivalent — skipped)

    Returns:
        np.ndarray of shape (8,) with dtype float32.
        Order: [TPN, APN, BWV, ISTR, RSTR, RDG, IDG, RS]
    """
    pn = str(row.get("pigment_network", "absent")).lower().strip()
    bwv = str(row.get("blue_whitish_veil", "absent")).lower().strip()
    st = str(row.get("streaks", "absent")).lower().strip()
    dg = str(row.get("dots_and_globules", "absent")).lower().strip()
    rs = str(row.get("regression_structures", "absent")).lower().strip()

    tpn = 1 if pn == "typical" else 0
    apn = 1 if pn == "atypical" else 0
    bwv_val = 1 if bwv == "present" else 0
    istr = 1 if st == "irregular" else 0
    rstr = 1 if st == "regular" else 0
    rdg = 1 if dg == "regular" else 0
    idg = 1 if dg == "irregular" else 0
    rs_val = 1 if rs != "absent" else 0

    return np.array([tpn, apn, bwv_val, istr, rstr, rdg, idg, rs_val], dtype=np.float32)


def load_fold_ids(csv_path):
    """Load image IDs from a Patrício-format CSV (images,labels).

    Returns:
        List of (image_id, label) tuples.
    """
    df = pd.read_csv(csv_path)
    return list(zip(df["images"].tolist(), df["labels"].tolist()))


class Derm7ptDataset(Dataset):
    """Derm7pt dataset with PH2-compatible interface.

    Returns the same dict structure as PH2Dataset:
        img_id, image, mask, label, concepts, colors, asymmetry,
        clinical_diagnosis, [image_original]
    """

    def __init__(
        self,
        root: str,
        split: str = "test",
        transform=None,
        mask_transform=None,
        image_ids: Optional[List] = None,
        segment_images: bool = False,
        image_type: str = "derm",
    ):
        """
        Args:
            root: Path to derm7pt root (contains meta/ and images/).
            split: "train", "valid", or "test" (used with original index splits).
            transform: torchvision transforms for images.
            mask_transform: Transform for masks (dummy since no GT masks).
            image_ids: List of (image_id, label) tuples from Patrício CSV splits.
                       If provided, overrides split-based loading.
            segment_images: If True, crop lesion area at PIL level (requires masks;
                           Derm7pt has no GT masks so this uses auto-segmentation).
            image_type: "derm" (dermoscopic) or "clinic" (clinical).
        """
        self.root = Path(root)
        self.transform = transform
        self.mask_transform = mask_transform
        self.segment_images = segment_images
        self.image_type = image_type

        # Load metadata
        self.meta_df = pd.read_csv(self.root / "meta" / "meta.csv")
        # Build lookup: lowercase derm filename base → row index
        self.meta_df["_derm_base"] = self.meta_df["derm"].apply(
            lambda x: Path(str(x)).stem.lower() if pd.notna(x) else ""
        )
        self._id_to_idx = {
            row["_derm_base"]: i for i, row in self.meta_df.iterrows()
        }

        if image_ids is not None:
            # Patrício CSV mode: image_ids = [(id, label), ...]
            self.samples = []
            for img_id, label in image_ids:
                meta_idx = self._id_to_idx.get(img_id.lower())
                if meta_idx is not None:
                    row = self.meta_df.iloc[meta_idx]
                    concepts = _parse_derm7pt_concepts(row)
                    self.samples.append((img_id, int(label), concepts, meta_idx))
                else:
                    print(f"Warning: {img_id} not found in meta.csv, skipping.")
        else:
            # Original index split mode
            split_map = {"train": "train", "valid": "valid", "test": "test"}
            idx_csv = self.root / "meta" / f"{split_map[split]}_indexes.csv"
            if not idx_csv.exists():
                raise FileNotFoundError(f"Split index file not found: {idx_csv}")

            indices = pd.read_csv(idx_csv).iloc[:, 0].values - 1  # 1-indexed → 0-indexed
            self.samples = []
            for meta_idx in indices:
                if meta_idx < 0 or meta_idx >= len(self.meta_df):
                    continue
                row = self.meta_df.iloc[meta_idx]
                diagnosis = str(row["diagnosis"]).lower()
                label = _is_melanoma(diagnosis)
                derm_base = row["_derm_base"]
                concepts = _parse_derm7pt_concepts(row)
                self.samples.append((derm_base, label, concepts, meta_idx))

    def __len__(self):
        return len(self.samples)

    def _find_image(self, meta_idx: int) -> Optional[Path]:
        """Find image file from meta.csv derm/clinic column."""
        row = self.meta_df.iloc[meta_idx]
        col = "derm" if self.image_type == "derm" else "clinic"
        rel_path = str(row.get(col, ""))
        if not rel_path or rel_path == "nan":
            return None
        full_path = self.root / "images" / rel_path
        if full_path.exists():
            return full_path
        # Try case-insensitive search in parent dir
        parent = full_path.parent
        if parent.exists():
            for f in parent.iterdir():
                if f.name.lower() == full_path.name.lower():
                    return f
        return None

    def __getitem__(self, idx):
        img_id, label, concepts, meta_idx = self.samples[idx]

        # Load image
        img_path = self._find_image(meta_idx)
        if img_path is None:
            raise FileNotFoundError(f"Image not found for {img_id}")
        image = Image.open(img_path).convert("RGB")

        # Derm7pt has no GT masks — create dummy full-image mask
        mask_pil = Image.new("L", image.size, 255)

        # Optional: segment_images cropping (same as PH2)
        image_original = image
        if self.segment_images:
            mask_resized = mask_pil.resize(image.size, Image.NEAREST)
            mask_arr = np.array(mask_resized)
            ys, xs = np.where(mask_arr > 128)
            if len(ys) > 0:
                y0, y1 = ys.min(), ys.max()
                x0, x1 = xs.min(), xs.max()
                h_pad = int((y1 - y0) * 0.15)
                w_pad = int((x1 - x0) * 0.15)
                H, W = mask_arr.shape
                y0 = max(0, y0 - h_pad)
                y1 = min(H - 1, y1 + h_pad)
                x0 = max(0, x0 - w_pad)
                x1 = min(W - 1, x1 + w_pad)
                image = image.crop((x0, y0, x1 + 1, y1 + 1))

        # Apply transforms
        image_transformed = self.transform(image) if self.transform else image
        image_original_transformed = image_transformed
        if self.segment_images and self.transform is not None:
            image_original_transformed = self.transform(image_original)

        mask = self.mask_transform(mask_pil) if self.mask_transform else mask_pil

        result = {
            "img_id": img_id,
            "img_path": str(img_path),
            "image": image_transformed,
            "mask": mask,
            "label": label,
            "concepts": concepts,
            "colors": np.zeros(6, dtype=np.float32),  # Derm7pt has no color annotation
            "asymmetry": 0,
            "clinical_diagnosis": label,
        }

        if self.segment_images:
            result["image_original"] = image_original_transformed

        return result
