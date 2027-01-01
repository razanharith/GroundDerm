"""PH2 Dataset loader for GroundDerm.

PH2 dataset layout:
  root/
    train/          -> IMDxxx.jpg
    valid/          -> IMDxxx.jpg
    test/           -> IMDxxx.jpg
    train_lab/      -> IMDxxx_segmentation.png
    valid_lab/      -> IMDxxx_segmentation.png
    test_lab/       -> IMDxxx_segmentation.png
    PH2_dataset.txt -> annotations (concepts, diagnosis, colors)
    PH2_dataset.xlsx -> (optional) richer annotations with histological diagnosis

Supports 5-fold cross-validation via split CSV files (from Patrício et al.):
  data/splits/PH2_train_split_{0-4}.csv
  data/splits/PH2_test_split_{0-4}.csv
"""

import csv
import os
import re
import numpy as np
from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset

from .concepts import parse_ph2_concepts, PH2_COLORS


def load_fold_ids(split_csv_path):
    """Load image IDs from a fold split CSV file.

    CSV format (from Patrício et al.):
        images,labels
        IMD009,0
        IMD058,1
        ...

    Args:
        split_csv_path: Path to the split CSV file.

    Returns:
        List of image ID strings.
    """
    ids = []
    with open(split_csv_path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            ids.append(row["images"])
    return ids


def parse_ph2_colors(color_str):
    """Parse PH2 color codes into a 6-element binary vector.

    Color codes: 1=white, 2=red, 3=light-brown, 4=dark-brown, 5=blue-gray, 6=black.

    Args:
        color_str: Space-separated color code string, e.g. "1  3  4".

    Returns:
        List of 6 binary values [white, red, light-brown, dark-brown, blue-gray, black].
    """
    vector = [0] * 6
    for token in color_str.split():
        token = token.strip()
        if token.isdigit():
            idx = int(token) - 1  # 1-indexed → 0-indexed
            if 0 <= idx < 6:
                vector[idx] = 1
    return vector


class PH2Dataset(Dataset):
    """PH2 dataset with images, segmentation masks, concept annotations and labels."""

    def __init__(self, root, split="train", transform=None, mask_transform=None,
                 image_ids=None, segment_images=False):
        """
        Args:
            root: Path to PH2 dataset root directory.
            split: One of 'train', 'valid', 'test'.
            transform: Torchvision transform for images.
            mask_transform: Transform for segmentation masks.
            image_ids: Optional list of image IDs to load (for k-fold CV).
                       When provided, images are searched across all split dirs.
            segment_images: If True, apply lesion mask to raw PIL image before
                            transforms — background pixels become black (0,0,0).
                            The original (unmasked) image is also returned as
                            'image_original' for grounding heatmaps.
        """
        self.root = Path(root)
        self.split = split
        self.transform = transform
        self.mask_transform = mask_transform
        self.segment_images = segment_images

        # Parse annotation file
        self.annotations = self._parse_annotations()

        if image_ids is not None:
            # K-fold mode: use provided image IDs, search all directories
            self._all_img_dirs = [self.root / d for d in ["train", "valid", "test"]]
            self._all_mask_dirs = [self.root / d for d in ["train_lab", "valid_lab", "test_lab"]]
            self.img_dir = None
            self.mask_dir = None
            self.image_ids = image_ids
        else:
            # Standard mode: load from a specific split directory
            self.img_dir = self.root / split
            self.mask_dir = self.root / f"{split}_lab"
            self._all_img_dirs = [self.img_dir]
            self._all_mask_dirs = [self.mask_dir]
            self.image_ids = sorted([
                Path(f).stem for f in os.listdir(self.img_dir)
                if f.endswith(".jpg") or f.endswith(".png")
            ])

        # Filter annotations to only matching images
        self.samples = []
        for img_id in self.image_ids:
            if img_id in self.annotations:
                self.samples.append((img_id, self.annotations[img_id]))
            else:
                print(f"Warning: {img_id} not found in annotations, skipping.")

    def _parse_annotations(self):
        """Parse PH2_dataset.txt into a dict: img_id → {label, concepts, ...}."""
        ann_file = self.root / "PH2_dataset.txt"
        annotations = {}

        with open(ann_file, "r") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("||   Name") or line.startswith("Legends"):
                    continue
                if not line.startswith("||"):
                    continue

                # PH2 format uses || as major delimiters:
                # || Name || Histological || ClinicalDiag || Asym | PigNet | Dots | Streaks | Regr | BWV || Colors ||
                sections = line.split("||")
                # Remove empty leading/trailing sections
                sections = [s.strip() for s in sections]

                # We need at least: empty, Name, Histological, ClinicalDiag, ConceptBlock, Colors, empty
                if len(sections) < 6:
                    continue

                img_id = sections[1].strip()
                if not img_id or img_id.startswith("Name"):
                    continue

                # sections[2] = Histological (often empty)
                # sections[3] = Clinical Diagnosis
                try:
                    clinical_diag = int(sections[3].strip())
                except (ValueError, IndexError):
                    continue

                # sections[4] = concept block: "Asym | PigNet | Dots | Streaks | Regr | BWV"
                concept_fields = [f.strip() for f in sections[4].split("|")]
                if len(concept_fields) < 6:
                    continue

                # Binary label: 0,1 → Nevus (0), 2 → Melanoma (1)
                label = 0 if clinical_diag < 2 else 1

                row = {
                    "pigment_network": concept_fields[1],
                    "dots_globules": concept_fields[2],
                    "streaks": concept_fields[3],
                    "regression_areas": concept_fields[4],
                    "blue_whitish_veil": concept_fields[5],
                }

                concepts = parse_ph2_concepts(row)

                asymmetry_str = concept_fields[0].strip()
                asymmetry = int(asymmetry_str) if asymmetry_str.isdigit() else 0

                # Parse color codes (section 5): space-separated integers 1-6
                color_str = sections[5].strip() if len(sections) > 5 else ""
                color_vector = parse_ph2_colors(color_str)

                annotations[img_id] = {
                    "label": label,
                    "clinical_diagnosis": clinical_diag,
                    "concepts": np.array(concepts, dtype=np.float32),
                    "asymmetry": asymmetry,
                    "colors": np.array(color_vector, dtype=np.float32),
                }

        return annotations

    def _find_image(self, img_id):
        """Find image file across all available directories."""
        for d in self._all_img_dirs:
            for ext in [".jpg", ".png"]:
                p = d / f"{img_id}{ext}"
                if p.exists():
                    return p
        return None

    def _find_mask(self, img_id):
        """Find segmentation mask file across all available directories."""
        for d in self._all_mask_dirs:
            for suffix in ["_segmentation.png", "_lesion.png"]:
                p = d / f"{img_id}{suffix}"
                if p.exists():
                    return p
        return None

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_id, ann = self.samples[idx]

        # Load image (search across directories for k-fold support)
        img_path = self._find_image(img_id)
        if img_path is None:
            raise FileNotFoundError(f"Image {img_id} not found in any split directory")
        image = Image.open(img_path).convert("RGB")

        # Load segmentation mask
        mask_path = self._find_mask(img_id)
        if mask_path is not None:
            mask_pil = Image.open(mask_path).convert("L")  # Grayscale
        else:
            # Create empty mask if not available
            mask_pil = Image.new("L", image.size, 0)

        # Crop lesion area from mask BEFORE VLM transforms.
        # Uses the segmentation mask bounding box + 15% padding to extract just the
        # lesion region. The VLM then sees only the lesion (resized to 224×224).
        # The original full image is kept for grounding heatmaps (coordinate alignment).
        image_original = image  # keep reference to full image
        if self.segment_images:
            mask_resized = mask_pil.resize(image.size, Image.NEAREST)
            mask_arr = np.array(mask_resized)  # (H, W) uint8 [0-255]
            ys, xs = np.where(mask_arr > 128)
            if len(ys) > 0:
                y0, y1 = ys.min(), ys.max()
                x0, x1 = xs.min(), xs.max()
                # 15% padding around the lesion bounding box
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
            # Also transform the original (full) image for grounding
            image_original_transformed = self.transform(image_original)

        mask = self.mask_transform(mask_pil) if self.mask_transform else mask_pil

        result = {
            "img_id": img_id,
            "img_path": str(img_path),
            "image": image_transformed,
            "mask": mask,
            "label": ann["label"],
            "concepts": ann["concepts"],
            "colors": ann["colors"],
            "asymmetry": ann["asymmetry"],
            "clinical_diagnosis": ann["clinical_diagnosis"],
        }
        # When cropping, provide original full image for grounding heatmaps
        if self.segment_images:
            result["image_original"] = image_original_transformed

        return result
