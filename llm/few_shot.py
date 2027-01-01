"""Few-shot retrieval module for in-context learning (ICL).

Retrieves the K most similar training examples to the query image
using precomputed VLM features, following Paper C's Eq. 2.
"""

import numpy as np
import torch
from typing import List, Tuple, Dict, Optional
from pathlib import Path


class FewShotRetriever:
    """Retrieval-based in-context learning example selector."""

    def __init__(self, num_shots: int = 1):
        """
        Args:
            num_shots: Number of demonstration examples to retrieve.
        """
        self.num_shots = num_shots
        self.train_features = {}   # img_id → feature vector
        self.train_labels = {}     # img_id → class label
        self.train_concepts = {}   # img_id → concept vector

    def build_index(
        self,
        dataset,
        vlm_predictor,
        concept_texts: List[str],
    ):
        """Precompute VLM features for all training images.

        The index is rebuilt from scratch on every call. In k-fold CV the same
        pipeline object serves every fold; before R2 this method only added
        entries, so from fold 2 on the index still held earlier folds' training
        images, which include the current test images (cross-fold leakage).

        Args:
            dataset: A PH2Dataset (train split).
            vlm_predictor: VLMConceptPredictor instance.
            concept_texts: List of concept text prompts.
        """
        self.train_features = {}
        self.train_labels = {}
        self.train_concepts = {}
        for i in range(len(dataset)):
            sample = dataset[i]
            img_id = sample["img_id"]

            image = sample["image"]
            if isinstance(image, torch.Tensor):
                if image.dim() == 3:
                    image = image.unsqueeze(0)
            else:
                continue

            # Encode image
            features = vlm_predictor.encode_image(image)
            self.train_features[img_id] = features.cpu().numpy().flatten()
            self.train_labels[img_id] = sample["label"]
            self.train_concepts[img_id] = sample["concepts"]

    def retrieve(
        self,
        query_feature: np.ndarray,
        exclude_ids: Optional[List[str]] = None,
    ) -> List[Tuple[str, int, np.ndarray]]:
        """Retrieve the K most similar training examples.

        Args:
            query_feature: Feature vector of the query image [D].
            exclude_ids: Image IDs to exclude from retrieval.

        Returns:
            List of (img_id, label, concept_vector) tuples sorted by similarity.
        """
        exclude = set(exclude_ids) if exclude_ids else set()

        # Compute cosine similarities
        similarities = []
        for img_id, feat in self.train_features.items():
            if img_id in exclude:
                continue
            sim = np.dot(query_feature, feat) / (
                np.linalg.norm(query_feature) * np.linalg.norm(feat) + 1e-8
            )
            similarities.append((img_id, sim))

        # Sort by similarity (descending)
        similarities.sort(key=lambda x: x[1], reverse=True)

        results = []
        for img_id, sim in similarities[: self.num_shots]:
            results.append((
                img_id,
                self.train_labels[img_id],
                self.train_concepts[img_id],
            ))

        return results

    def save_index(self, path: str):
        """Save precomputed features to disk."""
        np.savez(
            path,
            features=dict(self.train_features),
            labels=dict(self.train_labels),
            concepts=dict(self.train_concepts),
        )

    def load_index(self, path: str):
        """Load precomputed features from disk."""
        data = np.load(path, allow_pickle=True)
        self.train_features = data["features"].item()
        self.train_labels = data["labels"].item()
        self.train_concepts = data["concepts"].item()
