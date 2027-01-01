"""Concept Reliability Estimator — NOVEL component of GroundDerm.

Measures how well each concept's grounding heatmap overlaps with the lesion region.
Dermoscopic concepts are properties of the lesion itself — if the VLM's attention
for a concept falls outside the lesion, the prediction is likely spurious.

Reliability score:
    r_k = coverage(H_k, M) × sigmoid(score_k)

where coverage measures the fraction of heatmap energy inside the lesion:
    coverage(H, M) = sum(H * M) / sum(H)

This is softer than IoU — a diffuse heatmap that still mostly attends inside
the lesion gets a decent score, which is appropriate for ViT-based grounding.

Categories:
    reliable:   r_k >= ρ
    uncertain:  ρ/2 <= r_k < ρ
    unreliable: r_k < ρ/2
"""

import torch
import torch.nn.functional as F
from typing import Dict, Tuple, List


class ConceptReliabilityEstimator:
    """Estimates reliability of VLM concept predictions using visual grounding."""

    def __init__(self, tau: float = 0.5, rho: float = 0.3, min_concepts: int = 3):
        """
        Args:
            tau: Binarization threshold for grounding heatmaps.
            rho: Reliability threshold. r >= rho → reliable.
            min_concepts: Minimum number of predicted-present concepts to pass
                          to the LLM (promoted to UNCERTAIN if needed).
        """
        self.tau = tau
        self.rho = rho
        self.min_concepts = min_concepts

    def compute_iou(self, pred_mask: torch.Tensor, gt_mask: torch.Tensor) -> float:
        """Compute IoU between two binary masks.

        Args:
            pred_mask: Binarized heatmap [H, W] or [1, H, W].
            gt_mask: Lesion segmentation mask [H, W] or [1, H, W].

        Returns:
            IoU score in [0, 1].
        """
        pred = pred_mask.flatten().float()
        gt = gt_mask.flatten().float()

        intersection = (pred * gt).sum()
        union = pred.sum() + gt.sum() - intersection

        if union < 1e-8:
            return 0.0

        return (intersection / union).item()

    def lesion_coverage(self, heatmap: torch.Tensor, mask: torch.Tensor) -> float:
        """Fraction of heatmap energy that falls inside the lesion.

        Unlike IoU (which requires tight spatial alignment), this only asks:
        "Is the model looking inside the lesion?" — appropriate for ViT-based
        grounding maps which tend to be spatially diffuse.

        Args:
            heatmap: Continuous heatmap [1, H, W] (values in [0, 1]).
            mask: Binary lesion mask [1, H, W].

        Returns:
            Coverage score in [0, 1].
        """
        hm = heatmap.flatten().float()
        m = mask.flatten().float()
        energy_total = hm.sum()
        if energy_total < 1e-8:
            return 0.0
        return (hm * m).sum().item() / energy_total.item()

    def compute_reliability(
        self,
        heatmaps: Dict[str, torch.Tensor],
        scores: Dict[str, float],
        lesion_mask: torch.Tensor,
    ) -> Dict[str, Tuple[float, str]]:
        """Compute reliability scores for all concepts.

        Args:
            heatmaps: Dict mapping concept_name → heatmap tensor [1, H, W].
            scores: Dict mapping concept_name → cosine similarity score.
            lesion_mask: Binary lesion mask [1, H, W] or [H, W].

        Returns:
            Dict mapping concept_name → (reliability_score, category)
            where category ∈ {'reliable', 'uncertain', 'unreliable'}.
        """
        if lesion_mask.dim() == 2:
            lesion_mask = lesion_mask.unsqueeze(0)

        results = {}
        for concept_name in heatmaps:
            heatmap = heatmaps[concept_name]
            score = scores[concept_name]

            # Ensure matching sizes
            if heatmap.shape[-2:] != lesion_mask.shape[-2:]:
                heatmap = F.interpolate(
                    heatmap.unsqueeze(0),
                    size=lesion_mask.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                ).squeeze(0)

            # Lesion coverage (soft metric, replaces strict IoU)
            coverage = self.lesion_coverage(heatmap, lesion_mask)

            # Reliability: coverage × sigmoid(similarity_score)
            reliability = coverage * torch.sigmoid(torch.tensor(score)).item()

            # Categorize
            if reliability >= self.rho:
                category = "reliable"
            elif reliability >= self.rho / 2:
                category = "uncertain"
            else:
                category = "unreliable"

            results[concept_name] = (reliability, category)

        return results

    def filter_concepts(
        self,
        concept_predictions: Dict[str, bool],
        reliability_results: Dict[str, Tuple[float, str]],
    ) -> Dict[str, Tuple[bool, str, float]]:
        """Filter concept predictions based on reliability.

        Ensures at least min_concepts predicted-present concepts reach the LLM.
        If fewer than min_concepts are reliable/uncertain, the top-scoring
        unreliable concepts are promoted to 'uncertain'.

        Args:
            concept_predictions: Dict mapping concept → True/False (predicted presence).
            reliability_results: Output of compute_reliability().

        Returns:
            Dict mapping concept → (final_prediction, category, reliability_score).
        """
        filtered = {}
        for concept in concept_predictions:
            pred = concept_predictions[concept]
            if concept in reliability_results:
                r_score, category = reliability_results[concept]
            else:
                r_score, category = 0.0, "unreliable"

            # Only suppress positive predictions that are unreliable
            if pred and category == "unreliable":
                final_pred = False
            else:
                final_pred = pred

            filtered[concept] = (final_pred, category, r_score)

        # Guarantee minimum concepts reach the LLM
        passed = [c for c, (pred, cat, _) in filtered.items() if pred]
        if len(passed) < self.min_concepts:
            # Collect suppressed concepts (predicted present but unreliable)
            suppressed = [
                (c, r_score)
                for c, (pred, cat, r_score) in filtered.items()
                if not pred and concept_predictions.get(c, False)
            ]
            # Sort by reliability score descending — promote the best ones
            suppressed.sort(key=lambda x: x[1], reverse=True)

            needed = self.min_concepts - len(passed)
            for c, r_score in suppressed[:needed]:
                filtered[c] = (True, "uncertain", r_score)

        return filtered
