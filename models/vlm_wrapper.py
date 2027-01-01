"""VLM wrapper for concept scoring.

Supports: CLIP, BiomedCLIP, and OpenCLIP-based models.
Computes cosine similarity between image and concept text embeddings.
"""

import math
import torch
import torch.nn.functional as F
from typing import List, Tuple, Dict, Optional

# Temperature for contrastive softmax scoring.
# Baseline (Patrício et al. CSBJ 2025) uses 1/exp(4.5944) ≈ 0.0101,
# which produces a peaked distribution for strong concept discrimination.
DEFAULT_TEMPERATURE = 1.0 / math.exp(4.5944)  # ≈ 0.0101


class VLMConceptPredictor:
    """Wraps a CLIP-family VLM for concept-based scoring."""

    def __init__(self, model_name: str = "biomedclip", device: str = "cpu",
                 temperature: float = None):
        """
        Args:
            model_name: One of 'clip', 'biomedclip'.
            device: Torch device string.
            temperature: Softmax temperature for contrastive scoring.
                         Default: ~0.01 (from baseline paper).
        """
        self.model_name = model_name
        self.device = torch.device(device)
        self.temperature = temperature if temperature is not None else DEFAULT_TEMPERATURE
        self.model = None
        self.processor = None
        self.tokenizer = None
        self._load_model()

    def _load_model(self):
        """Load the specified VLM."""
        if self.model_name == "clip":
            self._load_clip()
        elif self.model_name == "biomedclip":
            self._load_biomedclip()
        else:
            raise ValueError(f"Unknown VLM: {self.model_name}. Use 'clip' or 'biomedclip'.")

    def _load_clip(self):
        """Load OpenAI CLIP."""
        import open_clip
        self.model, _, self.processor = open_clip.create_model_and_transforms(
            "ViT-B-16", pretrained="openai"
        )
        self.tokenizer = open_clip.get_tokenizer("ViT-B-16")
        self.model = self.model.to(self.device).eval()

    def _load_biomedclip(self):
        """Load BiomedCLIP (Microsoft's biomedical CLIP)."""
        import open_clip
        self.model, _, self.processor = open_clip.create_model_and_transforms(
            "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
        )
        self.tokenizer = open_clip.get_tokenizer(
            "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
        )
        self.model = self.model.to(self.device).eval()

    @torch.no_grad()
    def encode_image(self, image: torch.Tensor) -> torch.Tensor:
        """Encode image(s) to normalized feature vector(s).

        Args:
            image: Preprocessed image tensor [B, 3, H, W] or [3, H, W].

        Returns:
            Normalized image features [B, D].
        """
        if image.dim() == 3:
            image = image.unsqueeze(0)
        image = image.to(self.device)
        features = self.model.encode_image(image)
        return F.normalize(features, dim=-1)

    @torch.no_grad()
    def encode_text(self, texts: List[str]) -> torch.Tensor:
        """Encode text(s) to normalized feature vector(s).

        Args:
            texts: List of text strings.

        Returns:
            Normalized text features [N, D].
        """
        tokens = self.tokenizer(texts).to(self.device)
        features = self.model.encode_text(tokens)
        return F.normalize(features, dim=-1)

    @torch.no_grad()
    def predict_concepts(
        self,
        image: torch.Tensor,
        concept_texts: List[str],
        reference_dict: Optional[Dict[str, List[str]]] = None,
        threshold: float = 0.5,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Predict concept presence via cosine similarity (single template per concept).

        For each concept, computes softmax over [concept, ref1, ref2, ...].
        The concept score is the softmax probability for the target concept.

        Args:
            image: Preprocessed image tensor [B, 3, H, W] or [3, H, W].
            concept_texts: List of concept text prompts.
            reference_dict: Optional dict mapping concept → list of negative reference texts.
            threshold: Binarization threshold for concept presence.

        Returns:
            raw_scores: Cosine similarity scores [B, num_concepts].
            binary_preds: Binary concept predictions [B, num_concepts].
        """
        image_features = self.encode_image(image)  # [B, D]

        all_scores = []
        for concept in concept_texts:
            if reference_dict and concept in reference_dict:
                ref_texts = reference_dict[concept]
                all_texts = [concept] + [
                    t + " pattern presented in image" if "pattern" not in t else t
                    for t in ref_texts
                ]
                text_features = self.encode_text(all_texts)  # [N, D]
                sim = image_features @ text_features.T  # [B, N]
                probs = F.softmax(sim / self.temperature, dim=-1)
                score = probs[:, 0]
            else:
                text_features = self.encode_text([concept])  # [1, D]
                score = (image_features @ text_features.T).squeeze(-1)  # [B]

            all_scores.append(score)

        raw_scores = torch.stack(all_scores, dim=-1)  # [B, num_concepts]
        binary_preds = (raw_scores >= threshold).float()

        return raw_scores, binary_preds

    @torch.no_grad()
    def predict_concepts_multi_variant(
        self,
        image: torch.Tensor,
        concept_variants: Dict[str, List[str]],
        reference_dict: Optional[Dict[str, List[str]]] = None,
        threshold: float = 0.5,
        aggregation: str = "mean",
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Predict concept presence using multiple template variants per concept.

        Follows GPT-CBM's multi-description approach: score each variant and
        aggregate for more robust predictions.

        Args:
            image: Preprocessed image tensor [B, 3, H, W] or [3, H, W].
            concept_variants: Dict mapping concept_name → list of template variants.
            reference_dict: Optional dict mapping concept → list of negative reference texts.
            threshold: Binarization threshold for concept presence.
            aggregation: How to combine variant scores ('mean', 'max').

        Returns:
            raw_scores: Aggregated scores [B, num_concepts].
            binary_preds: Binary concept predictions [B, num_concepts].
        """
        image_features = self.encode_image(image)  # [B, D]
        concept_names = list(concept_variants.keys())

        all_concept_scores = []
        for concept_name in concept_names:
            variants = concept_variants[concept_name]
            if isinstance(variants, str):
                variants = [variants]

            variant_scores = []
            for variant_text in variants:
                if reference_dict and concept_name in reference_dict:
                    ref_texts = reference_dict[concept_name]
                    all_texts = [variant_text] + [
                        t + " pattern presented in image" if "pattern" not in t else t
                        for t in ref_texts
                    ]
                    text_features = self.encode_text(all_texts)  # [N, D]
                    sim = image_features @ text_features.T  # [B, N]
                    probs = F.softmax(sim / self.temperature, dim=-1)
                    score = probs[:, 0]  # [B]
                else:
                    text_features = self.encode_text([variant_text])  # [1, D]
                    score = (image_features @ text_features.T).squeeze(-1)  # [B]

                variant_scores.append(score)

            variant_scores = torch.stack(variant_scores, dim=-1)  # [B, num_variants]
            if aggregation == "mean":
                concept_score = variant_scores.mean(dim=-1)
            elif aggregation == "max":
                concept_score = variant_scores.max(dim=-1)[0]
            else:
                raise ValueError(f"Unknown aggregation: {aggregation}")

            all_concept_scores.append(concept_score)

        raw_scores = torch.stack(all_concept_scores, dim=-1)  # [B, num_concepts]
        binary_preds = (raw_scores >= threshold).float()

        return raw_scores, binary_preds

    def get_image_transform(self):
        """Return the image preprocessing transform for this VLM."""
        return self.processor
