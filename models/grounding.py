"""Text-conditioned GradCAM for concept grounding on CLIP-family ViTs.

This is the CORE NOVEL component of GroundDerm.

For each (image, concept_text) pair:
1. Forward pass: compute similarity score s_k = sim(V(x), T(c_k))
2. Backward pass: compute gradients ∂s_k/∂A_l for attention layers
3. Produce heatmap: H_k = ReLU(Σ_l α_l · A_l), resized to image dimensions

No additional training — purely inference-time interpretation.
"""

import torch
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional


class ConceptGroundingModule:
    """Generates spatial grounding heatmaps for each concept using text-conditioned GradCAM."""

    def __init__(self, vlm_predictor, method: str = "gradcam", num_layers: int = 4):
        """
        Args:
            vlm_predictor: A VLMConceptPredictor instance.
            method: 'gradcam' or 'attention_rollout'.
            num_layers: Number of last ViT layers to use for GradCAM aggregation.
        """
        self.vlm = vlm_predictor
        self.method = method
        self.num_layers = num_layers
        self.device = vlm_predictor.device
        self._hooks = []
        self._activations = {}
        self._gradients = {}

    def _register_hooks(self):
        """Register forward/backward hooks on the ViT's attention layers."""
        self._clear_hooks()
        visual_model = self.vlm.model.visual

        # Find transformer blocks (ResidualAttentionBlock or similar)
        blocks = None
        if hasattr(visual_model, "trunk"):
            # timm-based models (BiomedCLIP)
            if hasattr(visual_model.trunk, "blocks"):
                blocks = visual_model.trunk.blocks
        if blocks is None and hasattr(visual_model, "transformer"):
            # OpenAI CLIP / open_clip structure
            if hasattr(visual_model.transformer, "resblocks"):
                blocks = visual_model.transformer.resblocks
            elif hasattr(visual_model.transformer, "layers"):
                blocks = visual_model.transformer.layers

        if blocks is None:
            raise RuntimeError("Cannot find ViT transformer blocks for hook registration.")

        for i, block in enumerate(blocks):
            # Hook on the full block output (residual stream: [B, N, D])
            # This gives us the token representations after attention + MLP
            target = block

            def make_forward_hook(layer_idx):
                def hook(module, input, output):
                    if isinstance(output, tuple):
                        self._activations[layer_idx] = output[0]
                    else:
                        self._activations[layer_idx] = output
                return hook

            def make_backward_hook(layer_idx):
                def hook(module, grad_input, grad_output):
                    if isinstance(grad_output, tuple):
                        self._gradients[layer_idx] = grad_output[0]
                    else:
                        self._gradients[layer_idx] = grad_output
                return hook

            fh = target.register_forward_hook(make_forward_hook(i))
            bh = target.register_full_backward_hook(make_backward_hook(i))
            self._hooks.extend([fh, bh])

        self._num_layers = len(list(blocks))

    def _clear_hooks(self):
        """Remove all registered hooks."""
        for h in self._hooks:
            h.remove()
        self._hooks = []
        self._activations = {}
        self._gradients = {}

    def _get_num_patches(self):
        """Determine the number of spatial patches from the ViT."""
        visual = self.vlm.model.visual
        # timm-based models (BiomedCLIP)
        if hasattr(visual, "trunk") and hasattr(visual.trunk, "patch_embed"):
            pe = visual.trunk.patch_embed
            if hasattr(pe, "grid_size"):
                gs = pe.grid_size
                return gs[0], gs[1]
        # OpenAI CLIP / open_clip
        if hasattr(visual, "grid_size"):
            gs = visual.grid_size
            if isinstance(gs, tuple):
                return gs[0], gs[1]
            return gs, gs
        # Default for ViT-B/16 with 224x224 input
        return 14, 14

    def ground_concept(
        self,
        image: torch.Tensor,
        concept_text: str,
        image_size: int = 224,
    ) -> Tuple[torch.Tensor, float]:
        """Generate a grounding heatmap for a single concept on a single image.

        Args:
            image: Preprocessed image tensor [1, 3, H, W] or [3, H, W].
            concept_text: Text prompt for the concept.
            image_size: Target heatmap size (square).

        Returns:
            heatmap: Normalized heatmap [1, image_size, image_size] in [0, 1].
            score: Cosine similarity score (float).
        """
        if self.method == "gradcam":
            return self._gradcam_ground(image, concept_text, image_size)
        elif self.method == "attention_rollout":
            return self._attention_rollout_ground(image, concept_text, image_size)
        else:
            raise ValueError(f"Unknown grounding method: {self.method}")

    def _gradcam_ground(
        self, image: torch.Tensor, concept_text: str, image_size: int
    ) -> Tuple[torch.Tensor, float]:
        """Text-conditioned GradCAM grounding."""
        if image.dim() == 3:
            image = image.unsqueeze(0)
        image = image.to(self.device).requires_grad_(False)

        # Register hooks
        self._register_hooks()

        try:
            # Enable gradients for the model
            self.vlm.model.eval()
            for p in self.vlm.model.parameters():
                p.requires_grad_(True)

            # Forward: encode image and text
            image_features = self.vlm.model.encode_image(image)
            image_features = F.normalize(image_features, dim=-1)

            tokens = self.vlm.tokenizer([concept_text]).to(self.device)
            text_features = self.vlm.model.encode_text(tokens)
            text_features = F.normalize(text_features, dim=-1)

            # Compute similarity score
            similarity = (image_features * text_features).sum()
            score = similarity.item()

            # Backward pass
            self.vlm.model.zero_grad()
            similarity.backward(retain_graph=False)

            # Aggregate GradCAM across last N layers
            gh, gw = self._get_num_patches()
            heatmap = torch.zeros(1, gh * gw, device=self.device)

            # Only use the last num_layers layers (deeper = more semantic)
            all_layer_idxs = sorted(self._activations.keys())
            target_layers = all_layer_idxs[-self.num_layers:] if len(all_layer_idxs) > self.num_layers else all_layer_idxs

            num_valid = 0
            for layer_idx in target_layers:
                if layer_idx not in self._gradients:
                    continue

                act = self._activations[layer_idx]   # [B, N, D] or [N, B, D]
                grad = self._gradients[layer_idx]     # same shape

                # Handle different ViT output formats
                if act.dim() == 3:
                    if act.shape[0] == 1:
                        # [B, N, D]
                        act = act[0]   # [N, D]
                        grad = grad[0]
                    elif act.shape[1] == 1:
                        # [N, B, D]
                        act = act[:, 0, :]  # [N, D]
                        grad = grad[:, 0, :]

                # Remove CLS token (first token)
                if act.shape[0] == gh * gw + 1:
                    act = act[1:, :]    # [num_patches, D]
                    grad = grad[1:, :]

                if act.shape[0] != gh * gw:
                    continue

                # GradCAM: α = GAP(gradients) over spatial dim → channel weights
                alpha = grad.mean(dim=0, keepdim=True)  # [1, D]
                cam = (alpha * act).sum(dim=-1)          # [num_patches]
                heatmap[0] += cam
                num_valid += 1

            if num_valid > 0:
                heatmap = heatmap / num_valid

            # ReLU + normalize
            heatmap = F.relu(heatmap)
            heatmap = heatmap.reshape(1, 1, gh, gw)

            # Suppress border patches (ViT edge artifacts)
            if gh >= 4 and gw >= 4:
                heatmap[:, :, 0, :] = 0   # top row
                heatmap[:, :, -1, :] = 0  # bottom row
                heatmap[:, :, :, 0] = 0   # left column
                heatmap[:, :, :, -1] = 0  # right column

            # Upsample to image size
            heatmap = F.interpolate(
                heatmap, size=(image_size, image_size), mode="bilinear", align_corners=False
            )
            heatmap = heatmap.squeeze(0)  # [1, H, W]

            # Normalize to [0, 1]
            h_min, h_max = heatmap.min(), heatmap.max()
            if h_max - h_min > 1e-8:
                heatmap = (heatmap - h_min) / (h_max - h_min)
            else:
                heatmap = torch.zeros_like(heatmap)

        finally:
            # Clean up
            self._clear_hooks()
            for p in self.vlm.model.parameters():
                p.requires_grad_(False)

        return heatmap.detach().cpu(), score

    def _attention_rollout_ground(
        self, image: torch.Tensor, concept_text: str, image_size: int
    ) -> Tuple[torch.Tensor, float]:
        """Attention rollout-based grounding (ablation alternative)."""
        if image.dim() == 3:
            image = image.unsqueeze(0)
        image = image.to(self.device)

        self._register_hooks()

        try:
            with torch.no_grad():
                image_features = self.vlm.model.encode_image(image)
                image_features = F.normalize(image_features, dim=-1)

                tokens = self.vlm.tokenizer([concept_text]).to(self.device)
                text_features = self.vlm.model.encode_text(tokens)
                text_features = F.normalize(text_features, dim=-1)

                score = (image_features * text_features).sum().item()

            # Attention rollout: multiply attention matrices across layers
            gh, gw = self._get_num_patches()
            num_tokens = gh * gw + 1  # +1 for CLS
            rollout = torch.eye(num_tokens, device=self.device)

            for layer_idx in sorted(self._activations.keys()):
                act = self._activations[layer_idx]
                # Approximate attention from activations
                if act.dim() == 3 and act.shape[0] == 1:
                    act = act[0]
                elif act.dim() == 3 and act.shape[1] == 1:
                    act = act[:, 0, :]

                if act.shape[0] != num_tokens:
                    continue

                # Self-attention: QK^T approximation from output
                attn = torch.softmax(act @ act.T / (act.shape[-1] ** 0.5), dim=-1)
                rollout = attn @ rollout

            # Extract CLS attention to patches
            mask = rollout[0, 1:]  # CLS token's attention to spatial tokens
            mask = mask.reshape(1, 1, gh, gw).float()

            mask = F.interpolate(
                mask, size=(image_size, image_size), mode="bilinear", align_corners=False
            )
            mask = mask.squeeze(0)

            m_min, m_max = mask.min(), mask.max()
            if m_max - m_min > 1e-8:
                mask = (mask - m_min) / (m_max - m_min)
            else:
                mask = torch.zeros_like(mask)

        finally:
            self._clear_hooks()

        return mask.detach().cpu(), score

    def ground_all_concepts(
        self,
        image: torch.Tensor,
        concept_texts: List[str],
        image_size: int = 224,
    ) -> Dict[str, Tuple[torch.Tensor, float]]:
        """Generate grounding heatmaps for all concepts.

        Args:
            image: Preprocessed image tensor.
            concept_texts: List of concept text prompts.
            image_size: Target heatmap size.

        Returns:
            Dict mapping concept_text → (heatmap, score).
        """
        results = {}
        for concept in concept_texts:
            heatmap, score = self.ground_concept(image, concept, image_size)
            results[concept] = (heatmap, score)
        return results
