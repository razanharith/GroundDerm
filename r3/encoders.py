"""One interface over the frozen vision-language encoders compared in R3.

Every encoder exposes: image preprocessing constants, unit-norm image/text
embeddings, its softmax temperature, the ViT blocks and the patch grid.
"""
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torchvision import transforms
from torchvision.transforms import InterpolationMode

BIOMED = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
# redlessone/DermLIP_ViT-B-16 at commit 2509ca1, SHA-256 727b2253... checked against the hub on 30 Dec 2026.
# Gated, CC BY-NC-ND 4.0: do not redistribute the weights.
DERMLIP = "local-dir:" + str(Path.home() / ".cache/conceptic-models/dermlip/2509ca14a9971bdee4a1e35d8c107754fd158631")
MEAN = (0.48145466, 0.4578275, 0.40821073)
STD = (0.26862954, 0.26130258, 0.27577711)


class Encoder:
    def __init__(self, name, device="mps"):
        self.name, self.device = name, device
        if name in ("biomedclip", "dermlip"):
            import open_clip
            hub = BIOMED if name == "biomedclip" else DERMLIP
            self.model, _, proc = open_clip.create_model_and_transforms(hub)
            self.tok = open_clip.get_tokenizer(hub)
            norm = [t for t in proc.transforms if isinstance(t, transforms.Normalize)][0]
            self.mean, self.std = tuple(norm.mean), tuple(norm.std)
            v = self.model.visual
            if hasattr(v, "trunk"):
                self.blocks, self.grid = v.trunk.blocks, v.trunk.patch_embed.grid_size
            else:
                self.blocks, self.grid = v.transformer.resblocks, v.grid_size
            scale = self.model.logit_scale.exp().item()
        elif name == "monet":
            from transformers import CLIPModel, CLIPTokenizerFast
            hub = "suinleelab/monet"
            self.model = CLIPModel.from_pretrained(hub, attn_implementation="eager")
            self.tok = CLIPTokenizerFast.from_pretrained(hub)
            self.mean, self.std = MEAN, STD
            self.blocks = self.model.vision_model.encoder.layers
            c = self.model.config.vision_config
            self.grid = (c.image_size // c.patch_size,) * 2
            scale = self.model.logit_scale.exp().item()
        else:
            raise ValueError(name)
        self.model = self.model.to(device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        # BiomedCLIP keeps the temperature of the Two-Step baseline, as in R1 and
        # R2 (its own learned scale is 85.2, i.e. 0.0117). Others use their own.
        self.temperature = 1 / math.exp(4.5944) if name == "biomedclip" else 1 / scale

    def to_rgb(self, pil):
        """PIL -> [3,224,224] in [0,1]: shortest side to 224, centre crop."""
        return transforms.Compose([
            transforms.Resize(224, interpolation=InterpolationMode.BICUBIC, antialias=True),
            transforms.CenterCrop(224), transforms.ToTensor()])(pil)

    def normalize(self, rgb):
        m = torch.tensor(self.mean, device=rgb.device).view(-1, 1, 1)
        s = torch.tensor(self.std, device=rgb.device).view(-1, 1, 1)
        return (rgb - m) / s

    def image(self, x):
        """Normalised pixels [B,3,224,224] -> unit embeddings (differentiable)."""
        if self.name == "monet":
            f = self.model.visual_projection(self.model.vision_model(pixel_values=x).pooler_output)
        else:
            f = self.model.encode_image(x)
        return F.normalize(f, dim=-1)

    @torch.no_grad()
    def text(self, texts):
        if self.name == "monet":
            t = self.tok(texts, padding=True, truncation=True, return_tensors="pt").to(self.device)
            f = self.model.text_projection(self.model.text_model(**t).pooler_output)
        else:
            f = self.model.encode_text(self.tok(texts).to(self.device))
        return F.normalize(f, dim=-1)
