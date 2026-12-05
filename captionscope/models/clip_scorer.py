"""CLIP scorer (openai/clip-vit-base-patch32): cosine similarity of image vs. keyword prompts."""
from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
from PIL import Image


class ClipScorer:
    def __init__(self, model_name: str = "openai/clip-vit-base-patch32", device: str = "cpu"):
        from transformers import CLIPModel, CLIPProcessor

        self.model_name = model_name
        self.device = device
        self.processor = CLIPProcessor.from_pretrained(model_name)
        self.model = CLIPModel.from_pretrained(model_name).to(device).eval()
        self._text_cache: dict[str, np.ndarray] = {}

    @staticmethod
    def _as_tensor(out) -> torch.Tensor:
        # transformers may return a tensor or a model-output object with pooler_output
        return out if isinstance(out, torch.Tensor) else out.pooler_output

    @torch.inference_mode()
    def embed_images(self, images: Sequence[Image.Image]) -> np.ndarray:
        inputs = self.processor(images=list(images), return_tensors="pt").to(self.device)
        emb = self._as_tensor(self.model.get_image_features(**inputs))
        emb = emb / emb.norm(dim=-1, keepdim=True)
        return emb.float().cpu().numpy()

    @torch.inference_mode()
    def embed_texts(self, texts: Sequence[str], batch_size: int = 256, use_cache: bool = True) -> np.ndarray:
        missing = [t for t in dict.fromkeys(texts) if not (use_cache and t in self._text_cache)]
        for i in range(0, len(missing), batch_size):
            chunk = missing[i : i + batch_size]
            inputs = self.processor(text=chunk, return_tensors="pt", padding=True, truncation=True).to(self.device)
            emb = self._as_tensor(self.model.get_text_features(**inputs))
            emb = (emb / emb.norm(dim=-1, keepdim=True)).float().cpu().numpy()
            for t, e in zip(chunk, emb):
                self._text_cache[t] = e
        if not texts:
            return np.zeros((0, self.model.config.projection_dim), dtype=np.float32)
        return np.stack([self._text_cache[t] for t in texts])

    def score(self, image_emb: np.ndarray, keywords: Sequence[str], prompt: str = "a photo of {}.") -> np.ndarray:
        """Cosine similarity between one image embedding and each keyword prompt."""
        if not keywords:
            return np.zeros(0, dtype=np.float32)
        text_emb = self.embed_texts([prompt.format(k) for k in keywords])
        return text_emb @ image_emb
