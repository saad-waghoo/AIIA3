"""BLIP image captioner (Salesforce/blip-image-captioning-base)."""
from __future__ import annotations

from typing import Sequence

import torch
from PIL import Image


class BlipCaptioner:
    def __init__(
        self,
        model_name: str = "Salesforce/blip-image-captioning-base",
        device: str = "cpu",
        max_new_tokens: int = 30,
        num_beams: int = 3,
    ):
        from transformers import BlipForConditionalGeneration, BlipProcessor

        self.model_name = model_name
        self.device = device
        self.gen_kwargs = {"max_new_tokens": max_new_tokens, "num_beams": num_beams}
        self.processor = BlipProcessor.from_pretrained(model_name)
        self.model = BlipForConditionalGeneration.from_pretrained(model_name).to(device).eval()

    @torch.inference_mode()
    def caption(self, images: Sequence[Image.Image]) -> list[str]:
        inputs = self.processor(images=list(images), return_tensors="pt").to(self.device)
        out = self.model.generate(**inputs, **self.gen_kwargs)
        return [c.strip() for c in self.processor.batch_decode(out, skip_special_tokens=True)]
