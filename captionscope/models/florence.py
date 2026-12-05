"""Florence-2-base vision-language model.

Florence-2 is a task-prompted VLM: it does not follow free-text instructions
such as "list keywords". We query two of its built-in task prompts:
  <OD>                    object detection -> labels + boxes
  <MORE_DETAILED_CAPTION> a long, paragraph-style description
  <CAPTION>               a one-sentence caption (hallucination ablation)
and turn both into keyword candidates (see captionscope/methods/vlm.py).
Uses the native transformers port (florence-community/Florence-2-base), so no
trust_remote_code is needed.
"""
from __future__ import annotations

from typing import Sequence

import torch
from PIL import Image

TASK_OD = "<OD>"
TASK_DETAILED = "<MORE_DETAILED_CAPTION>"
TASK_SHORT = "<CAPTION>"


class Florence2:
    def __init__(
        self,
        model_name: str = "florence-community/Florence-2-base",
        device: str = "cpu",
        max_new_tokens: int = 128,
        num_beams: int = 3,
    ):
        from transformers import AutoProcessor, Florence2ForConditionalGeneration

        self.model_name = model_name
        self.device = device
        # fp16 on CUDA halves memory on a T4; MPS/CPU stay in fp32 for correctness.
        self.dtype = torch.float16 if device == "cuda" else torch.float32
        self.gen_kwargs = {"max_new_tokens": max_new_tokens, "num_beams": num_beams, "do_sample": False}
        self.processor = AutoProcessor.from_pretrained(model_name)
        self.model = (
            Florence2ForConditionalGeneration.from_pretrained(model_name, dtype=self.dtype)
            .to(device)
            .eval()
        )

    @torch.inference_mode()
    def run(self, images: Sequence[Image.Image], task: str, max_new_tokens: int | None = None) -> list:
        images = list(images)
        inputs = self.processor(text=[task] * len(images), images=images, return_tensors="pt").to(
            self.device, self.dtype
        )
        kwargs = dict(self.gen_kwargs)
        if max_new_tokens is not None:
            kwargs["max_new_tokens"] = max_new_tokens
        ids = self.model.generate(**inputs, **kwargs)
        texts = self.processor.batch_decode(ids, skip_special_tokens=False)
        return [
            self.processor.post_process_generation(t, task=task, image_size=(im.width, im.height))[task]
            for t, im in zip(texts, images)
        ]

    def detect(self, images: Sequence[Image.Image]) -> list[list[dict]]:
        """Return [{label, area}] per image (areas as a fraction of the image)."""
        results = []
        for res, im in zip(self.run(images, TASK_OD), images):
            objs = []
            for label, (x0, y0, x1, y1) in zip(res.get("labels", []), res.get("bboxes", [])):
                area = max(0.0, (x1 - x0) * (y1 - y0)) / float(im.width * im.height)
                objs.append({"label": label.strip().lower(), "area": round(area, 5)})
            results.append(objs)
        return results

    def detailed_caption(self, images: Sequence[Image.Image]) -> list[str]:
        return [str(t).strip() for t in self.run(images, TASK_DETAILED)]

    def short_caption(self, images: Sequence[Image.Image], max_new_tokens: int = 40) -> list[str]:
        """One-sentence caption (<CAPTION>), used by the hallucination ablation."""
        return [str(t).strip() for t in self.run(images, TASK_SHORT, max_new_tokens)]
