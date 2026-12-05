"""Run the expensive models once per image and cache their raw outputs.

Raw outputs per image:
  blip_caption       BLIP caption
  florence_objects   Florence-2 <OD> labels with box areas
  florence_caption   Florence-2 <MORE_DETAILED_CAPTION>
  florence_short     Florence-2 <CAPTION> (one sentence)
  clip_image         L2-normalised CLIP image embedding
Every keyword method (captionscope/methods) is a cheap function of these, so
the evaluation and hybrid tuning can be rerun in seconds once the cache exists.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image
from tqdm import tqdm

from captionscope.cache import ArrayCache, JsonCache, cache_key
from captionscope.config import resolve


@dataclass
class RawOutputs:
    image_id: int
    blip_caption: str = ""
    florence_objects: list[dict] = field(default_factory=list)
    florence_caption: str = ""
    florence_short: str = ""
    clip_image: np.ndarray | None = None


class ModelHub:
    """Lazily loads each model the first time it is needed."""

    def __init__(self, cfg: dict, device: str):
        self.cfg, self.device = cfg, device
        self._blip = self._florence = self._clip = self._keybert = None

    @property
    def blip(self):
        if self._blip is None:
            from captionscope.models.blip import BlipCaptioner

            g = self.cfg["generation"]
            self._blip = BlipCaptioner(
                self.cfg["models"]["captioner"], self.device, g["caption_max_new_tokens"], g["caption_num_beams"]
            )
        return self._blip

    @property
    def florence(self):
        if self._florence is None:
            from captionscope.models.florence import Florence2

            g = self.cfg["generation"]
            self._florence = Florence2(
                self.cfg["models"]["vlm"], self.device, g["vlm_max_new_tokens"], g["vlm_num_beams"]
            )
        return self._florence

    @property
    def clip(self):
        if self._clip is None:
            from captionscope.models.clip_scorer import ClipScorer

            self._clip = ClipScorer(self.cfg["models"]["clip"], self.device)
        return self._clip

    @property
    def keybert(self):
        if self._keybert is None:
            from captionscope.extract.keybert_ext import KeyBertExtractor

            self._keybert = KeyBertExtractor(
                self.cfg["models"]["keybert"], self.device, tuple(self.cfg["methods"]["keybert_ngram"])
            )
        return self._keybert


class RawOutputStore:
    """Cached raw outputs. Cache files are keyed by model name + generation settings."""

    def __init__(self, cfg: dict):
        d = resolve(cfg["cache_dir"])
        m, g = cfg["models"], cfg["generation"]
        self.blip = JsonCache(d / f"blip_{cache_key(m['captioner'], g['caption_max_new_tokens'], g['caption_num_beams'])}.json")
        self.florence = JsonCache(d / f"florence_{cache_key(m['vlm'], g['vlm_max_new_tokens'], g['vlm_num_beams'])}.json")
        self.florence_short = JsonCache(
            d / f"florence_short_{cache_key(m['vlm'], g['vlm_short_max_new_tokens'], g['vlm_num_beams'])}.json"
        )
        self.clip = ArrayCache(d / f"clip_{cache_key(m['clip'])}.npz")

    def save(self):
        self.blip.save()
        self.florence.save()
        self.florence_short.save()
        self.clip.save()

    def get(self, image_id) -> RawOutputs:
        b, f = self.blip.get(image_id) or {}, self.florence.get(image_id) or {}
        fs = self.florence_short.get(image_id) or {}
        return RawOutputs(
            image_id=image_id,
            blip_caption=b.get("caption", ""),
            florence_objects=f.get("objects", []),
            florence_caption=f.get("caption", ""),
            florence_short=fs.get("caption", ""),
            clip_image=self.clip.get(image_id),
        )

    def complete(self, image_id) -> bool:
        return all(image_id in c for c in (self.blip, self.florence, self.florence_short, self.clip))

    def fill(self, hub: ModelHub, items: Iterable[tuple[int, Path]], desc: str = "models") -> None:
        """Run missing models image by image (batch size 1) and cache the outputs."""
        todo = [(i, p) for i, p in items if not self.complete(i)]
        for image_id, path in tqdm(todo, desc=desc, disable=not todo):
            image = Image.open(path).convert("RGB")
            if image_id not in self.blip:
                self.blip.set(image_id, {"caption": hub.blip.caption([image])[0]})
            if image_id not in self.florence:
                objs = hub.florence.detect([image])[0]
                cap = hub.florence.detailed_caption([image])[0]
                self.florence.set(image_id, {"objects": objs, "caption": cap})
            if image_id not in self.florence_short:
                n = hub.cfg["generation"]["vlm_short_max_new_tokens"]
                self.florence_short.set(image_id, {"caption": hub.florence.short_caption([image], n)[0]})
            if image_id not in self.clip:
                self.clip.set(image_id, hub.clip.embed_images([image])[0])
        self.save()

    def missing(self, ids) -> list:
        return [i for i in ids if not self.complete(i)]


def time_stages(hub: ModelHub, image: Image.Image) -> tuple[RawOutputs, dict[str, float]]:
    """Run every model on one image uncached, returning outputs and wall-clock seconds per stage."""
    import torch

    def sync():
        if hub.device == "cuda":
            torch.cuda.synchronize()
        elif hub.device == "mps":
            torch.mps.synchronize()

    t: dict[str, float] = {}
    raw = RawOutputs(image_id=-1)
    for name, fn in [
        ("blip", lambda: setattr(raw, "blip_caption", hub.blip.caption([image])[0])),
        ("florence_od", lambda: setattr(raw, "florence_objects", hub.florence.detect([image])[0])),
        ("florence_caption", lambda: setattr(raw, "florence_caption", hub.florence.detailed_caption([image])[0])),
        ("florence_short", lambda: setattr(raw, "florence_short", hub.florence.short_caption(
            [image], hub.cfg["generation"]["vlm_short_max_new_tokens"])[0])),
        ("clip_image", lambda: setattr(raw, "clip_image", hub.clip.embed_images([image])[0])),
    ]:
        sync()
        start = time.perf_counter()
        fn()
        sync()
        t[name] = time.perf_counter() - start
    return raw, t
