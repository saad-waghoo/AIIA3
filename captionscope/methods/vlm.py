"""VLM-only method: Florence-2 detection labels + detailed-caption content words.

Ranking (no native confidence, so scores are None):
  1. <OD> labels, ordered by the total box area of that label (largest first)
  2. content lemmas of <MORE_DETAILED_CAPTION>, in order of first appearance
"""
from __future__ import annotations

from collections import defaultdict

from captionscope.extract.spacy_keywords import SpacyKeywords
from captionscope.methods.base import Keyword, dedupe
from captionscope.pipeline import RawOutputs


def od_labels_by_area(objects: list[dict]) -> list[str]:
    area: dict[str, float] = defaultdict(float)
    for o in objects:
        area[o["label"]] += o["area"]
    return [label for label, _ in sorted(area.items(), key=lambda kv: (-kv[1], kv[0]))]


class FlorenceKeywords:
    name = "florence"
    stages = ("florence_od", "florence_caption")

    def __init__(self, spacy_kw: SpacyKeywords):
        self.sk = spacy_kw

    def candidates(self, raw: RawOutputs) -> tuple[list[str], list[str]]:
        return od_labels_by_area(raw.florence_objects), self.sk.extract(raw.florence_caption)

    def predict(self, raw: RawOutputs, top_k: int = 10) -> list[Keyword]:
        od, cap = self.candidates(raw)
        return dedupe([(k, None) for k in od + cap], self.sk.lemma, top_k)
