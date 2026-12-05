"""CLIP-only zero-shot baseline over a fixed vocabulary.

Vocabulary = the N most frequent content lemmas (same spaCy definition as the
ground truth) across the captions of the POOL images, counted once per image.
Test and dev captions are never used to build it.
"""
from __future__ import annotations

from collections import Counter
from typing import Sequence

import numpy as np

from captionscope.eval.ground_truth import content_lemmas
from captionscope.methods.base import Keyword
from captionscope.pipeline import RawOutputs


def build_vocabulary(pool_captions: Sequence[Sequence[str]], nlp, size: int, pos) -> list[str]:
    counts: Counter[str] = Counter()
    flat = [c for caps in pool_captions for c in caps]
    docs = iter(nlp.pipe(flat, batch_size=256))
    for caps in pool_captions:
        lemmas = set()
        for _ in caps:
            lemmas.update(content_lemmas(next(docs), pos))
        counts.update(lemmas)
    return [w for w, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:size]]


class ClipZeroShot:
    name = "clip_zeroshot"
    stages = ("clip_image",)

    def __init__(self, clip, vocabulary: list[str], prompt: str = "a photo of {}."):
        self.vocab = vocabulary
        self.prompt = prompt
        # one-time setup cost, not counted in per-image latency
        self.text_emb = clip.embed_texts([prompt.format(w) for w in vocabulary])

    def predict(self, raw: RawOutputs, top_k: int = 10) -> list[Keyword]:
        sims = self.text_emb @ raw.clip_image
        idx = np.argsort(-sims, kind="stable")[:top_k]
        return [(self.vocab[i], round(float(sims[i]), 4)) for i in idx]
