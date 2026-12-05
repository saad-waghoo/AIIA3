"""Common method interface.

A method turns the cached raw model outputs for one image into a ranked list
of (keyword, score) pairs. `score` is None when the method has no native
confidence (e.g. Florence-2 detection labels).
"""
from __future__ import annotations

from typing import Optional, Protocol

from captionscope.pipeline import RawOutputs

Keyword = tuple[str, Optional[float]]


class Method(Protocol):
    name: str
    stages: tuple[str, ...]   # which model stages it needs (for latency accounting)

    def predict(self, raw: RawOutputs, top_k: int = 10) -> list[Keyword]: ...


def dedupe(pairs, lemma_fn, top_k: int) -> list[Keyword]:
    """Keep the first occurrence of each lemma, displayed in lemma form."""
    seen, out = set(), []
    for kw, score in pairs:
        key = lemma_fn(kw)
        if not key or key in seen:
            continue
        seen.add(key)
        out.append((key, score))
        if len(out) == top_k:
            break
    return out
