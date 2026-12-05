"""Per-image keyword metrics and bootstrap confidence intervals.

Definitions (k = cutoff, predictions are taken in ranked order):
  precision@k   = (# distinct correct keywords in the top k) / k
                  Missing slots count as wrong, so a method that returns only
                  3 keywords can reach at most 3/k. We also report the average
                  number of keywords returned.
  recall@k      = (# supported lemmas covered by correct keywords in the top k)
                  / (# supported lemmas). Images with no supported lemma are
                  skipped (NaN).
  F1@k          = harmonic mean of precision@k and recall@k (0 if both are 0).
  hallucination = (# returned keywords in the top 10 that no caption mentions)
                  / (# returned keywords in the top 10). NaN if nothing returned.
A keyword whose canonical form repeats an earlier one (e.g. "dogs" after
"dog") is never counted as correct a second time.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Callable, Sequence

import numpy as np

from captionscope.eval.ground_truth import ImageGroundTruth


@dataclass(frozen=True)
class Judgement:
    keyword: str
    terms: tuple[str, ...]   # canonical content lemmas
    correct: bool
    hallucinated: bool
    duplicate: bool


def make_lemmatizer(nlp) -> Callable[[str], list[tuple[str, str]]]:
    """Return a cached function: phrase -> [(surface, isolated_lemma), ...] for content words."""

    @lru_cache(maxsize=200_000)
    def lemmatize(phrase: str) -> tuple[tuple[str, str], ...]:
        doc = nlp(phrase.lower())
        return tuple(
            (t.text, t.lemma_.lower())
            for t in doc
            if t.is_alpha and not t.is_stop and len(t.text) > 1
        )

    return lemmatize


def judge_keywords(
    keywords: Sequence[str], gt: ImageGroundTruth, lemmatize: Callable
) -> list[Judgement]:
    seen: set[tuple[str, ...]] = set()
    out = []
    for kw in keywords:
        pairs = lemmatize(kw)
        terms = tuple(gt.canon(surface, lemma) for surface, lemma in pairs)
        if terms:
            correct = all(t in gt.supported for t in terms)
            # a word is "mentioned" if its canonical lemma or its surface form appears
            surfaces = [s for s, _ in pairs]
            hallucinated = not (
                gt.mentioned_anywhere(terms) or gt.mentioned_anywhere(surfaces)
            )
        else:  # keyword made only of stop words / numbers: never correct
            correct = False
            hallucinated = not gt.mentioned_anywhere(kw.lower().split())
        duplicate = bool(terms) and terms in seen
        seen.add(terms)
        out.append(Judgement(kw, terms, correct and not duplicate, hallucinated, duplicate))
    return out


def precision_at_k(j: Sequence[Judgement], k: int) -> float:
    return sum(x.correct for x in j[:k]) / k


def recall_at_k(j: Sequence[Judgement], supported: set[str], k: int) -> float:
    if not supported:
        return math.nan
    covered = {t for x in j[:k] if x.correct for t in x.terms} & supported
    return len(covered) / len(supported)


def f1(p: float, r: float) -> float:
    if math.isnan(r):
        return math.nan
    return 0.0 if p + r == 0 else 2 * p * r / (p + r)


def hallucination_rate(j: Sequence[Judgement], k: int = 10) -> float:
    top = j[:k]
    if not top:
        return math.nan
    return sum(x.hallucinated for x in top) / len(top)


def image_metrics(j: Sequence[Judgement], gt: ImageGroundTruth, ks=(5, 10)) -> dict[str, float]:
    m: dict[str, float] = {}
    for k in ks:
        m[f"P@{k}"] = precision_at_k(j, k)
    kmax = max(ks)
    m[f"R@{kmax}"] = recall_at_k(j, gt.supported, kmax)
    m[f"F1@{kmax}"] = f1(m[f"P@{kmax}"], m[f"R@{kmax}"])
    m["halluc"] = hallucination_rate(j, kmax)
    m["n_returned"] = float(min(len(j), kmax))
    return m


def bootstrap_ci(
    values: Sequence[float], n_boot: int = 1000, ci: float = 0.95, seed: int = 42
) -> tuple[float, float, float]:
    """Mean and percentile bootstrap CI over images (NaNs dropped)."""
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return math.nan, math.nan, math.nan
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    means = v[idx].mean(axis=1)
    alpha = (1 - ci) / 2
    return float(v.mean()), float(np.quantile(means, alpha)), float(np.quantile(means, 1 - alpha))


def paired_bootstrap_diff(
    a: Sequence[float], b: Sequence[float], n_boot: int = 1000, ci: float = 0.95, seed: int = 42
) -> tuple[float, float, float]:
    """Mean of (a - b) over images where both are defined, with a paired bootstrap CI."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = ~(np.isnan(a) | np.isnan(b))
    return bootstrap_ci(a[ok] - b[ok], n_boot, ci, seed)
