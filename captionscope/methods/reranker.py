"""Learned re-ranker: logistic regression over hybrid candidates.

Each candidate keyword (from BLIP, Florence-2 objects, Florence-2 detailed
caption, Florence-2 short caption) gets a feature vector, and a logistic
regression trained on the TRAIN split predicts P(keyword is a supported ground-
truth keyword). Because it is trained with log loss on held-out data, that
probability doubles as a calibrated confidence score (calibration is measured
on test, see captionscope/eval/calibration.py).

Two methods use it:
  hybrid_learned           top-10 candidates by probability
  hybrid_learned_adaptive  every candidate with probability >= a threshold chosen
                           on dev (at least one keyword is always returned), so
                           the list gets shorter when the models are unsure
"""
from __future__ import annotations

import math
from collections import Counter
from typing import Sequence

import numpy as np

from captionscope.eval.ground_truth import content_lemmas
from captionscope.methods.base import Keyword
from captionscope.methods.hybrid import Candidate, Hybrid
from captionscope.pipeline import RawOutputs

LEARNED_SOURCES = ("captioner", "vlm_objects", "vlm_caption", "vlm_short")
FEATURES = [
    "clip", "clip_z", "clip_rank_pct", "n_sources",
    "src_captioner", "src_objects", "src_caption", "src_short",
    "log_rank_captioner", "log_rank_caption", "sqrt_od_area",
    "log_prior_df", "pos_noun", "pos_adj", "pos_verb", "n_words", "log_n_candidates",
]
MISSING_RANK = math.log1p(50)


def document_frequency(caption_lists: Sequence[Sequence[str]], nlp, pos) -> dict[str, int]:
    """How many FIT-split images mention each content lemma (a prior on common words)."""
    df: Counter[str] = Counter()
    flat = [c for caps in caption_lists for c in caps]
    docs = iter(nlp.pipe(flat, batch_size=256))
    for caps in caption_lists:
        lem = set()
        for _ in caps:
            lem.update(content_lemmas(next(docs), pos))
        df.update(lem)
    return dict(df)


class LearnedReranker:
    def __init__(self, base: Hybrid, prior_df: dict[str, int], n_fit_images: int, nlp,
                 name: str = "hybrid_learned", adaptive: bool = False, threshold: float = 0.5):
        self.base, self.prior_df, self.n_fit = base, prior_df, n_fit_images
        self.nlp, self.name, self.adaptive, self.threshold = nlp, name, adaptive, threshold
        self.model = None
        self.stages = base.stages
        self._pos_cache: dict[str, str] = {}

    # ---------- features ----------
    def _pos(self, word: str) -> str:
        if word not in self._pos_cache:
            doc = self.nlp(word)
            self._pos_cache[word] = doc[-1].pos_ if len(doc) else "X"
        return self._pos_cache[word]

    def features(self, cands: list[Candidate]) -> np.ndarray:
        if not cands:
            return np.zeros((0, len(FEATURES)))
        clip = np.array([c.clip for c in cands], dtype=float)
        mu, sd = clip.mean(), clip.std() or 1.0
        order = (-clip).argsort().argsort()
        n = len(cands)
        rows = []
        for c, s, r in zip(cands, clip, order):
            pos = self._pos(c.keyword)
            rows.append([
                s, (s - mu) / sd, r / max(1, n - 1), len(c.sources),
                "captioner" in c.sources, "vlm_objects" in c.sources,
                "vlm_caption" in c.sources, "vlm_short" in c.sources,
                math.log1p(c.source_ranks["captioner"]) if "captioner" in c.source_ranks else MISSING_RANK,
                math.log1p(c.source_ranks["vlm_caption"]) if "vlm_caption" in c.source_ranks else MISSING_RANK,
                math.sqrt(c.od_area),
                math.log1p(self.prior_df.get(c.keyword, 0)) - math.log1p(self.n_fit),
                pos == "NOUN", pos == "ADJ", pos == "VERB",
                len(c.keyword.split()), math.log(n),
            ])
        return np.asarray(rows, dtype=float)

    def scored_candidates(self, raw: RawOutputs) -> tuple[list[Candidate], np.ndarray]:
        cands = self.base.candidates(raw)
        self.base.score_candidates(raw, cands, self.base.params.prompt)
        return cands, self.features(cands)

    # ---------- training ----------
    def fit(self, X: np.ndarray, y: np.ndarray, C: float) -> "LearnedReranker":
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        self.model = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))
        self.model.fit(X, y)
        return self

    def proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X)[:, 1] if len(X) else np.zeros(0)

    def coefficients(self) -> dict[str, float]:
        lr = self.model[-1]
        return dict(zip(FEATURES, lr.coef_[0].round(3).tolist()))

    # ---------- inference ----------
    def ranked(self, raw: RawOutputs) -> list[tuple[Candidate, float]]:
        cands, X = self.scored_candidates(raw)
        p = self.proba(X)
        pairs = sorted(zip(cands, p), key=lambda cp: (-cp[1], cp[0].keyword))
        return [(c, float(q)) for c, q in pairs]

    def select(self, ranked: list[tuple[Candidate, float]], top_k: int, threshold: float | None) -> list:
        if threshold is None:
            return ranked[:top_k]
        kept = [cp for cp in ranked[:top_k] if cp[1] >= threshold]
        return kept or ranked[:1]

    def predict(self, raw: RawOutputs, top_k: int = 10) -> list[Keyword]:
        sel = self.select(self.ranked(raw), top_k, self.threshold if self.adaptive else None)
        return [(c.keyword, round(q, 4)) for c, q in sel]


class JsonLogisticModel:
    """A fitted StandardScaler + LogisticRegression stored as plain JSON numbers
    (no pickle), so the demo can ship the trained re-ranker safely."""

    def __init__(self, mean, scale, coef, intercept):
        self.mean = np.asarray(mean, float)
        self.scale = np.asarray(scale, float)
        self.coef = np.asarray(coef, float)
        self.intercept = float(intercept)

    @classmethod
    def from_pipeline(cls, pipe) -> "JsonLogisticModel":
        scaler, lr = pipe[0], pipe[-1]
        return cls(scaler.mean_, scaler.scale_, lr.coef_[0], lr.intercept_[0])

    def to_dict(self) -> dict:
        return {"features": FEATURES, "mean": self.mean.tolist(), "scale": self.scale.tolist(),
                "coef": self.coef.tolist(), "intercept": self.intercept}

    @classmethod
    def from_dict(cls, d: dict) -> "JsonLogisticModel":
        if d.get("features") != FEATURES:
            raise ValueError("re-ranker features changed; re-export the demo assets")
        return cls(d["mean"], d["scale"], d["coef"], d["intercept"])

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        z = ((np.asarray(X, float) - self.mean) / self.scale) @ self.coef + self.intercept
        p = 1 / (1 + np.exp(-z))
        return np.column_stack([1 - p, p])
