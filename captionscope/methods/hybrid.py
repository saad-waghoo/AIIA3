"""Hybrid (main method): union of captioner + VLM candidates, re-ranked by CLIP.

Candidate sources (a candidate's "agreement" = how many sources proposed it):
  captioner      every content word of the BLIP caption, plus its TF-IDF and
                 KeyBERT keywords (all come from the same caption)
  vlm_objects    Florence-2 <OD> labels
  vlm_caption    content words of Florence-2's detailed caption
  vlm_short      content words of Florence-2's one-sentence caption (optional;
                 used by the hallucination ablation and the learned re-ranker)

score(c) = cos(CLIP_image, CLIP_text(prompt.format(c))) + w * (agreement(c) - 1)
Candidates whose CLIP cosine is below `min_score` are dropped. `prompt`, `w`
and `min_score` are chosen on the dev set only (see eval/run.py).

Ablation `use_clip=False` ranks by agreement, then by best position in any
source list, with no CLIP at all.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from captionscope.extract.spacy_keywords import SpacyKeywords
from captionscope.methods.base import Keyword
from captionscope.methods.vlm import od_labels_by_area
from captionscope.pipeline import RawOutputs

ALL_SOURCES = ("captioner", "vlm_objects", "vlm_caption")
SOURCE_STAGES = {
    "captioner": "blip",
    "vlm_objects": "florence_od",
    "vlm_caption": "florence_caption",
    "vlm_short": "florence_short",
}


@dataclass
class HybridParams:
    prompt: str = "a photo of {}."
    agreement_weight: float = 0.0
    min_score: float | None = None


@dataclass
class Candidate:
    keyword: str
    sources: set[str] = field(default_factory=set)
    best_rank: int = 10**9
    clip: float | None = None
    od_area: float = 0.0          # total box area if Florence-2 detected it
    source_ranks: dict = field(default_factory=dict)


class Hybrid:
    def __init__(
        self,
        clip,
        spacy_kw: SpacyKeywords,
        tfidf=None,
        keybert=None,
        params: HybridParams | None = None,
        sources: tuple[str, ...] = ALL_SOURCES,
        use_clip: bool = True,
        name: str = "hybrid",
    ):
        self.clip, self.sk, self.tfidf, self.keybert = clip, spacy_kw, tfidf, keybert
        self.params = params or HybridParams()
        self.sources, self.use_clip, self.name = tuple(sources), use_clip, name
        st = {SOURCE_STAGES[src] for src in sources}
        if use_clip:
            st.add("clip_image")
        self.stages = tuple(sorted(st))

    def source_lists(self, raw: RawOutputs) -> dict[str, list[str]]:
        lists: dict[str, list[str]] = {}
        if "captioner" in self.sources:
            words = self.sk.extract(raw.blip_caption)
            if self.tfidf is not None:
                words += [k for k, _ in self.tfidf.extract(raw.blip_caption, top_k=20)]
            if self.keybert is not None:
                words += [k for k, _ in self.keybert.extract(raw.blip_caption, top_k=20)]
            lists["captioner"] = words
        if "vlm_objects" in self.sources:
            lists["vlm_objects"] = od_labels_by_area(raw.florence_objects)
        if "vlm_caption" in self.sources:
            lists["vlm_caption"] = self.sk.extract(raw.florence_caption)
        if "vlm_short" in self.sources:
            lists["vlm_short"] = self.sk.extract(raw.florence_short)
        return lists

    def candidates(self, raw: RawOutputs) -> list[Candidate]:
        cands: dict[str, Candidate] = {}
        areas: dict[str, float] = {}
        for o in raw.florence_objects:
            key = self.sk.lemma(o["label"])
            areas[key] = areas.get(key, 0.0) + o["area"]
        for src, words in self.source_lists(raw).items():
            for rank, w in enumerate(words):
                key = self.sk.lemma(w)
                if not key:
                    continue
                c = cands.setdefault(key, Candidate(key))
                c.sources.add(src)
                c.best_rank = min(c.best_rank, rank)
                c.source_ranks[src] = min(c.source_ranks.get(src, rank), rank)
                if src == "vlm_objects":
                    c.od_area = areas.get(key, 0.0)
        return list(cands.values())

    def score_candidates(self, raw: RawOutputs, cands: list[Candidate], prompt: str) -> None:
        sims = self.clip.score(raw.clip_image, [c.keyword for c in cands], prompt)
        for c, s in zip(cands, sims):
            c.clip = float(s)

    def rank(self, cands: list[Candidate], params: HybridParams, top_k: int) -> list[Keyword]:
        if not self.use_clip:
            ordered = sorted(cands, key=lambda c: (-len(c.sources), c.best_rank, c.keyword))
            return [(c.keyword, None) for c in ordered[:top_k]]
        kept = [c for c in cands if params.min_score is None or c.clip >= params.min_score]
        scored = [(c.clip + params.agreement_weight * (len(c.sources) - 1), c) for c in kept]
        scored.sort(key=lambda sc: (-sc[0], sc[1].keyword))
        return [(c.keyword, round(s, 4)) for s, c in scored[:top_k]]

    def predict(self, raw: RawOutputs, top_k: int = 10) -> list[Keyword]:
        cands = self.candidates(raw)
        if self.use_clip:
            self.score_candidates(raw, cands, self.params.prompt)
        return self.rank(cands, self.params, top_k)
