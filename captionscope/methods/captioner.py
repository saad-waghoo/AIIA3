"""Captioner methods: BLIP caption -> keywords via TF-IDF (original code) or KeyBERT."""
from __future__ import annotations

from captionscope.extract.spacy_keywords import SpacyKeywords
from captionscope.extract.tfidf import CaptionTfidf
from captionscope.methods.base import Keyword, dedupe
from captionscope.pipeline import RawOutputs


class BlipTfidf:
    stages = ("blip",)

    def __init__(self, tfidf: CaptionTfidf, spacy_kw: SpacyKeywords, name: str = "blip_tfidf"):
        self.tfidf, self.sk, self.name = tfidf, spacy_kw, name

    def predict(self, raw: RawOutputs, top_k: int = 10) -> list[Keyword]:
        return dedupe(self.tfidf.extract(raw.blip_caption, top_k=3 * top_k), self.sk.lemma, top_k)


class BlipKeyBert:
    stages = ("blip",)

    def __init__(self, keybert, spacy_kw: SpacyKeywords, name: str = "blip_keybert"):
        self.kb, self.sk, self.name = keybert, spacy_kw, name

    def predict(self, raw: RawOutputs, top_k: int = 10) -> list[Keyword]:
        return dedupe(self.kb.extract(raw.blip_caption, top_k=3 * top_k), self.sk.lemma, top_k)
