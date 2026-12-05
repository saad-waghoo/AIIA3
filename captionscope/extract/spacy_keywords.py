"""Content-word candidates from free text with spaCy (no scores, keeps order).

Used to turn Florence-2's detailed caption into keyword candidates and to
collect every content word of the BLIP caption for the hybrid's candidate pool.
"""
from __future__ import annotations

from typing import Sequence

from captionscope.eval.ground_truth import DEFAULT_POS, content_lemmas, load_spacy


class SpacyKeywords:
    def __init__(self, spacy_model: str = "en_core_web_sm", pos: Sequence[str] = DEFAULT_POS):
        self.nlp = load_spacy(spacy_model)
        self.pos = tuple(pos)

    def extract(self, text: str) -> list[str]:
        """Unique content lemmas in order of first appearance."""
        return list(dict.fromkeys(content_lemmas(self.nlp(text), self.pos)))

    def lemma(self, phrase: str) -> str:
        """Canonical form used to merge candidates from different sources ("dogs" -> "dog")."""
        doc = self.nlp(phrase.lower())
        words = [t.lemma_.lower() for t in doc if t.is_alpha and not t.is_stop]
        return " ".join(words) if words else phrase.lower().strip()
