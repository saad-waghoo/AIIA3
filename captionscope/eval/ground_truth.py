"""Ground-truth keywords from the 5 human captions of each image.

Definition (documented in the README):
  * Each caption is parsed with spaCy. Content lemmas = lower-cased lemmas of
    alphabetic, non-stop-word tokens whose POS is NOUN, ADJ or VERB.
  * A lemma is a SUPPORTED keyword if it occurs in >= `min_support` of the
    image's captions (default 2). Supported keywords are the relevant set for
    precision / recall.
  * A predicted keyword is a HALLUCINATION if none of the captions mention it,
    where "mention" is looser: any alphabetic token of any POS (stop words
    included), by lemma or by surface form. So "outside" (an adverb) is not counted as a
    hallucination even though it can never be a supported keyword.
  * Matching uses the same lemmatiser on both sides. Predicted words are mapped
    to the lemma the captions used when the surface form matches (e.g. the
    keyword "skiing" maps to the caption lemma "ski").
  * A multi-word keyword is correct only if ALL its content words are supported,
    and is a hallucination only if no single caption mentions all of its words.

Known limits: synonyms ("puppy" vs "dog"), hypernyms ("animal" vs "dog") and
plural/compound variation ("hot dog") are not matched; tagging errors on short
captions; 5 captions are an incomplete description of an image.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Iterable, Sequence

DEFAULT_POS = ("NOUN", "ADJ", "VERB")


# Known errors of spaCy's rule-based lemmatiser on frequent caption words
# (e.g. "riding" -> "rid"). Applied by the attribute ruler before the
# lemmatiser, which does not overwrite lemmas that are already set.
LEMMA_FIXES = {
    "ride": ["riding", "rides", "rode", "ridden"],
}


@lru_cache(maxsize=2)
def load_spacy(model: str = "en_core_web_sm"):
    import spacy

    nlp = spacy.load(model, disable=["ner", "parser"])
    ruler = nlp.get_pipe("attribute_ruler")
    for lemma, forms in LEMMA_FIXES.items():
        if forms:
            ruler.add([[{"LOWER": {"IN": forms}}]], {"LEMMA": lemma})
    return nlp


def _is_word(tok) -> bool:
    return tok.is_alpha and not tok.is_stop and len(tok.text) > 1


def content_lemmas(doc, pos: Sequence[str] = DEFAULT_POS) -> list[str]:
    """Content lemmas of a parsed spaCy Doc, in order, with duplicates."""
    out = []
    for tok in doc:
        if _is_word(tok) and tok.pos_ in pos:
            lemma = tok.lemma_.lower()
            if lemma and not tok.vocab[lemma].is_stop and lemma.isalpha():
                out.append(lemma)
    return out


@dataclass
class ImageGroundTruth:
    image_id: int
    captions: list[str]
    supported: set[str]                      # relevant keywords (>= min_support captions)
    support_counts: dict[str, int]           # content lemma -> number of captions it appears in
    caption_mentions: list[set[str]]         # per caption: lemmas + surface forms of all words
    surface_to_lemma: dict[str, str] = field(default_factory=dict)

    def canon(self, word: str, isolated_lemma: str | None = None) -> str:
        """Map a predicted word to this image's caption vocabulary when possible."""
        w = word.lower()
        if w in self.surface_to_lemma:
            return self.surface_to_lemma[w]
        if isolated_lemma:
            il = isolated_lemma.lower()
            return self.surface_to_lemma.get(il, il)
        return w

    def mentioned_anywhere(self, words: Iterable[str]) -> bool:
        words = set(words)
        return any(words <= m for m in self.caption_mentions)


def build_ground_truth(
    image_id: int,
    captions: Sequence[str],
    nlp,
    min_support: int = 2,
    pos: Sequence[str] = DEFAULT_POS,
) -> ImageGroundTruth:
    docs = list(nlp.pipe(captions))
    return _from_docs(image_id, list(captions), docs, min_support, pos)


def build_ground_truth_many(
    items: Sequence[tuple[int, Sequence[str]]],
    nlp,
    min_support: int = 2,
    pos: Sequence[str] = DEFAULT_POS,
) -> dict[int, ImageGroundTruth]:
    """Batch version: parses all captions in one nlp.pipe call (much faster)."""
    flat = [c for _, caps in items for c in caps]
    docs = list(nlp.pipe(flat, batch_size=256))
    out, i = {}, 0
    for image_id, caps in items:
        out[image_id] = _from_docs(image_id, list(caps), docs[i : i + len(caps)], min_support, pos)
        i += len(caps)
    return out


def _from_docs(image_id, captions, docs, min_support, pos) -> ImageGroundTruth:
    counts: Counter[str] = Counter()
    mentions: list[set[str]] = []
    surface_to_lemma: dict[str, str] = {}
    for doc in docs:
        counts.update(set(content_lemmas(doc, pos)))
        m: set[str] = set()
        for tok in doc:
            if not tok.is_alpha:
                continue
            lemma, surface = tok.lemma_.lower(), tok.text.lower()
            # stop words ("various", "front") are kept here so that a keyword
            # made of them is not called a hallucination when a caption uses it
            m.add(lemma)
            m.add(surface)
            if _is_word(tok):
                surface_to_lemma.setdefault(surface, lemma)
                surface_to_lemma.setdefault(lemma, lemma)
        mentions.append(m)
    supported = {lemma for lemma, c in counts.items() if c >= min_support}
    return ImageGroundTruth(
        image_id=image_id,
        captions=captions,
        supported=supported,
        support_counts=dict(counts),
        caption_mentions=mentions,
        surface_to_lemma=surface_to_lemma,
    )
