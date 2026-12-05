"""TF-IDF keyword extraction from a single generated caption.

This reuses the ORIGINAL CaptionScope code in `src/` (CaptionPreprocessor and
TfidfKeywordExtractor) unchanged. The original project fitted TF-IDF on the
captions it was extracting from; here a generated caption is a single short
document, so IDF weights are fitted once on the held-out "pool" captions
(images that are in neither test nor dev), and the BLIP caption is then
transformed with that fitted vectorizer.
"""
from __future__ import annotations

import re
from typing import Sequence

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from src.keyword_extractor import TfidfKeywordExtractor
from src.preprocess import CaptionPreprocessor


class PinnedCaptionPreprocessor(CaptionPreprocessor):
    """The original preprocessor, pinned to one behaviour.

    The original class silently switches stop-word list, tokenizer and
    lemmatiser depending on which NLTK corpora happen to be installed. The
    reported results used its built-in fallbacks (scikit-learn stop words,
    regex tokenizer, no lemmatisation), so we fix exactly those. Installing
    NLTK data (e.g. WordNet for the synonym metric) then cannot change results.
    """

    def _load_stop_words(self) -> set[str]:
        return set(ENGLISH_STOP_WORDS)

    def _load_lemmatizer(self):
        return None

    def _tokenize(self, text: str) -> list[str]:
        return re.findall(r"[a-z]+(?:-[a-z]+)?|\d+", text)


class CaptionTfidf:
    def __init__(self, ngram_range: tuple[int, int] = (1, 1), max_df: float = 0.85):
        self.preprocessor = PinnedCaptionPreprocessor(use_lemmatization=True)
        self.extractor = TfidfKeywordExtractor(top_k=10, ngram_range=tuple(ngram_range), max_df=max_df)
        self.fitted = False

    def preprocess(self, text: str) -> str:
        return " ".join(self.preprocessor.preprocess_text(text))

    def fit(self, documents: Sequence[str]) -> "CaptionTfidf":
        """Fit IDF on raw documents (e.g. the 5 captions of each pool image joined)."""
        self.extractor.fit([self.preprocess(d) for d in documents])
        self.fitted = True
        return self

    def to_dict(self) -> dict:
        """Fitted vocabulary + IDF weights (JSON-serialisable, for the demo app)."""
        v = self.extractor.vectorizer
        return {
            "ngram_range": list(v.ngram_range),
            "max_df": v.max_df,
            "vocabulary": {k: int(i) for k, i in v.vocabulary_.items()},
            "idf": [float(x) for x in v.idf_],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "CaptionTfidf":
        obj = cls(tuple(d["ngram_range"]), d["max_df"])
        v = obj.extractor.vectorizer
        v.vocabulary_ = dict(d["vocabulary"])
        v.idf_ = np.asarray(d["idf"], dtype=np.float64)
        obj.extractor.feature_names = v.get_feature_names_out()
        obj.fitted = True
        return obj

    def extract(self, text: str, top_k: int = 10) -> list[tuple[str, float]]:
        if not self.fitted:
            raise RuntimeError("call fit() first")
        row = self.extractor.vectorizer.transform([self.preprocess(text)])
        if row.nnz == 0:
            return []
        names = self.extractor.feature_names
        order = np.argsort(-row.data, kind="stable")
        out = []
        for pos in order:
            term = str(names[row.indices[pos]])
            if self.extractor._is_informative_term(term):
                out.append((term, round(float(row.data[pos]), 4)))
            if len(out) == top_k:
                break
        return out
