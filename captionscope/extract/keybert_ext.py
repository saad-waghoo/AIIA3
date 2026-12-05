"""KeyBERT keyword extraction (MiniLM sentence embeddings)."""
from __future__ import annotations


class KeyBertExtractor:
    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: str = "cpu",
        ngram_range: tuple[int, int] = (1, 1),
    ):
        from keybert import KeyBERT
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.ngram_range = tuple(ngram_range)
        self.kw_model = KeyBERT(model=SentenceTransformer(model_name, device=device))

    def extract(self, text: str, top_k: int = 10) -> list[tuple[str, float]]:
        if not text.strip():
            return []
        try:
            res = self.kw_model.extract_keywords(
                text, keyphrase_ngram_range=self.ngram_range, stop_words="english", top_n=top_k
            )
        except ValueError:  # only stop words left in the text
            return []
        return [(k, round(float(s), 4)) for k, s in res]
