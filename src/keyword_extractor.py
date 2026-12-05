from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from src.utils import stringify_list


class TfidfKeywordExtractor:
    """Extract top-k keywords from preprocessed image documents using TF-IDF."""

    def __init__(
        self,
        top_k: int = 5,
        ngram_range: tuple[int, int] = (1, 1),
        min_df: int | float = 1,
        max_df: int | float = 0.85,
    ) -> None:
        self.top_k = top_k
        self.vectorizer = TfidfVectorizer(
            ngram_range=ngram_range,
            min_df=min_df,
            max_df=max_df,
            sublinear_tf=True,
        )
        self.feature_names: np.ndarray | None = None
        self.tfidf_matrix = None

    def fit(self, documents: Sequence[str]) -> "TfidfKeywordExtractor":
        """Fit the TF-IDF model on the corpus."""
        self.tfidf_matrix = self.vectorizer.fit_transform(documents)
        self.feature_names = self.vectorizer.get_feature_names_out()
        return self

    def extract_keywords(self, documents: Sequence[str]) -> tuple[list[list[str]], list[list[float]]]:
        """Fit TF-IDF and extract the top keywords for each document."""
        self.fit(documents)

        all_keywords: list[list[str]] = []
        all_scores: list[list[float]] = []

        for row_index in range(self.tfidf_matrix.shape[0]):
            keywords, scores = self._extract_from_row(row_index)
            all_keywords.append(keywords)
            all_scores.append(scores)

        return all_keywords, all_scores

    def _extract_from_row(self, row_index: int) -> tuple[list[str], list[float]]:
        row = self.tfidf_matrix.getrow(row_index)
        if row.nnz == 0:
            return [], []

        sorted_positions = np.argsort(row.data)[::-1]
        keywords: list[str] = []
        scores: list[float] = []

        for position in sorted_positions:
            feature_index = row.indices[position]
            term = str(self.feature_names[feature_index])
            score = float(row.data[position])

            if score <= 0:
                continue
            if not self._is_informative_term(term):
                continue

            keywords.append(term)
            scores.append(round(score, 4))

            if len(keywords) == self.top_k:
                break

        return keywords, scores

    @staticmethod
    def _is_informative_term(term: str) -> bool:
        parts = term.split()
        if any(len(part) < 2 for part in parts):
            return False
        if len(parts) > 1 and len(set(parts)) == 1:
            return False
        return True


def build_keyword_dataframe(
    base_df: pd.DataFrame,
    keywords: list[list[str]],
    scores: list[list[float]],
    model_name: str,
) -> pd.DataFrame:
    """Create a result dataframe that is easy to inspect and save."""
    result_df = base_df.copy()
    result_df["model"] = model_name
    result_df["keyword_list"] = keywords
    result_df["keyword_score_list"] = scores
    result_df["original_caption_list"] = result_df["original_captions"]
    result_df["original_captions"] = result_df["original_caption_list"].apply(stringify_list)
    result_df["processed_captions"] = result_df["processed_caption_list"].apply(stringify_list)
    result_df["top_5_keywords"] = [stringify_list(items, separator=", ") for items in keywords]
    result_df["keyword_scores"] = [
        stringify_list(
            [f"{keyword}:{score:.4f}" for keyword, score in zip(doc_keywords, doc_scores)],
            separator=", ",
        )
        for doc_keywords, doc_scores in zip(keywords, scores)
    ]

    selected_columns = [
        "image_id",
        "caption_count",
        "original_captions",
        "processed_captions",
        "processed_text",
        "top_5_keywords",
        "keyword_scores",
        "model",
        "original_caption_list",
        "processed_caption_list",
        "keyword_list",
        "keyword_score_list",
    ]
    return result_df[selected_columns]
