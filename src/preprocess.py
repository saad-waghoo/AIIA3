from __future__ import annotations

import re

import nltk
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


def download_nltk_resources() -> None:
    """Check for NLTK resources without forcing network downloads."""
    return None


class CaptionPreprocessor:
    """Clean Flickr8k captions before TF-IDF keyword extraction."""

    def __init__(self, use_lemmatization: bool = True) -> None:
        download_nltk_resources()

        self.use_lemmatization = use_lemmatization
        self.stop_words = self._load_stop_words()
        self.lemmatizer = self._load_lemmatizer() if use_lemmatization else None
        self.valid_token_pattern = re.compile(r"^[a-z]+(?:-[a-z]+)?$")

    def preprocess_text(self, text: str) -> list[str]:
        """Apply the text cleaning pipeline and return normalized tokens."""
        normalized_text = text.lower()
        normalized_text = re.sub(r"[^a-z0-9\s-]", " ", normalized_text)
        tokens = self._tokenize(normalized_text)

        cleaned_tokens = []
        for token in tokens:
            token = token.strip("-")

            if not token:
                continue
            if token in self.stop_words:
                continue
            if token.isdigit():
                continue
            if len(token) < 2:
                continue
            if not self.valid_token_pattern.fullmatch(token):
                continue

            if self.lemmatizer is not None:
                token = self.lemmatizer.lemmatize(token)

            if token in self.stop_words:
                continue

            cleaned_tokens.append(token)

        return cleaned_tokens

    def preprocess_image_documents(self, image_documents_df: pd.DataFrame) -> pd.DataFrame:
        """Preprocess captions for every image and build a document-level text field."""
        processed_df = image_documents_df.copy()
        processed_df["processed_caption_list"] = processed_df["original_captions"].apply(
            self._preprocess_caption_list
        )
        processed_df["processed_text"] = processed_df["processed_caption_list"].apply(" ".join)
        return processed_df

    def _preprocess_caption_list(self, captions: list[str]) -> list[str]:
        processed_captions = []

        for caption in captions:
            cleaned_tokens = self.preprocess_text(caption)
            cleaned_caption = " ".join(cleaned_tokens)
            if cleaned_caption:
                processed_captions.append(cleaned_caption)

        return processed_captions

    def _load_stop_words(self) -> set[str]:
        """Load NLTK stopwords when available, otherwise fall back safely."""
        try:
            return set(stopwords.words("english"))
        except LookupError:
            return set(ENGLISH_STOP_WORDS)

    def _load_lemmatizer(self) -> WordNetLemmatizer | None:
        """Use WordNet lemmatization only when the corpus is available."""
        try:
            nltk.data.find("corpora/wordnet")
            nltk.data.find("corpora/omw-1.4")
            return WordNetLemmatizer()
        except LookupError:
            return None

    def _tokenize(self, text: str) -> list[str]:
        """Use NLTK tokenization when available, otherwise a regex fallback."""
        try:
            return word_tokenize(text)
        except LookupError:
            return re.findall(r"[a-z]+(?:-[a-z]+)?|\d+", text)
