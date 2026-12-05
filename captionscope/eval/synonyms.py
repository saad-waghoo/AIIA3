"""Conservative WordNet synonym matching for the secondary ("soft") metrics.

Two words match if one appears among the lemma names of the other's MOST
FREQUENT WordNet sense (first synset) for any of noun / verb / adjective.
Examples: sofa <-> couch, bike <-> bicycle, tv <-> television.
Hypernyms are not used ("dog" does not match "animal"), and only the first
sense is used so rare senses cannot create false matches ("man" is not matched
to "piece" through the chess sense).
"""
from __future__ import annotations

import os
from functools import lru_cache

from captionscope.config import REPO_ROOT

NLTK_DIR = REPO_ROOT / "data" / "nltk_data"


def ensure_wordnet() -> None:
    import nltk

    if str(NLTK_DIR) not in nltk.data.path:
        nltk.data.path.insert(0, str(NLTK_DIR))
    try:
        nltk.data.find("corpora/wordnet")
        return
    except LookupError:
        pass
    # python.org builds on macOS may lack system CA certificates; use certifi's bundle
    try:
        import certifi

        os.environ.setdefault("SSL_CERT_FILE", certifi.where())
    except ImportError:
        pass
    NLTK_DIR.mkdir(parents=True, exist_ok=True)
    if not nltk.download("wordnet", download_dir=str(NLTK_DIR), quiet=True):
        raise RuntimeError("could not download WordNet; set eval.synonyms: false in the config")


@lru_cache(maxsize=100_000)
def synonyms(word: str) -> frozenset[str]:
    from nltk.corpus import wordnet as wn

    out = {word}
    for pos in (wn.NOUN, wn.VERB, wn.ADJ):
        senses = wn.synsets(word, pos=pos)
        if senses:
            out.update(n.lower().replace("_", " ") for n in senses[0].lemma_names())
    return frozenset(out)


def match(a: str, b: str) -> bool:
    return a == b or b in synonyms(a) or a in synonyms(b)


def any_match(word: str, vocabulary) -> bool:
    if word in vocabulary:
        return True
    syn = synonyms(word)
    return any(v in syn or word in synonyms(v) for v in vocabulary)
