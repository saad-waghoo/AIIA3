import pytest

from captionscope.extract.spacy_keywords import SpacyKeywords
from captionscope.extract.tfidf import CaptionTfidf

POOL = [
    "a man riding a surfboard on a wave",
    "a dog playing with a frisbee in a park",
    "a plate of food with broccoli and rice",
    "a man riding a horse on a beach",
    "a cat sleeping on a couch",
    "a red bus driving down a city street",
]


def test_tfidf_ranks_rare_words_first():
    tf = CaptionTfidf(ngram_range=(1, 1), max_df=1.0).fit(POOL)
    kws = tf.extract("a man riding a red bus", top_k=10)
    words = [w for w, _ in kws]
    assert set(words) <= {"man", "riding", "ride", "red", "bus"}
    assert "bus" in words and "red" in words
    # "man" appears in 2 pool docs, "bus" in 1 -> bus gets a higher IDF weight
    assert words.index("bus") < words.index("man")
    scores = [s for _, s in kws]
    assert scores == sorted(scores, reverse=True)
    assert "a" not in words


def test_tfidf_unknown_words_and_empty():
    tf = CaptionTfidf().fit(POOL)
    assert tf.extract("zebra giraffe") == []      # out of vocabulary
    assert tf.extract("") == []


def test_tfidf_bigrams():
    tf = CaptionTfidf(ngram_range=(1, 2), max_df=1.0).fit(POOL)
    words = [w for w, _ in tf.extract("a red bus driving down a street", top_k=10)]
    assert any(" " in w for w in words)


def test_tfidf_requires_fit():
    with pytest.raises(RuntimeError):
        CaptionTfidf().extract("a dog")


def test_spacy_keywords_order_and_lemmas():
    sk = SpacyKeywords()
    out = sk.extract("Two dogs are running on the green grass with dogs nearby.")
    assert out[0] == "dog"
    assert "run" in out and "green" in out and "grass" in out
    assert out.count("dog") == 1
    for stop in ["are", "on", "the", "two", "with"]:
        assert stop not in out
    assert sk.lemma("Dogs") == "dog"
    assert sk.lemma("the") == "the"


def test_tfidf_roundtrip_serialisation():
    import json

    tf = CaptionTfidf(ngram_range=(1, 1), max_df=1.0).fit(POOL)
    tf2 = CaptionTfidf.from_dict(json.loads(json.dumps(tf.to_dict())))
    text = "a man riding a red bus near a cat"
    assert tf.extract(text) == tf2.extract(text)
