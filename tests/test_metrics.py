import math

import numpy as np
import pytest

from captionscope.eval.ground_truth import build_ground_truth, load_spacy
from captionscope.eval.metrics import (
    bootstrap_ci,
    f1,
    hallucination_rate,
    image_metrics,
    judge_keywords,
    make_lemmatizer,
    paired_bootstrap_diff,
    precision_at_k,
    recall_at_k,
)

CAPTIONS = [
    "A brown dog runs across a grassy field.",
    "Dog running on the grass with a frisbee.",
    "A brown dog is playing in a field.",
    "A puppy chasing a red frisbee outside.",
    "A dog catches a frisbee in the park.",
]


@pytest.fixture(scope="module")
def setup():
    nlp = load_spacy()
    gt = build_ground_truth(1, CAPTIONS, nlp)
    return gt, make_lemmatizer(nlp)


def test_ground_truth_fixture(setup):
    gt, _ = setup
    assert {"dog", "frisbee", "brown", "field", "run"} <= gt.supported
    assert "park" not in gt.supported and "puppy" not in gt.supported


def test_judgements(setup):
    gt, lem = setup
    j = judge_keywords(["dogs", "frisbee", "park", "cat", "dog", "brown dog", "running"], gt, lem)
    by = {x.keyword: x for x in j}
    assert by["dogs"].correct and not by["dogs"].hallucinated
    assert by["frisbee"].correct
    assert not by["park"].correct and not by["park"].hallucinated   # mentioned once
    assert not by["cat"].correct and by["cat"].hallucinated
    assert by["dog"].duplicate and not by["dog"].correct            # repeat of "dogs"
    assert by["brown dog"].correct                                  # both words supported
    assert by["running"].correct                                    # maps to lemma "run"


def test_phrase_partial_support_is_wrong(setup):
    gt, lem = setup
    (x,) = judge_keywords(["red dog"], gt, lem)
    assert not x.correct                       # "red" appears only once
    assert x.hallucinated                      # "red" and "dog" never in the same caption
    (y,) = judge_keywords(["red frisbee"], gt, lem)
    assert not y.hallucinated                  # one caption says "red frisbee"


def test_precision_recall_f1(setup):
    gt, lem = setup
    j = judge_keywords(["dog", "frisbee", "cat", "field"], gt, lem)
    assert precision_at_k(j, 5) == pytest.approx(3 / 5)
    assert precision_at_k(j, 10) == pytest.approx(3 / 10)   # missing slots count as wrong
    r = recall_at_k(j, gt.supported, 10)
    assert r == pytest.approx(3 / len(gt.supported))
    assert f1(0.5, 0.5) == pytest.approx(0.5)
    assert f1(0.0, 0.0) == 0.0
    assert math.isnan(recall_at_k(j, set(), 10))


def test_hallucination_rate(setup):
    gt, lem = setup
    j = judge_keywords(["dog", "cat", "car", "grass"], gt, lem)
    assert hallucination_rate(j, 10) == pytest.approx(2 / 4)
    assert math.isnan(hallucination_rate([], 10))


def test_image_metrics_keys(setup):
    gt, lem = setup
    m = image_metrics(judge_keywords(["dog"], gt, lem), gt)
    assert set(m) == {"P@5", "P@10", "R@10", "F1@10", "halluc", "n_returned", "P(ret)", "F1(ret)"}
    assert m["n_returned"] == 1


def test_bootstrap():
    mean, lo, hi = bootstrap_ci([1.0] * 50)
    assert mean == lo == hi == 1.0
    vals = np.random.default_rng(0).random(500)
    mean, lo, hi = bootstrap_ci(vals)
    assert lo < mean < hi
    assert bootstrap_ci([1.0, math.nan, 0.0])[0] == pytest.approx(0.5)
    d, dlo, dhi = paired_bootstrap_diff([1, 1, 1, math.nan], [0, 0, 0, 1])
    assert d == dlo == dhi == 1.0


def test_stop_word_keyword_is_mentioned_not_hallucinated():
    nlp = load_spacy()
    gt = build_ground_truth(2, ["Various dishes of food on a table.", "Plates of various foods."], nlp)
    (x,) = judge_keywords(["various"], gt, make_lemmatizer(nlp))
    assert not x.correct              # stop words can never be supported keywords
    assert not x.hallucinated         # but a caption does say it
    (y,) = judge_keywords(["several"], gt, make_lemmatizer(nlp))
    assert y.hallucinated


def test_returned_set_metrics(setup):
    gt, lem = setup
    m = image_metrics(judge_keywords(["dog", "frisbee", "cat"], gt, lem), gt)
    assert m["P(ret)"] == pytest.approx(2 / 3)
    assert m["P@10"] == pytest.approx(2 / 10)
    assert m["F1(ret)"] == pytest.approx(f1(2 / 3, m["R@10"]))


def test_synonym_metrics():
    from captionscope.eval.synonyms import ensure_wordnet, match

    ensure_wordnet()
    assert match("sofa", "couch") and match("bicycle", "bike")
    assert not match("dog", "animal")      # no hypernyms
    nlp = load_spacy()
    caps = ["A cat sleeping on a couch.", "A grey cat on the couch.", "Cat napping on a sofa cushion."]
    gt = build_ground_truth(3, caps, nlp)
    assert "couch" in gt.supported and "sofa" not in gt.supported
    j = judge_keywords(["sofa", "couch", "cat", "dog"], gt, make_lemmatizer(nlp), use_synonyms=True)
    by = {x.keyword: x for x in j}
    assert by["sofa"].correct_syn and not by["sofa"].correct     # synonym only
    assert not by["couch"].correct_syn                           # repeats "sofa"'s match
    assert by["couch"].correct                                   # but exact metric still counts it
    assert by["dog"].hallucinated and by["dog"].hallucinated_syn
    m = image_metrics(j, gt, synonyms=True)
    assert m["P@5_syn"] == pytest.approx(2 / 5)
    assert m["P@5"] == pytest.approx(2 / 5)


def test_synonym_metric_never_stricter_for_phrases():
    from captionscope.eval.synonyms import ensure_wordnet

    ensure_wordnet()
    nlp = load_spacy()
    caps = ["A red bus on a city street.", "A red bus parked on the street.", "A bus in the city."]
    gt = build_ground_truth(4, caps, nlp)
    j = judge_keywords(["bus", "red bus", "street", "bus"], gt, make_lemmatizer(nlp), use_synonyms=True)
    assert [x.correct for x in j] == [True, True, True, False]
    assert [x.correct_syn for x in j] == [x.correct for x in j]   # same as exact here
