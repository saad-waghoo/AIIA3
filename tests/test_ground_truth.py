import pytest

from captionscope.data import make_splits
from captionscope.eval.ground_truth import build_ground_truth, build_ground_truth_many, load_spacy


@pytest.fixture(scope="module")
def nlp():
    return load_spacy("en_core_web_sm")


CAPTIONS = [
    "A man riding a wave on top of a surfboard.",
    "A surfer rides a large wave in the ocean.",
    "A man on a surfboard riding a big wave.",
    "Person surfing on a white wave.",
    "A surfer in a black wetsuit catches a wave.",
]


def test_supported_requires_two_captions(nlp):
    gt = build_ground_truth(1, CAPTIONS, nlp, min_support=2)
    assert "wave" in gt.supported           # all 5 captions
    assert "surfboard" in gt.supported      # 2 captions
    assert "man" in gt.supported            # 2 captions
    assert "ride" in gt.supported           # riding / rides -> ride
    assert "ocean" not in gt.supported      # only 1 caption
    assert "wetsuit" not in gt.supported    # only 1 caption
    assert gt.support_counts["wave"] == 5


def test_stop_words_and_function_words_excluded(nlp):
    gt = build_ground_truth(1, CAPTIONS, nlp)
    for w in ["a", "on", "of", "the", "in", "top"]:
        assert w not in gt.supported


def test_min_support_one_includes_everything(nlp):
    gt = build_ground_truth(1, CAPTIONS, nlp, min_support=1)
    assert {"ocean", "wetsuit"} <= gt.supported


def test_mentions_and_canon(nlp):
    gt = build_ground_truth(1, CAPTIONS, nlp)
    assert gt.mentioned_anywhere(["ocean"])
    assert gt.mentioned_anywhere(["black", "wetsuit"])
    assert not gt.mentioned_anywhere(["dog"])
    assert not gt.mentioned_anywhere(["ocean", "wetsuit"])  # never in the SAME caption
    assert gt.canon("riding") == "ride"
    assert gt.canon("surfboard") == "surfboard"


def test_batch_matches_single(nlp):
    other = ["A dog runs on the grass.", "Two dogs play in a grassy field."]
    many = build_ground_truth_many([(1, CAPTIONS), (2, other)], nlp)
    assert many[1].supported == build_ground_truth(1, CAPTIONS, nlp).supported
    assert "dog" in many[2].supported


def test_splits_are_deterministic_and_disjoint():
    ids = list(range(5000))
    a = make_splits(ids, 1000, 200, seed=42)
    b = make_splits(list(reversed(ids)), 1000, 200, seed=42)
    assert a == b
    assert len(a["test"]) == 1000 and len(a["dev"]) == 200 and len(a["pool"]) == 3800
    assert not set(a["test"]) & set(a["dev"])
    assert not (set(a["test"]) | set(a["dev"])) & set(a["pool"])
    assert make_splits(ids, 1000, 200, seed=7)["test"] != a["test"]


def test_train_split_is_carved_from_pool():
    ids = list(range(5000))
    a = make_splits(ids, 1000, 200, seed=42)
    b = make_splits(ids, 1000, 200, seed=42, n_train=1000)
    assert a["test"] == b["test"] and a["dev"] == b["dev"] and a["pool"] == b["pool"]
    assert len(b["train"]) == 1000 and len(b["fit"]) == 2800
    assert not set(b["train"]) & set(b["fit"])
    assert set(b["train"]) | set(b["fit"]) == set(b["pool"])
