import numpy as np

from captionscope.extract.spacy_keywords import SpacyKeywords
from captionscope.methods.base import dedupe
from captionscope.methods.clip_zeroshot import build_vocabulary
from captionscope.methods.hybrid import Hybrid, HybridParams
from captionscope.methods.vlm import FlorenceKeywords, od_labels_by_area
from captionscope.pipeline import RawOutputs


class FakeClip:
    """Scores keywords from a fixed table, ignoring the image."""

    def __init__(self, table):
        self.table = table

    def score(self, image_emb, keywords, prompt="{}"):
        return np.array([self.table.get(k, 0.1) for k in keywords])


RAW = RawOutputs(
    image_id=1,
    blip_caption="a dog sitting on a couch",
    florence_objects=[{"label": "dog", "area": 0.3}, {"label": "pillow", "area": 0.05},
                      {"label": "couch", "area": 0.4}, {"label": "pillow", "area": 0.05}],
    florence_caption="A brown dog is lying on a grey sofa next to pillows.",
    clip_image=np.zeros(4),
)


def test_dedupe_by_lemma():
    sk = SpacyKeywords()
    out = dedupe([("dogs", 1.0), ("dog", 0.9), ("cats", 0.5)], sk.lemma, top_k=10)
    assert out == [("dog", 1.0), ("cat", 0.5)]


def test_od_labels_by_total_area():
    assert od_labels_by_area(RAW.florence_objects) == ["couch", "dog", "pillow"]


def test_florence_keywords_objects_first():
    kws = [k for k, _ in FlorenceKeywords(SpacyKeywords()).predict(RAW)]
    assert kws[:3] == ["couch", "dog", "pillow"]
    assert "sofa" in kws and kws.count("dog") == 1


def test_hybrid_reranks_by_clip_and_agreement():
    clip = FakeClip({"dog": 0.30, "couch": 0.25, "sofa": 0.26, "grey": 0.12, "pillow": 0.20})
    h = Hybrid(clip, SpacyKeywords(), params=HybridParams("{}", 0.0, None))
    cands = {c.keyword: c for c in h.candidates(RAW)}
    assert cands["dog"].sources == {"captioner", "vlm_objects", "vlm_caption"}
    assert cands["sofa"].sources == {"vlm_caption"}
    kws = [k for k, _ in h.predict(RAW)]
    assert kws[:3] == ["dog", "sofa", "couch"]
    # an agreement bonus lifts "couch" (2 sources) above "sofa" (1 source)
    h.params = HybridParams("{}", 0.02, None)
    assert [k for k, _ in h.predict(RAW)][:3] == ["dog", "couch", "sofa"]
    # threshold drops low-scoring candidates
    h.params = HybridParams("{}", 0.0, 0.2)
    assert set(k for k, _ in h.predict(RAW)) == {"dog", "sofa", "couch", "pillow"}


def test_hybrid_without_clip_uses_agreement():
    h = Hybrid(FakeClip({}), SpacyKeywords(), use_clip=False)
    kws = [k for k, s in h.predict(RAW)]
    assert kws[0] == "dog"            # proposed by all three sources
    assert "clip_image" not in h.stages


def test_build_vocabulary_counts_images_not_mentions():
    sk = SpacyKeywords()
    pool = [["a dog and a dog", "dog dog dog"], ["a cat on a mat", "a dog"], ["a cat"]]
    vocab = build_vocabulary(pool, sk.nlp, size=2, pos=("NOUN",))
    assert vocab == ["cat", "dog"]    # both in 2 images; alphabetical tie-break
