import numpy as np
import pytest

from captionscope.eval.calibration import PlattScaler, brier, ece, reliability
from captionscope.extract.spacy_keywords import SpacyKeywords
from captionscope.methods.hybrid import Hybrid, HybridParams
from captionscope.methods.reranker import FEATURES, LearnedReranker
from captionscope.pipeline import RawOutputs


def test_ece_and_brier():
    assert ece([0.9, 0.9, 0.1, 0.1], [1, 1, 0, 0]) == pytest.approx(0.1)
    assert ece([1.0, 0.0], [1, 0]) == 0.0
    assert brier([1.0, 0.0], [1, 0]) == 0.0
    assert brier([0.5, 0.5], [1, 0]) == pytest.approx(0.25)
    rows = reliability([0.05, 0.95, 0.96], [0, 1, 0], n_bins=10)
    assert [r["n"] for r in rows] == [1, 2]


def test_platt_scaler_is_monotone_and_calibrates():
    rng = np.random.default_rng(0)
    s = rng.uniform(0.15, 0.35, 4000)
    p_true = 1 / (1 + np.exp(-(s - 0.25) * 40))
    y = rng.random(4000) < p_true
    cal = PlattScaler().fit(s, y)
    out = cal(np.array([0.2, 0.25, 0.3]))
    assert out[0] < out[1] < out[2]
    assert ece(cal(s), y) < 0.03


class FakeClip:
    def score(self, image_emb, keywords, prompt="{}"):
        table = {"dog": 0.32, "couch": 0.28, "sofa": 0.27, "pillow": 0.2, "brown": 0.22, "grey": 0.15, "lie": 0.18,
                 "sit": 0.2, "next": 0.1}
        return np.array([table.get(k, 0.12) for k in keywords])


RAW = RawOutputs(
    image_id=1,
    blip_caption="a dog sitting on a couch",
    florence_objects=[{"label": "dog", "area": 0.3}, {"label": "couch", "area": 0.4}],
    florence_caption="A brown dog is lying on a grey sofa next to pillows.",
    florence_short="A dog lying on a couch.",
    clip_image=np.zeros(4),
)


def make_reranker(**kw):
    sk = SpacyKeywords()
    base = Hybrid(FakeClip(), sk, params=HybridParams("{}", 0.0, None),
                  sources=("captioner", "vlm_objects", "vlm_caption", "vlm_short"))
    return LearnedReranker(base, {"dog": 500, "couch": 200}, 2800, sk.nlp, **kw)


def test_reranker_features_shape_and_sources():
    rr = make_reranker()
    cands, X = rr.scored_candidates(RAW)
    assert X.shape == (len(cands), len(FEATURES))
    by = {c.keyword: row for c, row in zip(cands, X)}
    i = FEATURES.index
    assert by["dog"][i("n_sources")] == 4
    assert by["sofa"][i("src_caption")] == 1 and by["sofa"][i("src_objects")] == 0
    assert by["couch"][i("sqrt_od_area")] == pytest.approx(0.4 ** 0.5)
    assert by["dog"][i("log_prior_df")] > by["sofa"][i("log_prior_df")]


def test_reranker_fit_predict_and_adaptive():
    rr = make_reranker()
    cands, X = rr.scored_candidates(RAW)
    y = np.array([c.keyword in {"dog", "couch"} for c in cands], int)
    rr.fit(np.vstack([X] * 5), np.concatenate([y] * 5), C=10.0)
    top = [k for k, _ in rr.predict(RAW, top_k=10)]
    assert set(top[:2]) == {"dog", "couch"}
    probs = [p for _, p in rr.predict(RAW)]
    assert probs == sorted(probs, reverse=True) and all(0 <= p <= 1 for p in probs)
    rr.adaptive, rr.threshold = True, 0.99
    assert len(rr.predict(RAW)) >= 1                     # never empty
    rr.threshold = 0.5
    assert {k for k, _ in rr.predict(RAW)} <= {"dog", "couch", *top[:4]}


def test_json_model_matches_sklearn_pipeline():
    from captionscope.methods.reranker import JsonLogisticModel

    rr = make_reranker()
    cands, X = rr.scored_candidates(RAW)
    y = np.array([c.keyword in {"dog", "couch"} for c in cands], int)
    rr.fit(np.vstack([X] * 5), np.concatenate([y] * 5), C=1.0)
    jm = JsonLogisticModel.from_dict(JsonLogisticModel.from_pipeline(rr.model).to_dict())
    assert np.allclose(jm.predict_proba(X), rr.model.predict_proba(X))
