"""Export what the demo needs without the COCO data: TF-IDF weights and the CLIP
zero-shot vocabulary (fit-split captions), the hybrid settings tuned on dev, and
the trained re-ranker as plain JSON numbers.

    python scripts/export_demo_assets.py --config configs/eval.yaml

Reads tuned settings from results/run_meta.json and the re-ranker from
results/reranker.joblib (both written by the full evaluation run). Without them
the demo falls back to the CLIP hybrid with config defaults.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from captionscope.config import load_config, resolve  # noqa: E402
from captionscope.data import get_splits, load_coco_captions  # noqa: E402
from captionscope.eval.ground_truth import load_spacy  # noqa: E402
from captionscope.extract.tfidf import CaptionTfidf  # noqa: E402
from captionscope.methods.clip_zeroshot import build_vocabulary  # noqa: E402
from captionscope.methods.reranker import JsonLogisticModel, document_frequency  # noqa: E402

ASSETS = Path(__file__).resolve().parent.parent / "captionscope" / "app" / "assets.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/eval.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    images = load_coco_captions(cfg)
    splits = get_splits(cfg, images)
    fit = splits["fit"]
    fit_docs = [" ".join(images[i].captions) for i in fit]
    fit_caps = [images[i].captions for i in fit]
    max_df = cfg["methods"]["tfidf_max_df"]
    pos = cfg["ground_truth"]["pos"]
    nlp = load_spacy(cfg["ground_truth"]["spacy_model"])
    vocab = build_vocabulary(fit_caps, nlp, cfg["methods"]["zeroshot_vocab_size"], pos)
    meta_path = resolve(cfg["results_dir"]) / "run_meta.json"
    model_path = resolve(cfg["results_dir"]) / "reranker.joblib"
    reranker = None
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        hybrid = meta["hybrid_params"]
        source = "tuned on the COCO dev split"
        if model_path.exists() and "reranker" in meta:
            import joblib

            pipe = joblib.load(model_path)   # our own file, written by captionscope.eval.run
            reranker = {
                "model": JsonLogisticModel.from_pipeline(pipe).to_dict(),
                "threshold": meta["reranker"]["threshold"],
                "prior_df": document_frequency(fit_caps, nlp, pos),
                "n_fit": len(fit),
            }
    else:
        hybrid = {"prompt": cfg["methods"]["clip_prompt"], "agreement_weight": 0.0, "min_score": None}
        source = "config defaults (no evaluation run found)"
    assets = {
        "note": "Derived from MS COCO val2017 captions (CC BY 4.0), fit split only.",
        "hybrid_params": hybrid,
        "hybrid_params_source": source,
        "zeroshot_vocabulary": vocab,
        "zeroshot_prompt": cfg["methods"]["clip_prompt"],
        "tfidf_unigram": CaptionTfidf((1, 1), max_df).fit(fit_docs).to_dict(),
        "reranker": reranker,
    }
    ASSETS.write_text(json.dumps(assets))
    print(f"wrote {ASSETS} ({ASSETS.stat().st_size / 1e6:.1f} MB); hybrid params: {source}; "
          f"re-ranker: {'included' if reranker else 'not found'}")


if __name__ == "__main__":
    main()
