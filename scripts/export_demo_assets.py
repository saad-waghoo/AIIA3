"""Export what the demo needs without the COCO data: TF-IDF weights fitted on the
pool captions, the CLIP zero-shot vocabulary, and the hybrid settings tuned on dev.

    python scripts/export_demo_assets.py --config configs/eval.yaml

Reads tuned hybrid settings from results/run_meta.json (written by the full
evaluation run); falls back to the config defaults if that file does not exist.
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

ASSETS = Path(__file__).resolve().parent.parent / "captionscope" / "app" / "assets.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/eval.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    images = load_coco_captions(cfg)
    splits = get_splits(cfg, images)
    pool_docs = [" ".join(images[i].captions) for i in splits["pool"]]
    max_df = cfg["methods"]["tfidf_max_df"]
    nlp = load_spacy(cfg["ground_truth"]["spacy_model"])
    vocab = build_vocabulary([images[i].captions for i in splits["pool"]], nlp,
                             cfg["methods"]["zeroshot_vocab_size"], cfg["ground_truth"]["pos"])
    meta_path = resolve(cfg["results_dir"]) / "run_meta.json"
    if meta_path.exists():
        hybrid = json.loads(meta_path.read_text())["hybrid_params"]
        source = str(meta_path.relative_to(resolve(".")))
    else:
        hybrid = {"prompt": cfg["methods"]["clip_prompt"], "agreement_weight": 0.0, "min_score": None}
        source = "config defaults (no evaluation run found)"
    assets = {
        "note": "Derived from MS COCO val2017 captions (CC BY 4.0), pool split only.",
        "hybrid_params": hybrid,
        "hybrid_params_source": source,
        "zeroshot_vocabulary": vocab,
        "zeroshot_prompt": cfg["methods"]["clip_prompt"],
        "tfidf_unigram": CaptionTfidf((1, 1), max_df).fit(pool_docs).to_dict(),
    }
    ASSETS.write_text(json.dumps(assets))
    print(f"wrote {ASSETS} ({ASSETS.stat().st_size / 1e6:.1f} MB); hybrid params from {source}")


if __name__ == "__main__":
    main()
