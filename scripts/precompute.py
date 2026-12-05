"""Fill the model-output cache for dev, test, train and Flickr30k images.

    python scripts/precompute.py --config configs/eval.yaml [--limit 50]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from captionscope.config import load_config, pick_device  # noqa: E402
from captionscope.data import (  # noqa: E402
    flickr_image_path,
    get_splits,
    image_path,
    load_coco_captions,
    load_flickr30k,
)
from captionscope.pipeline import ModelHub, RawOutputStore  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/eval.yaml")
    ap.add_argument("--limit", type=int, default=None, help="only the first N test images")
    ap.add_argument("--splits", default="dev,test,train,flickr30k")
    args = ap.parse_args()
    cfg = load_config(args.config)
    images = load_coco_captions(cfg)
    splits = get_splits(cfg, images)
    hub = ModelHub(cfg, pick_device(cfg["device"]))
    store = RawOutputStore(cfg)
    wanted = args.splits.split(",")
    for split in ["dev", "test", "train"]:
        if split in wanted:
            ids = splits[split][: args.limit] if split == "test" else splits[split]
            store.fill(hub, [(i, image_path(cfg, images[i])) for i in ids], desc=split)
    if "flickr30k" in wanted:
        f30k = load_flickr30k(cfg)
        store.fill(hub, [(i, flickr_image_path(cfg, f30k[i])) for i in sorted(f30k)], desc="flickr30k")
    print("cache complete")


if __name__ == "__main__":
    main()
