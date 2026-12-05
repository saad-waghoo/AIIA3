"""Fill the model-output cache for dev + test images (optionally only the first N test images).

    python scripts/precompute.py --config configs/eval.yaml [--limit 50]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from captionscope.config import load_config, pick_device  # noqa: E402
from captionscope.data import get_splits, image_path, load_coco_captions  # noqa: E402
from captionscope.pipeline import ModelHub, RawOutputStore  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/eval.yaml")
    ap.add_argument("--limit", type=int, default=None, help="only the first N test images")
    args = ap.parse_args()
    cfg = load_config(args.config)
    images = load_coco_captions(cfg)
    splits = get_splits(cfg, images)
    hub = ModelHub(cfg, pick_device(cfg["device"]))
    store = RawOutputStore(cfg)
    for split, ids in [("dev", splits["dev"]), ("test", splits["test"][: args.limit])]:
        store.fill(hub, [(i, image_path(cfg, images[i])) for i in ids], desc=split)
    print("cache complete")


if __name__ == "__main__":
    main()
