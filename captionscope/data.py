"""COCO captions loading and the fixed test / dev / pool split."""
from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

from captionscope.config import resolve


@dataclass
class CocoImage:
    image_id: int
    file_name: str
    captions: list[str]
    license_id: int
    flickr_url: str


def load_coco_captions(cfg: dict) -> dict[int, CocoImage]:
    data_cfg = cfg["data"]
    path = resolve(data_cfg["root"]) / data_cfg["captions_file"]
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run: python scripts/download_coco.py --config configs/eval.yaml"
        )
    with open(path) as f:
        raw = json.load(f)
    images: dict[int, CocoImage] = {}
    for img in raw["images"]:
        images[img["id"]] = CocoImage(
            image_id=img["id"],
            file_name=img["file_name"],
            captions=[],
            license_id=img.get("license", -1),
            flickr_url=img.get("flickr_url", ""),
        )
    for ann in raw["annotations"]:
        images[ann["image_id"]].captions.append(ann["caption"].strip())
    return images


def make_splits(image_ids: list[int], n_test: int, n_dev: int, seed: int) -> dict[str, list[int]]:
    """Deterministic split: shuffle sorted ids with `seed`, then cut test | dev | pool.

    The pool (everything else) is only used to fit TF-IDF weights and to build
    the CLIP zero-shot vocabulary, so no test or dev captions leak into any method.
    """
    ids = sorted(image_ids)
    rng = random.Random(seed)
    rng.shuffle(ids)
    if n_test + n_dev > len(ids):
        raise ValueError("n_test + n_dev exceeds the number of images")
    return {
        "test": ids[:n_test],
        "dev": ids[n_test : n_test + n_dev],
        "pool": ids[n_test + n_dev :],
    }


def get_splits(cfg: dict, images: dict[int, CocoImage]) -> dict[str, list[int]]:
    d = cfg["data"]
    return make_splits(list(images), d["n_test"], d["n_dev"], cfg["seed"])


def image_path(cfg: dict, img: CocoImage) -> Path:
    return resolve(cfg["data"]["root"]) / cfg["data"]["image_dir"] / img.file_name
