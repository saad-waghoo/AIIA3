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


def make_splits(
    image_ids: list[int], n_test: int, n_dev: int, seed: int, n_train: int = 0
) -> dict[str, list[int]]:
    """Deterministic split: shuffle sorted ids with `seed`, then cut test | dev | train | fit.

    `pool` = train + fit (everything not in test or dev). `fit` captions are
    used only to fit TF-IDF weights and build the CLIP zero-shot vocabulary;
    `train` images train the learned re-ranker. No test or dev caption leaks
    into any method.
    """
    ids = sorted(image_ids)
    rng = random.Random(seed)
    rng.shuffle(ids)
    if n_test + n_dev + n_train > len(ids):
        raise ValueError("n_test + n_dev + n_train exceeds the number of images")
    pool = ids[n_test + n_dev :]
    return {
        "test": ids[:n_test],
        "dev": ids[n_test : n_test + n_dev],
        "pool": pool,
        "train": pool[:n_train],
        "fit": pool[n_train:],
    }


def get_splits(cfg: dict, images: dict[int, CocoImage]) -> dict[str, list[int]]:
    d = cfg["data"]
    return make_splits(list(images), d["n_test"], d["n_dev"], cfg["seed"], d.get("n_train", 0))


def load_flickr30k(cfg: dict) -> dict[str, CocoImage]:
    """Flickr30k 1k test split. Ids are strings "f30k-<flickr id>" so they can never
    collide with COCO ids in the shared model-output cache."""
    import csv

    f = cfg["flickr30k"]
    root = resolve(f["root"])
    path = root / f["captions_file"]
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: python scripts/download_flickr30k.py")
    images: dict[str, CocoImage] = {}
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            fid = "f30k-" + Path(row["filename"]).stem
            images[fid] = CocoImage(
                image_id=fid,
                file_name=row["filename"],
                captions=[c.strip() for c in json.loads(row["raw"])],
                license_id=-1,
                flickr_url="",
            )
    return images


def flickr_image_path(cfg: dict, img: CocoImage) -> Path:
    return resolve(cfg["flickr30k"]["root"]) / cfg["flickr30k"]["image_dir"] / img.file_name


def image_path(cfg: dict, img: CocoImage) -> Path:
    return resolve(cfg["data"]["root"]) / cfg["data"]["image_dir"] / img.file_name
