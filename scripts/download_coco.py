"""Download COCO val2017 captions and ONLY the images used for test + dev.

Usage:
    python scripts/download_coco.py --config configs/eval.yaml
    python scripts/download_coco.py --all-images      # whole val2017 zip (~780 MB)

What it downloads (into data/coco/, which is git-ignored):
  1. annotations_trainval2017.zip (~241 MB) from images.cocodataset.org; only
     captions_val2017.json is kept.
  2. The 1,000 test + 200 dev + 1,000 train images, one by one (~350 MB),
     from images.cocodataset.org/val2017/. The 2,800 "fit" images are not
     needed: methods only use their captions.

Licence: COCO annotations are CC BY 4.0 (cocodataset.org/#termsofuse). Images
belong to their Flickr owners under the licences listed in the annotation file;
see README for details.
"""
from __future__ import annotations

import argparse
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from captionscope.config import load_config, resolve  # noqa: E402
from captionscope.data import get_splits, image_path, load_coco_captions  # noqa: E402

ANN_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
IMG_URL = "http://images.cocodataset.org/val2017/{}"
VAL_ZIP_URL = "http://images.cocodataset.org/zips/val2017.zip"


def download(url: str, dest: Path, desc: str | None = None) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        with open(tmp, "wb") as f, tqdm(
            total=total, unit="B", unit_scale=True, desc=desc or dest.name, disable=desc is None
        ) as bar:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
                bar.update(len(chunk))
    tmp.rename(dest)


def ensure_captions(cfg: dict) -> None:
    root = resolve(cfg["data"]["root"])
    captions = root / cfg["data"]["captions_file"]
    if captions.exists():
        print(f"captions already present: {captions}")
        return
    zpath = root / "annotations_trainval2017.zip"
    if not zpath.exists():
        download(ANN_URL, zpath, desc="annotations zip")
    with zipfile.ZipFile(zpath) as z:
        member = "annotations/captions_val2017.json"
        z.extract(member, root)
    zpath.unlink()  # we only need the captions file
    print(f"wrote {captions}")


def ensure_images(cfg: dict, splits_to_fetch: list[str]) -> None:
    images = load_coco_captions(cfg)
    splits = get_splits(cfg, images)
    wanted = [images[i] for s in splits_to_fetch for i in splits[s]]
    missing = [img for img in wanted if not image_path(cfg, img).exists()]
    print(f"{len(wanted)} images needed, {len(missing)} missing")

    def fetch(img):
        download(IMG_URL.format(img.file_name), image_path(cfg, img))

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(tqdm(pool.map(fetch, missing), total=len(missing), desc="images"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/eval.yaml")
    ap.add_argument("--all-images", action="store_true", help="download the full val2017 zip")
    args = ap.parse_args()
    cfg = load_config(args.config)

    ensure_captions(cfg)
    if args.all_images:
        root = resolve(cfg["data"]["root"])
        zpath = root / "val2017.zip"
        download(VAL_ZIP_URL, zpath, desc="val2017 zip")
        with zipfile.ZipFile(zpath) as z:
            z.extractall(root)
        zpath.unlink()
    else:
        ensure_images(cfg, ["test", "dev", "train"])
    print("done")


if __name__ == "__main__":
    main()
