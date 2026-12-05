"""Download the Flickr30k 1k test split (Karpathy split) used as a second test set.

    python scripts/download_flickr30k.py --config configs/eval.yaml

Source: Hugging Face mirror nlphuji/flickr_1k_test_image_text_retrieval
(images zip ~142 MB + caption CSV). Into data/flickr30k/ (git-ignored).

Licence: Flickr30k (Young et al., TACL 2014). The images come from Flickr and
their use must follow the Flickr Terms of Use; the dataset authors provide them
for non-commercial research and educational purposes only. See README.
"""
from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from captionscope.config import load_config, resolve  # noqa: E402

REPO = "nlphuji/flickr_1k_test_image_text_retrieval"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/eval.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)["flickr30k"]
    root = resolve(cfg["root"])
    root.mkdir(parents=True, exist_ok=True)
    from huggingface_hub import hf_hub_download

    hf_hub_download(REPO, cfg["captions_file"], repo_type="dataset", local_dir=root)
    img_dir = root / cfg["image_dir"]
    if img_dir.exists() and len(list(img_dir.glob("*.jpg"))) >= 1000:
        print("images already present")
        return
    zpath = Path(hf_hub_download(REPO, "images_flickr_1k_test.zip", repo_type="dataset", local_dir=root))
    img_dir.mkdir(exist_ok=True)
    with zipfile.ZipFile(zpath) as z:
        for name in z.namelist():
            if not name.lower().endswith(".jpg") or name.startswith("__MACOSX"):
                continue
            dest = (img_dir / Path(name).name).resolve()
            if dest.parent != img_dir.resolve():   # guard against path traversal
                continue
            dest.write_bytes(z.read(name))
    zpath.unlink()
    print(f"{len(list(img_dir.glob('*.jpg')))} images in {img_dir}")


if __name__ == "__main__":
    main()
