"""Assemble a ready-to-upload Hugging Face Space in dist/space/.

    python scripts/export_demo_assets.py      # first: tuned settings + re-ranker
    python scripts/build_space.py

The folder contains only what the demo needs (no data, no results, no tests),
a CPU-friendly requirements.txt and a README.md whose YAML header tells Spaces
how to run it. Upload the folder's contents to a new Gradio Space; see
docs/DEPLOY.md for click-by-click steps.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "dist" / "space"

RUNTIME_PACKAGES = [
    "torch", "transformers", "accelerate", "sentence-transformers", "keybert", "spacy",
    "en_core_web_sm", "nltk", "scikit-learn", "numpy", "pandas", "pillow", "PyYAML",
    "requests", "tqdm", "gradio",
]

SPACE_README = """---
title: CaptionScope
emoji: 🔎
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: {gradio}
python_version: "3.11"
app_file: app.py
pinned: false
short_description: Ranked keywords for any photo, five methods side by side
---

# CaptionScope demo

Upload a photo and get ranked keywords with a confidence for each word, next to
four other methods (BLIP + TF-IDF, Florence-2, CLIP zero-shot, CLIP hybrid).
Uploads are processed in memory and are not stored.

Models: BLIP base (Salesforce), Florence-2 base (Microsoft), CLIP ViT-B/32
(OpenAI), all-MiniLM-L6-v2. Settings and the confidence model were fitted on
MS COCO val2017 captions (CC BY 4.0). Example photos: Flickr Commons via
MS COCO, no known copyright restrictions (see captionscope/app/examples/CREDITS.md).
"""


def main():
    assets = ROOT / "captionscope" / "app" / "assets.json"
    if not assets.exists():
        raise SystemExit("captionscope/app/assets.json missing: run scripts/export_demo_assets.py first")
    meta = json.loads(assets.read_text())
    if not meta.get("reranker"):
        print("warning: assets.json has no trained re-ranker; the Space will show the CLIP hybrid as main panel")

    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store")
    shutil.copytree(ROOT / "captionscope", OUT / "captionscope", ignore=ignore)
    shutil.copytree(ROOT / "src", OUT / "src", ignore=ignore)
    (OUT / "configs").mkdir()
    shutil.copy(ROOT / "configs" / "eval.yaml", OUT / "configs" / "eval.yaml")
    shutil.copy(ROOT / "app.py", OUT / "app.py")

    reqs, gradio_version = [], None
    for line in (ROOT / "requirements.txt").read_text().splitlines():
        name = line.split("==")[0].split(" @ ")[0].strip()
        if name in RUNTIME_PACKAGES:
            reqs.append(line)
            if name == "gradio":
                gradio_version = line.split("==")[1]
    (OUT / "requirements.txt").write_text("\n".join(reqs) + "\n")
    (OUT / "README.md").write_text(SPACE_README.format(gradio=gradio_version))
    n = sum(1 for p in OUT.rglob("*") if p.is_file())
    size = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file()) / 1e6
    print(f"built {OUT} ({n} files, {size:.1f} MB)")


if __name__ == "__main__":
    main()
