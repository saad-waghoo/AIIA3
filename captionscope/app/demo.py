"""Gradio demo: upload an image -> keywords from each method side by side, with CLIP scores.

Run locally:   python -m captionscope.app.demo
On HF Spaces:  the repo-root app.py imports build_demo() from here.

Privacy: uploads are processed in memory and never written by this app. Gradio
itself keeps a temporary copy of each upload; `delete_cache` below removes
those files within about 10 minutes.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import gradio as gr
import pandas as pd

from captionscope.config import hardware_string, load_config, pick_device
from captionscope.extract.spacy_keywords import SpacyKeywords
from captionscope.extract.tfidf import CaptionTfidf
from captionscope.methods.captioner import BlipKeyBert, BlipTfidf
from captionscope.methods.clip_zeroshot import ClipZeroShot
from captionscope.methods.hybrid import Hybrid, HybridParams
from captionscope.methods.vlm import FlorenceKeywords
from captionscope.pipeline import ModelHub, time_stages

ASSETS = Path(__file__).with_name("assets.json")

COLUMNS = {
    "hybrid": "Hybrid (CLIP re-ranked)",
    "blip_tfidf": "BLIP + TF-IDF",
    "blip_keybert": "BLIP + KeyBERT",
    "florence": "Florence-2",
    "clip_zeroshot": "CLIP zero-shot",
}

PRIVACY = (
    "**Privacy:** your image is processed in memory and is **not stored** by this app. "
    "Gradio keeps a temporary copy of the upload while it is processed, and that copy is "
    "deleted automatically within about 10 minutes. Nothing is logged or shared."
)


class DemoEngine:
    def __init__(self, config: str = "configs/eval.yaml"):
        cfg = load_config(config)
        self.device = pick_device(os.environ.get("CAPTIONSCOPE_DEVICE", cfg["device"]))
        self.hub = ModelHub(cfg, self.device)
        if not ASSETS.exists():
            raise FileNotFoundError(f"{ASSETS} missing: run python scripts/export_demo_assets.py")
        assets = json.loads(ASSETS.read_text())
        self.params_source = assets["hybrid_params_source"]
        sk = SpacyKeywords(cfg["ground_truth"]["spacy_model"], cfg["ground_truth"]["pos"])
        tfidf = CaptionTfidf.from_dict(assets["tfidf_unigram"])
        hp = assets["hybrid_params"]
        self.params = HybridParams(hp["prompt"], hp["agreement_weight"], hp["min_score"])
        self.methods = {
            "hybrid": Hybrid(self.hub.clip, sk, tfidf, self.hub.keybert, self.params),
            "blip_tfidf": BlipTfidf(tfidf, sk),
            "blip_keybert": BlipKeyBert(self.hub.keybert, sk),
            "florence": FlorenceKeywords(sk),
            "clip_zeroshot": ClipZeroShot(self.hub.clip, assets["zeroshot_vocabulary"], assets["zeroshot_prompt"]),
        }

    def run(self, image, top_k: int = 10):
        if image is None:
            raise gr.Error("Please upload an image first.")
        image = image.convert("RGB")
        raw, times = time_stages(self.hub, image)
        table: dict[str, list[str]] = {}
        for name, label in COLUMNS.items():
            kws = self.methods[name].predict(raw, top_k=top_k)
            clip = self.hub.clip.score(raw.clip_image, [k for k, _ in kws], self.params.prompt)
            table[label] = [f"{k}  ·  CLIP {c:.3f}" for (k, _), c in zip(kws, clip)]
        n = max((len(v) for v in table.values()), default=0)
        df = pd.DataFrame({k: v + [""] * (n - len(v)) for k, v in table.items()})
        df.insert(0, "#", range(1, n + 1))
        info = (
            f"**BLIP caption:** {raw.blip_caption}\n\n"
            f"**Florence-2 detailed caption:** {raw.florence_caption}\n\n"
            f"Model time: BLIP {times['blip']:.2f}s, Florence-2 {times['florence_od'] + times['florence_caption']:.2f}s, "
            f"CLIP {times['clip_image']:.2f}s on {hardware_string(self.device)}."
        )
        return df, info


def build_demo(config: str = "configs/eval.yaml") -> gr.Blocks:
    engine = DemoEngine(config)
    with gr.Blocks(title="CaptionScope", delete_cache=(300, 600)) as demo:
        gr.Markdown(
            "# CaptionScope: keywords for an image\n"
            "Upload a photo (no caption needed). Each column is a different method; every keyword "
            "shows its CLIP image-text cosine similarity (higher = CLIP thinks it matches the image "
            "better; typical values are 0.15-0.35). The hybrid combines BLIP and Florence-2 "
            "candidates and re-ranks them with CLIP; its settings were tuned on a COCO dev split "
            f"({engine.params_source})."
        )
        gr.Markdown(PRIVACY)
        with gr.Row():
            with gr.Column(scale=1):
                img = gr.Image(type="pil", label="Image", sources=["upload", "clipboard"])
                k = gr.Slider(3, 15, value=10, step=1, label="Keywords per method")
                btn = gr.Button("Extract keywords", variant="primary")
            with gr.Column(scale=2):
                out = gr.Dataframe(headers=["#", *COLUMNS.values()], label="Keywords by method", wrap=True)
                info = gr.Markdown()
        btn.click(engine.run, [img, k], [out, info])
        gr.Markdown(
            "Models: BLIP base (Salesforce), Florence-2 base (Microsoft), CLIP ViT-B/32 (OpenAI), "
            "all-MiniLM-L6-v2 for KeyBERT. On a CPU-only machine (e.g. a free Space) expect several seconds per image; "
            "Florence-2 is the slowest step."
        )
    return demo


if __name__ == "__main__":
    build_demo().launch()
