"""Gradio demo: a landing page, then upload an image -> keywords from each method side by side.

Run locally:   python -m captionscope.app.demo
On HF Spaces:  the repo-root app.py calls build_demo() and launch_kwargs() from here.

Privacy: uploads are processed in memory and never written by this app. Gradio
itself keeps a temporary copy of each upload; `delete_cache` below removes
those files within about 10 minutes.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import gradio as gr

from captionscope.app.render import (
    captions_html,
    empty_results_html,
    landing_sample_html,
    results_html,
)
from captionscope.config import hardware_string, load_config, pick_device
from captionscope.extract.spacy_keywords import SpacyKeywords
from captionscope.extract.tfidf import CaptionTfidf
from captionscope.methods.captioner import BlipKeyBert, BlipTfidf
from captionscope.methods.clip_zeroshot import ClipZeroShot
from captionscope.methods.hybrid import Hybrid, HybridParams
from captionscope.methods.vlm import FlorenceKeywords
from captionscope.pipeline import ModelHub, time_stages

HERE = Path(__file__).parent
ASSETS = HERE / "assets.json"
CSS = HERE / "style.css"

FONTS = (
    '<link rel="preconnect" href="https://fonts.googleapis.com">'
    '<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>'
    '<link href="https://fonts.googleapis.com/css2?family=Atkinson+Hyperlegible:wght@400;700'
    '&family=Bricolage+Grotesque:opsz,wght@12..96,600;12..96,700;12..96,800&display=swap" rel="stylesheet">'
)

PRIVACY = (
    "Your photo is processed in memory and is not saved by this app. Gradio keeps a temporary "
    "copy while it works, and that copy is deleted automatically within about 10 minutes."
)

HERO = """
<h1>Drop in a photo. Get the words that describe it.</h1>
<p class="cs-lede">CaptionScope suggests ranked keywords for any image, no caption needed.
It runs five approaches side by side, from a classic TF-IDF baseline to a hybrid that pools
two vision-language models and lets CLIP decide what is really in the picture.</p>
"""

FACTS = """
<ul class="cs-facts">
  <li>Five methods, compared on the same photo</li>
  <li>Evaluated on 1,000 COCO images</li>
  <li>Your photo is never stored</li>
</ul>
"""

INTRO = """
<div class="cs-intro">
  <h2>Find keywords for a photo</h2>
  <p>Upload or paste a picture, then choose <b>Find keywords</b>. Each method's list appears below
  with a bar for its CLIP score: how strongly CLIP links that word to your photo.</p>
</div>
"""

CREDITS = (
    "Models: BLIP base (Salesforce), Florence-2 base (Microsoft), CLIP ViT-B/32 (OpenAI) and "
    "all-MiniLM-L6-v2 for KeyBERT. Settings for the hybrid were tuned on a COCO dev split. "
    "On a CPU-only machine, expect several seconds per photo."
)


class DemoEngine:
    def __init__(self, config: str = "configs/eval.yaml"):
        cfg = load_config(config)
        self.device = pick_device(os.environ.get("CAPTIONSCOPE_DEVICE", cfg["device"]))
        self.hardware = hardware_string(self.device)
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

    def keywords(self, image, top_k: int = 10) -> tuple[dict, object, dict]:
        """Run every method; each keyword is paired with its CLIP score for display."""
        image = image.convert("RGB")
        raw, times = time_stages(self.hub, image)
        results = {}
        for name, method in self.methods.items():
            kws = [k for k, _ in method.predict(raw, top_k=int(top_k))]
            scores = self.hub.clip.score(raw.clip_image, kws, self.params.prompt)
            results[name] = [(k, float(s)) for k, s in zip(kws, scores)]
        return results, raw, times

    def run(self, image, top_k: int = 10):
        if image is None:
            raise gr.Error("Add a photo first: drag one onto the upload box or paste from your clipboard.")
        results, raw, times = self.keywords(image, top_k)
        return (
            results_html(results, int(top_k)),
            captions_html(raw.blip_caption, raw.florence_caption, times, self.hardware),
        )


def theme() -> gr.themes.Base:
    return gr.themes.Base(
        primary_hue=gr.themes.colors.blue,
        neutral_hue=gr.themes.colors.slate,
        font=[gr.themes.GoogleFont("Atkinson Hyperlegible"), "system-ui", "sans-serif"],
        radius_size=gr.themes.sizes.radius_sm,
    ).set(
        body_background_fill="#eef3f8",
        body_background_fill_dark="#0b1d33",
        block_background_fill="#ffffff",
        block_background_fill_dark="#12294a",
        block_border_color="#c9d8e8",
        block_border_color_dark="#24456d",
        body_text_color="#0e2a47",
        body_text_color_dark="#e4edf7",
        slider_color="#1f6fb2",
        slider_color_dark="#6fb3f2",
    )


def launch_kwargs() -> dict:
    """Styling and chrome options (Gradio 6 takes these in launch(), not Blocks())."""
    return {
        "theme": theme(),
        "css_paths": [str(CSS)],
        "head": FONTS,
        "footer_links": [],     # hides "Use via API", "Built with Gradio" and "Settings"
    }


def build_demo(config: str = "configs/eval.yaml") -> gr.Blocks:
    engine = DemoEngine(config)
    with gr.Blocks(title="CaptionScope", delete_cache=(300, 600)) as demo:
        # ---------- landing page ----------
        with gr.Column(visible=True) as landing:
            with gr.Row(elem_classes="cs-topbar"):
                gr.HTML('<p class="cs-wordmark">CaptionScope</p>')
            with gr.Row(elem_classes="cs-hero", equal_height=False):
                with gr.Column(scale=7):
                    gr.HTML(HERO)
                    start = gr.Button("Try it with a photo", elem_classes="cs-cta", size="lg")
                    gr.HTML(FACTS)
                with gr.Column(scale=5):
                    gr.HTML(landing_sample_html())

        # ---------- tool page ----------
        with gr.Column(visible=False, elem_classes="cs-tool") as tool:
            with gr.Row(elem_classes="cs-topbar"):
                gr.HTML('<p class="cs-wordmark">CaptionScope</p>')
                back = gr.Button("Back to start", elem_classes="cs-back", size="sm", scale=0)
            with gr.Row(elem_classes="cs-tool-row", equal_height=False):
                with gr.Column(scale=5, min_width=280):
                    img = gr.Image(type="pil", label="Your photo", sources=["upload", "clipboard"], height=340)
                    k = gr.Slider(3, 15, value=10, step=1, label="Keywords per method")
                    find = gr.Button("Find keywords", elem_classes="cs-find", size="lg")
                    gr.HTML(f'<p class="cs-privacy">{PRIVACY}</p>')
                with gr.Column(scale=7, min_width=280):
                    gr.HTML(INTRO)
                    captions = gr.HTML()
            gr.HTML('<div class="cs-results-title"><h2>Keywords by method</h2></div>')
            results = gr.HTML(empty_results_html())
            gr.HTML(f'<p class="cs-credits">{CREDITS}</p>')

        start.click(lambda: (gr.update(visible=False), gr.update(visible=True)), None, [landing, tool])
        back.click(lambda: (gr.update(visible=True), gr.update(visible=False)), None, [landing, tool])
        find.click(engine.run, [img, k], [results, captions], api_name="run")
    return demo


if __name__ == "__main__":
    build_demo().launch(**launch_kwargs())
