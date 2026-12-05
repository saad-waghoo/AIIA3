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
    Panel,
    captions_html,
    clip_rows,
    confidence_rows,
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
from captionscope.methods.reranker import LEARNED_SOURCES, JsonLogisticModel, LearnedReranker
from captionscope.methods.vlm import FlorenceKeywords
from captionscope.pipeline import ModelHub, RawOutputs

HERE = Path(__file__).parent
ASSETS = HERE / "assets.json"
SOURCE_ORDER = ("captioner", "vlm_objects", "vlm_caption", "vlm_short")
CSS = HERE / "style.css"
EXAMPLES = sorted(str(p) for p in (HERE / "examples").glob("*.jpg"))

FONTS = (
    '<link rel="preconnect" href="https://fonts.googleapis.com">'
    '<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>'
    '<link href="https://fonts.googleapis.com/css2?family=Public+Sans:wght@400;700'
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
  <li>A confidence score for every word</li>
  <li>Five methods, compared on the same photo</li>
  <li>Evaluated on 1,000 COCO images</li>
  <li>Your photo is never stored</li>
</ul>
"""

INTRO_LEARNED = """
<div class="cs-intro">
  <h2>Find keywords for a photo</h2>
  <p>Upload or paste a picture (or pick an example below it), then choose <b>Find keywords</b>.
  The first panel shows CaptionScope's answer with a confidence for each word: its estimated
  chance of being right. The other panels show the individual methods, with a bar for each
  word's CLIP score, which is how strongly CLIP links that word to your photo.</p>
</div>
"""

INTRO_CLIP = """
<div class="cs-intro">
  <h2>Find keywords for a photo</h2>
  <p>Upload or paste a picture (or pick an example below it), then choose <b>Find keywords</b>.
  Each panel is one method. The bar next to each word is its CLIP score: how strongly CLIP
  links that word to your photo.</p>
</div>
"""

CREDITS = (
    "Models: BLIP base (Salesforce), Florence-2 base (Microsoft), CLIP ViT-B/32 (OpenAI) and "
    "all-MiniLM-L6-v2 for KeyBERT. Settings were tuned on a COCO dev split and the confidence model "
    "was trained on separate COCO images. Example photos: Flickr Commons via MS COCO, no known "
    "copyright restrictions. On a CPU-only machine, expect several seconds per photo, or use fast mode."
)


class DemoEngine:
    def __init__(self, config: str = "configs/eval.yaml"):
        cfg = load_config(config)
        self.cfg = cfg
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
        hy = dict(clip=self.hub.clip, spacy_kw=sk, tfidf=tfidf, keybert=self.hub.keybert)
        self.methods = {
            "hybrid": Hybrid(**hy, params=self.params),
            "fast": Hybrid(**hy, params=self.params, sources=("captioner",), name="fast"),
            "blip_tfidf": BlipTfidf(tfidf, sk),
            "blip_keybert": BlipKeyBert(self.hub.keybert, sk),
            "florence": FlorenceKeywords(sk),
            "clip_zeroshot": ClipZeroShot(self.hub.clip, assets["zeroshot_vocabulary"], assets["zeroshot_prompt"]),
        }
        self.learned = None
        rr = assets.get("reranker")
        if rr:
            base = Hybrid(**hy, params=HybridParams(self.params.prompt, 0.0, None), sources=LEARNED_SOURCES)
            self.learned = LearnedReranker(base, rr["prior_df"], rr["n_fit"], sk.nlp,
                                           adaptive=True, threshold=rr["threshold"])
            self.learned.model = JsonLogisticModel.from_dict(rr["model"])

    def _stages(self, image, fast: bool) -> tuple[RawOutputs, dict[str, float]]:
        import time

        import torch

        def sync():
            if self.device == "cuda":
                torch.cuda.synchronize()
            elif self.device == "mps":
                torch.mps.synchronize()

        raw, t = RawOutputs(image_id=-1), {}
        steps = [("blip", lambda: setattr(raw, "blip_caption", self.hub.blip.caption([image])[0]))]
        if not fast:
            fl, n = self.hub.florence, self.cfg["generation"]["vlm_short_max_new_tokens"]
            steps += [
                ("florence_od", lambda: setattr(raw, "florence_objects", fl.detect([image])[0])),
                ("florence_caption", lambda: setattr(raw, "florence_caption", fl.detailed_caption([image])[0])),
                ("florence_short", lambda: setattr(raw, "florence_short", fl.short_caption([image], n)[0])),
            ]
        steps.append(("clip_image", lambda: setattr(raw, "clip_image", self.hub.clip.embed_images([image])[0])))
        for name, fn in steps:
            sync()
            start = time.perf_counter()
            fn()
            sync()
            t[name] = time.perf_counter() - start
        return raw, t

    def _clip_pairs(self, name: str, raw: RawOutputs, top_k: int) -> list[tuple[str, float]]:
        kws = [k for k, _ in self.methods[name].predict(raw, top_k=top_k)]
        scores = self.hub.clip.score(raw.clip_image, kws, self.params.prompt)
        return [(k, float(s)) for k, s in zip(kws, scores)]

    def _hybrid_rows(self, name: str, raw: RawOutputs, top_k: int):
        """CLIP hybrid keywords with their CLIP score and which sources proposed them."""
        h = self.methods[name]
        cands = h.candidates(raw)
        h.score_candidates(raw, cands, self.params.prompt)
        by_kw = {c.keyword: c for c in cands}
        rows = clip_rows([(k, by_kw[k].clip) for k, _ in h.rank(cands, self.params, top_k)])
        for r in rows:
            r.sources = sorted(by_kw[r.keyword].sources, key=list(SOURCE_ORDER).index)
        return rows

    def panels(self, raw: RawOutputs, top_k: int, fast: bool) -> list[Panel]:
        def short_note(rows):
            return f"Only {len(rows)} usable words in the caption." if 0 < len(rows) < top_k else ""

        tfidf = clip_rows(self._clip_pairs("blip_tfidf", raw, top_k))
        clip_only = clip_rows(self._clip_pairs("clip_zeroshot", raw, top_k))
        tfidf_panel = Panel("BLIP + TF-IDF", "The original CaptionScope method, on BLIP's caption",
                            tfidf, note=short_note(tfidf))
        clip_panel = Panel("CLIP only", "Closest matches from a fixed 1,000-word list", clip_only)
        skipped = "Skipped in fast mode."
        if fast:
            fast_rows = self._hybrid_rows("fast", raw, top_k)
            return [
                Panel("Fast hybrid", "BLIP's words, re-ranked by CLIP (Florence-2 skipped)", fast_rows,
                      featured=True, note=short_note(fast_rows)),
                Panel("CLIP hybrid", "BLIP and Florence-2 suggestions, re-ranked by CLIP", [], note=skipped),
                Panel("Florence-2", "Detected objects, then words from its description", [], note=skipped),
                tfidf_panel, clip_panel,
            ]
        hybrid_rows = self._hybrid_rows("hybrid", raw, top_k)
        florence = clip_rows(self._clip_pairs("florence", raw, top_k))
        if self.learned is not None:
            sel = self.learned.select(self.learned.ranked(raw), top_k, self.learned.threshold)
            items = [(c.keyword, p, sorted(c.sources, key=list(SOURCE_ORDER).index)) for c, p in sel]
            main = Panel("CaptionScope", "Confident words only, with the estimated chance each is right",
                         confidence_rows(items), featured=True)
            hybrid_panel = Panel("CLIP hybrid", "BLIP and Florence-2 suggestions, re-ranked by CLIP", hybrid_rows)
            return [main, hybrid_panel,
                    Panel("Florence-2", "Detected objects, then words from its description", florence),
                    tfidf_panel, clip_panel]
        keybert = clip_rows(self._clip_pairs("blip_keybert", raw, top_k))
        return [Panel("CLIP hybrid", "BLIP and Florence-2 suggestions, re-ranked by CLIP", hybrid_rows, featured=True),
                Panel("Florence-2", "Detected objects, then words from its description", florence),
                Panel("BLIP + KeyBERT", "KeyBERT applied to BLIP's one-line caption", keybert,
                      note=short_note(keybert)),
                tfidf_panel, clip_panel]

    def run(self, image, top_k: int = 10, fast: bool = False):
        if image is None:
            raise gr.Error("Add a photo first: drag one onto the upload box, paste it, or pick an example.")
        raw, times = self._stages(image.convert("RGB"), bool(fast))
        return (
            results_html(self.panels(raw, int(top_k), bool(fast))),
            captions_html(raw.blip_caption, None if fast else raw.florence_caption, times, self.hardware),
        )


def theme() -> gr.themes.Base:
    return gr.themes.Base(
        primary_hue=gr.themes.colors.blue,
        neutral_hue=gr.themes.colors.slate,
        font=[gr.themes.GoogleFont("Public Sans"), "system-ui", "sans-serif"],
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
                    if EXAMPLES:
                        gr.Examples(EXAMPLES, inputs=img, label="Or try an example photo")
                    k = gr.Slider(3, 15, value=10, step=1, label="Keywords per method")
                    fast = gr.Checkbox(False, label="Fast mode: skip Florence-2, the slowest model")
                    find = gr.Button("Find keywords", elem_classes="cs-find", size="lg")
                    gr.HTML(f'<p class="cs-privacy">{PRIVACY}</p>')
                with gr.Column(scale=7, min_width=280):
                    gr.HTML(INTRO_LEARNED if engine.learned is not None else INTRO_CLIP)
                    captions = gr.HTML()
            gr.HTML('<div class="cs-results-title"><h2>Keywords by method</h2></div>')
            results = gr.HTML(empty_results_html())
            gr.HTML(f'<p class="cs-credits">{CREDITS}</p>')

        start.click(lambda: (gr.update(visible=False), gr.update(visible=True)), None, [landing, tool])
        back.click(lambda: (gr.update(visible=True), gr.update(visible=False)), None, [landing, tool])
        find.click(engine.run, [img, k, fast], [results, captions], api_name="run")
    return demo


if __name__ == "__main__":
    build_demo().launch(**launch_kwargs())
