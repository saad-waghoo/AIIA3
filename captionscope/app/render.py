"""HTML for the demo's landing page and result panels (kept separate so it is testable)."""
from __future__ import annotations

from html import escape

# Display order and copy for each method panel. The hybrid comes first and is featured.
PANELS = [
    ("hybrid", "Hybrid", "BLIP and Florence-2 suggestions, re-ranked by CLIP"),
    ("florence", "Florence-2", "Detected objects, then words from its description"),
    ("blip_keybert", "BLIP + KeyBERT", "KeyBERT applied to BLIP's one-line caption"),
    ("blip_tfidf", "BLIP + TF-IDF", "The original CaptionScope method, on BLIP's caption"),
    ("clip_zeroshot", "CLIP only", "Closest matches from a fixed 1,000-word list"),
]

# CLIP cosine scores for image/text pairs sit roughly between 0.15 and 0.35.
BAR_MIN, BAR_MAX = 0.15, 0.35

# A real result from the demo (hybrid method), shown on the landing page.
LANDING_SAMPLE = [
    ("astronaut", 0.274), ("spacesuit", 0.270), ("cat", 0.253),
    ("background", 0.230), ("curious", 0.228), ("helmet", 0.227),
]


def bar_width(score: float) -> int:
    """Map a CLIP score to a bar width in percent, clamped to 4-100."""
    frac = (score - BAR_MIN) / (BAR_MAX - BAR_MIN)
    return int(round(4 + 96 * min(1.0, max(0.0, frac))))


def _rows(pairs: list[tuple[str, float]]) -> str:
    rows = []
    for rank, (kw, score) in enumerate(pairs, 1):
        rows.append(
            f'<li><span class="cs-rank">{rank}</span>'
            f'<span class="cs-kw">{escape(kw)}</span>'
            f'<span class="cs-score">{score:.3f}</span>'
            f'<span class="cs-bar"><i style="width:{bar_width(score)}%"></i></span></li>'
        )
    return "".join(rows)


def landing_sample_html() -> str:
    return (
        '<figure class="cs-sample" aria-label="Example result">'
        f'<ol class="cs-list">{_rows(LANDING_SAMPLE)}</ol>'
        '<figcaption>Hybrid keywords for a photo of a cat in a spacesuit, with CLIP scores.</figcaption>'
        "</figure>"
    )


def results_html(results: dict[str, list[tuple[str, float]]], top_k: int) -> str:
    """results: method id -> [(keyword, clip_score), ...]."""
    panels = []
    for mid, title, how in PANELS:
        pairs = results.get(mid, [])
        featured = " cs-featured" if mid == "hybrid" else ""
        note = ""
        if 0 < len(pairs) < top_k:
            note = f'<p class="cs-note">Only {len(pairs)} usable words in the caption.</p>'
        body = f'<ol class="cs-list">{_rows(pairs)}</ol>' if pairs else '<p class="cs-note">No keywords found.</p>'
        panels.append(
            f'<section class="cs-panel{featured}"><h3>{escape(title)}</h3>'
            f'<p class="cs-how">{escape(how)}</p>{body}{note}</section>'
        )
    return f'<div class="cs-grid">{"".join(panels)}</div>'


def empty_results_html() -> str:
    return (
        '<div class="cs-empty">Your keywords will appear here, one panel per method, '
        "after you upload a photo and choose <b>Find keywords</b>.</div>"
    )


def captions_html(blip: str, florence: str, times: dict[str, float], hardware: str) -> str:
    total = sum(times.values())
    return (
        '<div class="cs-captions">'
        f'<div><h4>BLIP caption</h4><p>{escape(blip)}</p></div>'
        f'<div><h4>Florence-2 description</h4><p>{escape(florence)}</p></div>'
        f'<p class="cs-time">Took {total:.1f} s on {escape(hardware)}: '
        f'BLIP {times["blip"]:.1f} s, Florence-2 {times["florence_od"] + times["florence_caption"]:.1f} s, '
        f'CLIP {times["clip_image"]:.2f} s.</p>'
        "</div>"
    )
