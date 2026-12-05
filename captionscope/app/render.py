"""HTML for the demo's landing page and result panels (kept separate so it is testable)."""
from __future__ import annotations

from dataclasses import dataclass, field
from html import escape

# CLIP cosine scores for image/text pairs sit roughly between 0.15 and 0.35.
BAR_MIN, BAR_MAX = 0.15, 0.35

# Which model suggested a keyword (shown under hybrid keywords). The three
# Florence-2 outputs are grouped so a row shows at most two tags.
SOURCE_TAGS = {
    "captioner": "BLIP",
    "vlm_objects": "Florence-2",
    "vlm_caption": "Florence-2",
    "vlm_short": "Florence-2",
}

# A real result from the demo (CLIP hybrid), shown on the landing page.
LANDING_SAMPLE = [
    ("astronaut", 0.274), ("spacesuit", 0.270), ("cat", 0.253),
    ("background", 0.230), ("curious", 0.228), ("helmet", 0.227),
]


def bar_width(score: float) -> int:
    """Map a CLIP score to a bar width in percent, clamped to 4-100."""
    frac = (score - BAR_MIN) / (BAR_MAX - BAR_MIN)
    return int(round(4 + 96 * min(1.0, max(0.0, frac))))


@dataclass
class Row:
    keyword: str
    bar: int                     # 0-100
    value: str                   # text shown next to the bar
    sources: list[str] = field(default_factory=list)


@dataclass
class Panel:
    title: str
    how: str
    rows: list[Row]
    featured: bool = False
    note: str = ""


def clip_rows(pairs: list[tuple[str, float]]) -> list[Row]:
    return [Row(k, bar_width(s), f"{s:.3f}") for k, s in pairs]


def confidence_rows(items: list[tuple[str, float, list[str]]]) -> list[Row]:
    return [Row(k, max(2, int(round(100 * p))), f"{100 * p:.0f}%", srcs) for k, p, srcs in items]


def _rows(rows: list[Row]) -> str:
    out = []
    for rank, r in enumerate(rows, 1):
        tags = ""
        if r.sources:
            names = dict.fromkeys(SOURCE_TAGS.get(s, s) for s in r.sources)
            tags = '<span class="cs-src">' + "".join(f"<b>{escape(n)}</b>" for n in names) + "</span>"
        out.append(
            f'<li><span class="cs-rank">{rank}</span>'
            f'<span class="cs-kw">{escape(r.keyword)}</span>'
            f'<span class="cs-score">{escape(r.value)}</span>'
            f'<span class="cs-bar"><i style="width:{r.bar}%"></i></span>{tags}</li>'
        )
    return "".join(out)


def landing_sample_html() -> str:
    return (
        '<figure class="cs-sample" aria-label="Example result">'
        f'<ol class="cs-list">{_rows(clip_rows(LANDING_SAMPLE))}</ol>'
        '<figcaption>Keywords for a photo of a cat in a spacesuit, with CLIP scores.</figcaption>'
        "</figure>"
    )


def results_html(panels: list[Panel]) -> str:
    out = []
    for p in panels:
        featured = " cs-featured" if p.featured else ""
        body = f'<ol class="cs-list">{_rows(p.rows)}</ol>' if p.rows else ""
        note = f'<p class="cs-note">{escape(p.note)}</p>' if p.note else ""
        if not p.rows and not p.note:
            note = '<p class="cs-note">No keywords found.</p>'
        out.append(f'<section class="cs-panel{featured}"><h3>{escape(p.title)}</h3>'
                   f'<p class="cs-how">{escape(p.how)}</p>{body}{note}</section>')
    return f'<div class="cs-grid">{"".join(out)}</div>'


def empty_results_html() -> str:
    return (
        '<div class="cs-empty">Your keywords will appear here, one panel per method, '
        "after you add a photo and choose <b>Find keywords</b>.</div>"
    )


def captions_html(blip: str, florence: str | None, times: dict[str, float], hardware: str) -> str:
    total = sum(times.values())
    parts = [f'<div><h4>BLIP caption</h4><p>{escape(blip)}</p></div>']
    if florence is not None:
        parts.append(f'<div><h4>Florence-2 description</h4><p>{escape(florence)}</p></div>')
    flo = sum(v for k, v in times.items() if k.startswith("florence"))
    detail = f"BLIP {times.get('blip', 0):.1f} s"
    if flo:
        detail += f", Florence-2 {flo:.1f} s"
    detail += f", CLIP {times.get('clip_image', 0):.2f} s"
    parts.append(f'<p class="cs-time">Took {total:.1f} s on {escape(hardware)}: {detail}.</p>')
    return '<div class="cs-captions">' + "".join(parts) + "</div>"
