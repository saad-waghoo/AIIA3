"""Build the static project page for the Hugging Face Static Space in dist/static-space/.

    python scripts/record_demo_gif.py --url http://127.0.0.1:7860   # optional: refresh docs/demo.gif
    python scripts/build_static_site.py

Every number on the page is read from results/ (metrics.csv, flickr30k/metrics.csv,
calibration.csv, timing.csv, run_meta.json). If the final run (with the learned
re-ranker) has not been written yet, the results section says so instead of
showing numbers. Nothing is typed in by hand.
"""
from __future__ import annotations

import json
import shutil
from html import escape
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
OUT = ROOT / "dist" / "static-space"
GITHUB = "https://github.com/saad-waghoo/AIIA3"

SHOW = [  # (method id, label, short description)
    ("blip_tfidf", "BLIP + TF-IDF", "Original CaptionScope method, on a generated caption"),
    ("blip_keybert", "BLIP + KeyBERT", "Embedding-based keywords from the caption"),
    ("florence", "Florence-2 only", "Detected objects + words from its description"),
    ("clip_zeroshot", "CLIP only", "Best matches from a 1,000-word list"),
    ("hybrid", "CLIP hybrid", "BLIP + Florence-2 candidates, re-ranked by CLIP"),
    ("hybrid_learned", "Learned re-ranker", "Logistic regression over 17 candidate features, top 10"),
    ("hybrid_learned_adaptive", "Learned + adaptive length", "Returns only words it is confident about"),
]
COLS = [("P@5", "Precision@5"), ("F1@10", "F1@10"), ("F1(ret)", "F1, returned words"),
        ("halluc", "Hallucination rate"), ("n_returned", "Words returned")]
LOWER_BETTER = {"halluc"}
MAIN = "hybrid_learned_adaptive"


def cell(agg, method, metric):
    r = agg[(agg.method == method) & (agg.metric == metric)]
    if r.empty or pd.isna(r["mean"].iloc[0]):
        return '<td class="na">not run</td>'
    m, lo, hi = r["mean"].iloc[0], r["ci_low"].iloc[0], r["ci_high"].iloc[0]
    if metric == "n_returned":
        return f"<td>{m:.1f}</td>"
    return f'<td><b>{m:.3f}</b><small>{lo:.3f}–{hi:.3f}</small></td>'


def table(agg, latency=None):
    head = "".join(f"<th>{escape(lbl)}{' ↓' if k in LOWER_BETTER else ''}</th>" for k, lbl in COLS)
    if latency is not None:
        head += "<th>Seconds / photo</th>"
    rows = []
    for mid, lbl, desc in SHOW:
        if agg[agg.method == mid].empty:
            continue
        cls = ' class="main"' if mid == MAIN else ""
        cells = "".join(cell(agg, mid, k) for k, _ in COLS)
        if latency is not None:
            lat = latency.get(mid)
            cells += f"<td>{lat:.2f}</td>" if lat is not None else '<td class="na">not run</td>'
        rows.append(f"<tr{cls}><th scope=row>{escape(lbl)}<small>{escape(desc)}</small></th>{cells}</tr>")
    return f'<div class="tablewrap"><table><thead><tr><th>Method</th>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'


def results_section(meta) -> str:
    final = "reranker" in meta
    if not final:
        return """
<section id="results"><h2>Results</h2>
<p class="pending">The final evaluation (learned re-ranker, calibration and Flickr30k) is still running.
This section fills in automatically from the result files when it finishes. Until then, the
<a href="%s/blob/main/results/summary.md">results summary on GitHub</a> has the earlier baseline run.</p>
</section>""" % GITHUB
    agg = pd.read_csv(RES / "metrics.csv")
    lat = None
    if (RES / "timing.csv").exists():
        t = pd.read_csv(RES / "timing.csv")
        lat = dict(zip(t.method, t.mean_s))
    parts = [
        '<section id="results"><h2>Results on 1,000 COCO test images</h2>',
        f"<p>Means with 95% bootstrap confidence intervals (small print). Measured on {escape(meta['hardware'])}; "
        f"code version <code>{escape(meta['git'])}</code>, run {escape(meta['timestamp'])}. "
        f'The full tables, including every ablation, are in <a href="{GITHUB}/blob/main/results/summary.md">results/summary.md</a>.</p>',
        table(agg, lat),
    ]
    f_path = RES / "flickr30k" / "metrics.csv"
    if f_path.exists():
        parts += ["<h3>Does it transfer? Flickr30k, 1,000 test images</h3>",
                  "<p>Everything stays fitted and tuned on COCO; nothing is retrained for Flickr30k.</p>",
                  table(pd.read_csv(f_path))]
    if (RES / "calibration.csv").exists():
        cal = pd.read_csv(RES / "calibration.csv")
        rows = "".join(
            f"<tr><th scope=row>{escape(r.score)}</th><td>{r.ECE:.3f}</td><td>{r.Brier:.3f}</td>"
            f"<td>{r.mean_confidence:.3f}</td><td>{r.accuracy:.3f}</td></tr>" for r in cal.itertuples())
        parts += ["<h3>Can you trust the confidence?</h3>",
                  "<p>For a calibrated score, words given 70% confidence are right about 70% of the time. "
                  "Lower ECE (expected calibration error) and Brier score are better.</p>",
                  '<div class="tablewrap"><table class="small"><thead><tr><th>Score</th><th>ECE ↓</th><th>Brier ↓</th>'
                  f"<th>Mean confidence</th><th>Actual accuracy</th></tr></thead><tbody>{rows}</tbody></table></div>",
                  '<div class="figs"><figure><img src="figures/calibration.png" alt="Reliability diagram: predicted '
                  'confidence against the share of correct keywords, for both scores"><figcaption>Calibration on the '
                  'COCO test set.</figcaption></figure><figure><img src="figures/threshold_tradeoff.png" alt="Dev-set '
                  'precision, recall and hallucination rate as the confidence threshold rises"><figcaption>Choosing '
                  'how many words to return (dev set).</figcaption></figure></div>']
    parts.append("</section>")
    return "\n".join(parts)


PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>CaptionScope: keywords for any photo</title>
<meta name="description" content="CaptionScope suggests ranked keywords with calibrated confidence for any image, and compares five methods on MS COCO and Flickr30k.">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Public+Sans:wght@400;700&family=Bricolage+Grotesque:opsz,wght@12..96,600;12..96,700;12..96,800&display=swap" rel="stylesheet">
<style>
:root {
  --paper:#eef3f8; --surface:#fff; --ink:#0e2a47; --ink-soft:#4a6380; --accent:#1f6fb2;
  --wash:#d5e3f1; --line:#c9d8e8; --main-bg:#0e2a47; --main-ink:#eef3f8;
}
@media (prefers-color-scheme: dark) {
  :root { --paper:#0b1d33; --surface:#12294a; --ink:#e4edf7; --ink-soft:#9db3cc; --accent:#6fb3f2;
          --wash:#1f3a5e; --line:#24456d; --main-bg:#d9e8f7; --main-ink:#0e2a47; }
}
* { box-sizing:border-box; }
body { margin:0; background:var(--paper); color:var(--ink); font:17px/1.6 "Public Sans",system-ui,sans-serif; }
main { max-width:1120px; margin:0 auto; padding:0 24px 64px; }
h1,h2,h3,.wordmark { font-family:"Bricolage Grotesque",system-ui,sans-serif; letter-spacing:-0.02em; line-height:1.05; }
a { color:var(--accent); }
header { display:flex; justify-content:space-between; align-items:center; padding:22px 0; }
.wordmark { font-size:1.35rem; font-weight:700; margin:0; }
nav a { margin-left:20px; text-decoration:none; font-weight:700; }
.hero { padding:48px 0 32px; }
.hero h1 { font-size:clamp(2.6rem,6vw,4.8rem); font-weight:800; letter-spacing:-0.035em; margin:0 0 22px; max-width:14ch; }
.lede { font-size:1.18rem; color:var(--ink-soft); max-width:60ch; margin:0 0 26px; }
.buttons { display:flex; flex-wrap:wrap; gap:12px; align-items:center; }
.btn { display:inline-block; background:var(--accent); color:#fff; padding:12px 24px; border-radius:999px; font-weight:700; text-decoration:none; }
@media (prefers-color-scheme: dark) { .btn { color:#0b1d33; } }
.btn.ghost { background:transparent; color:var(--ink); border:1px solid var(--line); }
.soon { color:var(--ink-soft); font-size:0.95rem; }
.demo { margin:40px 0 8px; }
.demo img { width:100%; border:1px solid var(--line); border-radius:8px; display:block; }
.demo figcaption, figcaption { color:var(--ink-soft); font-size:0.9rem; margin-top:8px; }
section { padding-top:48px; }
h2 { font-size:2rem; margin:0 0 14px; }
h3 { font-size:1.3rem; margin:34px 0 8px; }
section > p { max-width:72ch; }
ol.steps { list-style:none; padding:0; display:grid; grid-template-columns:repeat(auto-fit,minmax(230px,1fr)); gap:14px; counter-reset:s; }
ol.steps li { background:var(--surface); border:1px solid var(--line); border-radius:6px; padding:18px; counter-increment:s; }
ol.steps li::before { content:counter(s); font-family:"Bricolage Grotesque",sans-serif; font-weight:800; font-size:1.6rem; color:var(--accent); display:block; }
ol.steps b { display:block; margin-bottom:4px; }
.tablewrap { overflow-x:auto; border:1px solid var(--line); border-radius:6px; background:var(--surface); }
table { border-collapse:collapse; width:100%; font-variant-numeric:tabular-nums; }
th, td { padding:10px 12px; text-align:left; border-bottom:1px solid var(--line); vertical-align:top; }
thead th { font-size:0.85rem; color:var(--ink-soft); font-weight:700; }
tbody th small, td small { display:block; color:var(--ink-soft); font-size:0.78rem; font-weight:400; }
td b { font-family:"Bricolage Grotesque",sans-serif; font-weight:700; }
tr.main { background:var(--main-bg); color:var(--main-ink); }
tr.main small { color:var(--main-ink); opacity:0.8; }
td.na { color:var(--ink-soft); }
table.small td, table.small th { padding:8px 12px; }
.figs { display:grid; grid-template-columns:repeat(auto-fit,minmax(320px,1fr)); gap:18px; margin-top:18px; }
.figs img { width:100%; border:1px solid var(--line); border-radius:6px; background:#fcfcfb; }
.pending { background:var(--surface); border:1px dashed var(--line); border-radius:6px; padding:18px; }
ul.facts { padding-left:20px; max-width:72ch; }
footer { border-top:1px solid var(--line); margin-top:56px; padding-top:20px; color:var(--ink-soft); font-size:0.9rem; }
code { font-size:0.9em; }
:focus-visible { outline:3px solid var(--accent); outline-offset:3px; }
</style>
</head>
<body>
<main>
<header><p class="wordmark">CaptionScope</p>
<nav><a href="#how">How it works</a><a href="#results">Results</a><a href="__GITHUB__">Code</a></nav></header>

<div class="hero">
<h1>Drop in a photo. Get the words that describe it.</h1>
<p class="lede">CaptionScope suggests ranked keywords for any image, with no caption needed, and says how sure it is
about each word. It compares five approaches, from a classic TF-IDF baseline to a hybrid that pools two
vision-language models, re-ranks them with CLIP and a learned model, and stops early when it is unsure.</p>
<div class="buttons"><a class="btn" href="__GITHUB__">See the code on GitHub</a>
<a class="btn ghost" href="__GITHUB__/blob/main/docs/report.pdf">Read the report (PDF)</a>
<a class="btn ghost" href="#results">Jump to results</a>
<span class="soon">The live demo will run on this page soon. Below is a recording of it.</span></div>
</div>

<figure class="demo"><img src="demo.gif" alt="Screen recording: open CaptionScope, pick a photo of sailing boats on a beach, choose Find keywords, and see five panels of ranked keywords with score bars">
<figcaption>The demo running locally: an example photo in, five methods' keywords out, each with a score.</figcaption></figure>

<section id="how"><h2>How it works</h2>
<ol class="steps">
<li><b>Describe the photo two ways</b>BLIP writes a one-line caption. Florence-2 detects objects and writes a longer description.</li>
<li><b>Collect candidate words</b>Nouns, adjectives and verbs from those outputs, plus TF-IDF and KeyBERT picks, merged by dictionary form.</li>
<li><b>Check them against the image</b>CLIP scores how well each candidate word matches the actual pixels.</li>
<li><b>Decide what to keep</b>A small learned model turns those signals into a confidence per word and returns only the confident ones.</li>
</ol>
</section>

__RESULTS__

<section id="method"><h2>How it was evaluated</h2>
<ul class="facts">
<li>MS COCO val2017, fixed seed 42: 1,000 test images, a separate 200-image dev set for every tuning choice,
1,000 training images for the learned model, and the remaining captions for TF-IDF and the vocabulary.</li>
<li>Ground truth: nouns, adjectives and verbs (spaCy, lemmatised) that appear in at least 2 of the 5 human captions.</li>
<li>Metrics: precision@5, F1@10, F1 over returned words, hallucination rate (words no caption mentions), calibration (ECE),
with 95% bootstrap confidence intervals and paired comparisons. Synonym-aware variants are in the full results.</li>
<li>Second test set: Flickr30k (1,000 images), with nothing re-tuned, to check the results transfer.</li>
</ul>
</section>

<footer>
<p>Built by Saad Waghoo. Models: BLIP base (Salesforce), Florence-2 base (Microsoft), CLIP ViT-B/32 (OpenAI),
all-MiniLM-L6-v2. Data: MS COCO captions (CC BY 4.0); Flickr30k (non-commercial research use).
Code and full write-up: <a href="__GITHUB__">__GITHUB__</a>.</p>
</footer>
</main>
</body>
</html>
"""

SPACE_README = """---
title: CaptionScope
emoji: 🔎
colorFrom: blue
colorTo: indigo
sdk: static
pinned: false
short_description: Ranked keywords for any photo, five methods compared
---

# CaptionScope

Project page for CaptionScope: ranked keywords with calibrated confidence for any
photo, evaluated on MS COCO and Flickr30k. Code: __GITHUB__
"""


def main():
    meta = json.loads((RES / "run_meta.json").read_text()) if (RES / "run_meta.json").exists() else {}
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    html = PAGE.replace("__RESULTS__", results_section(meta)).replace("__GITHUB__", GITHUB)
    (OUT / "index.html").write_text(html)
    (OUT / "README.md").write_text(SPACE_README.replace("__GITHUB__", GITHUB))
    gif = ROOT / "docs" / "demo.gif"
    if gif.exists():
        shutil.copy(gif, OUT / "demo.gif")
    else:
        print("warning: docs/demo.gif missing; run scripts/record_demo_gif.py")
    if "reranker" in meta and (RES / "figures").exists():
        shutil.copytree(RES / "figures", OUT / "figures")
    files = sorted(p.relative_to(OUT).as_posix() for p in OUT.rglob("*") if p.is_file())
    print(f"built {OUT}: {files}")


if __name__ == "__main__":
    main()
