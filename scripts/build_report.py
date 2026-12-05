"""Render the technical report: docs/report_template.md -> docs/report.md + docs/report.pdf.

    python scripts/build_report.py

Every number in the report comes from results/ through placeholders, so the
prose never contains a hand-typed result:

  {{m:METHOD:METRIC}}            mean, 3 decimals                  (results/metrics.csv)
  {{ci:METHOD:METRIC}}           "mean [low, high]"
  {{f:METHOD:METRIC}} / {{fci:...}}  same, on Flickr30k            (results/flickr30k/metrics.csv)
  {{d:REF:OTHER:METRIC}}         paired difference "+x [lo, hi]"   (results/paired_differences.csv)
  {{fd:REF:OTHER:METRIC}}        paired difference on Flickr30k
  {{cal:SCORE:COLUMN}}           calibration table cell            (results/calibration.csv)
  {{meta:KEY}} / {{meta:a.b}}    run_meta.json value
  {{lat:METHOD}}                 mean seconds per image            (results/timing.csv)
  {{table:main}} {{table:syn}} {{table:flickr}} {{table:calibration}} {{table:latency}}

The PDF is printed with headless Google Chrome (no LaTeX needed).
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import markdown
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
DOCS = ROOT / "docs"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

LABELS = {
    "blip_tfidf": "BLIP + TF-IDF (original method)",
    "blip_tfidf_bigram": "BLIP + TF-IDF uni+bigram",
    "blip_keybert": "BLIP + KeyBERT",
    "florence": "Florence-2 only",
    "clip_zeroshot": "CLIP zero-shot",
    "hybrid_noclip": "Hybrid, no CLIP (ablation)",
    "captioner_clip": "Captioner + CLIP (ablation)",
    "vlm_clip": "VLM + CLIP (ablation)",
    "hybrid_short": "Hybrid, short VLM caption (ablation)",
    "hybrid": "CLIP hybrid",
    "hybrid_learned": "Learned re-ranker, top 10",
    "hybrid_learned_adaptive": "Learned re-ranker, adaptive (main)",
}
MAIN_COLS = [("P@5", "P@5"), ("F1@10", "F1@10"), ("P(ret)", "P (ret.)"), ("F1(ret)", "F1 (ret.)"),
             ("halluc", "Halluc. ↓"), ("n_returned", "# words")]
SYN_COLS = [("P@5_syn", "P@5"), ("F1@10_syn", "F1@10"), ("halluc_syn", "Halluc. ↓")]


class Results:
    def __init__(self):
        self.agg = pd.read_csv(RES / "metrics.csv")
        self.diffs = pd.read_csv(RES / "paired_differences.csv")
        fdir = RES / "flickr30k"
        self.f_agg = pd.read_csv(fdir / "metrics.csv") if (fdir / "metrics.csv").exists() else None
        self.f_diffs = pd.read_csv(fdir / "paired_differences.csv") if (fdir / "paired_differences.csv").exists() else None
        self.cal = pd.read_csv(RES / "calibration.csv")
        self.timing = pd.read_csv(RES / "timing.csv") if (RES / "timing.csv").exists() else None
        self.meta = json.loads((RES / "run_meta.json").read_text())

    @staticmethod
    def _row(agg, method, metric):
        r = agg[(agg.method == method) & (agg.metric == metric)]
        if r.empty:
            raise KeyError(f"no result for {method} / {metric}")
        return r.iloc[0]

    def mean(self, agg, method, metric, digits=3):
        v = self._row(agg, method, metric)["mean"]
        return f"{v:.{digits}f}"

    def ci(self, agg, method, metric, digits=3):
        r = self._row(agg, method, metric)
        return f"{r['mean']:.{digits}f} [{r['ci_low']:.{digits}f}, {r['ci_high']:.{digits}f}]"

    @staticmethod
    def diff(diffs, ref, other, metric):
        r = diffs[(diffs.method == ref) & (diffs.vs == other) & (diffs.metric == metric)]
        if r.empty:
            raise KeyError(f"no paired difference {ref} vs {other} / {metric}")
        r = r.iloc[0]
        return f"{r['diff']:+.3f} [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]"

    def table(self, agg, cols, methods=None):
        methods = methods or [m for m in LABELS if not agg[agg.method == m].empty]
        lines = ["| Method | " + " | ".join(lbl for _, lbl in cols) + " |", "|---|" + "---|" * len(cols)]
        for m in methods:
            cells = []
            for key, _ in cols:
                r = agg[(agg.method == m) & (agg.metric == key)]
                if r.empty or pd.isna(r.iloc[0]["mean"]):
                    cells.append("not run")
                elif key == "n_returned":
                    cells.append(f"{r.iloc[0]['mean']:.1f}")
                else:
                    r = r.iloc[0]
                    cells.append(f"{r['mean']:.3f} <small>[{r['ci_low']:.3f}, {r['ci_high']:.3f}]</small>")
            name = f"**{LABELS[m]}**" if m == "hybrid_learned_adaptive" else LABELS[m]
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
        return "\n".join(lines)

    def resolve(self, token: str) -> str:
        kind, *args = token.split(":")
        if kind == "m":
            return self.mean(self.agg, *args)
        if kind == "ci":
            return self.ci(self.agg, *args)
        if kind == "f":
            return self.mean(self.f_agg, *args)
        if kind == "fci":
            return self.ci(self.f_agg, *args)
        if kind == "d":
            return self.diff(self.diffs, *args)
        if kind == "fd":
            return self.diff(self.f_diffs, *args)
        if kind == "cal":
            score, col = args
            v = self.cal[self.cal.score == score].iloc[0][col]
            return f"{v:.3f}" if isinstance(v, float) else str(v)
        if kind == "meta":
            v = self.meta
            for k in args[0].split("."):
                v = v[k]
            return str(v)
        if kind == "lat":
            return f"{self.timing[self.timing.method == args[0]].iloc[0]['mean_s']:.2f}"
        if kind == "table":
            name = args[0]
            if name == "main":
                return self.table(self.agg, MAIN_COLS)
            if name == "syn":
                return self.table(self.agg, SYN_COLS)
            if name == "flickr":
                return self.table(self.f_agg, MAIN_COLS) if self.f_agg is not None else "_Flickr30k: not run._"
            if name == "calibration":
                lines = ["| Score | ECE ↓ | Brier ↓ | Mean confidence | Accuracy | Keywords |", "|---|---|---|---|---|---|"]
                for r in self.cal.itertuples():
                    lines.append(f"| {r.score} | {r.ECE:.3f} | {r.Brier:.3f} | {r.mean_confidence:.3f} | {r.accuracy:.3f} | {r.n_keywords} |")
                return "\n".join(lines)
            if name == "latency":
                if self.timing is None:
                    return "_Latency: not run._"
                lines = ["| Method | Mean s / image | Median s |", "|---|---|---|"]
                for r in self.timing.itertuples():
                    lines.append(f"| {LABELS.get(r.method, r.method)} | {r.mean_s:.3f} | {r.median_s:.3f} |")
                return "\n".join(lines)
        raise KeyError(f"unknown placeholder {{{{{token}}}}}")


CSS = """
@page { size: A4; margin: 18mm 17mm 20mm; }
body { font: 10.5pt/1.5 "Charter", "Georgia", serif; color: #111; max-width: 820px; margin: 0 auto; }
h1 { font: 700 20pt/1.2 "Helvetica Neue", Arial, sans-serif; margin: 0 0 4pt; }
h2, h3 { break-after: avoid; page-break-after: avoid; }
h2 { font: 700 13pt/1.3 "Helvetica Neue", Arial, sans-serif; margin: 18pt 0 6pt; }
h3 { font: 700 11pt/1.3 "Helvetica Neue", Arial, sans-serif; margin: 12pt 0 4pt; }
.byline { font-family: "Helvetica Neue", Arial, sans-serif; color: #444; margin-bottom: 12pt; }
.abstract { border-left: 3px solid #1f6fb2; padding: 2pt 0 2pt 10pt; margin: 10pt 0 14pt; }
table { border-collapse: collapse; width: 100%; margin: 6pt 0 10pt; font: 8.6pt/1.35 "Helvetica Neue", Arial, sans-serif; font-variant-numeric: tabular-nums; }
th, td { border-bottom: 1px solid #ccc; padding: 3pt 5pt; text-align: left; vertical-align: top; }
thead th { border-bottom: 1.5px solid #333; }
small { color: #555; font-size: 0.85em; }
img { max-width: 100%; }
figure { margin: 8pt 0; page-break-inside: avoid; } figcaption { font-size: 9pt; color: #444; }
.figrow { display: flex; gap: 10pt; } .figrow figure { flex: 1; }
code { font-size: 9pt; }
table, pre { page-break-inside: avoid; }
"""


def main():
    res = Results()
    template = (DOCS / "report_template.md").read_text()
    missing = []

    def sub(m):
        try:
            return res.resolve(m.group(1))
        except (KeyError, IndexError) as e:
            missing.append(str(e))
            return "not run"

    md = re.sub(r"\{\{([^}]+)\}\}", sub, template)
    (DOCS / "report.md").write_text(md)

    # figures next to the report so both the .md (on GitHub) and the PDF can show them
    figs = DOCS / "report_figures"
    if figs.exists():
        shutil.rmtree(figs)
    shutil.copytree(RES / "figures", figs)

    body = markdown.markdown(md, extensions=["tables", "attr_list", "md_in_html"])
    html = f"<!doctype html><html><head><meta charset='utf-8'><title>CaptionScope report</title><style>{CSS}</style></head><body>{body}</body></html>"
    html_path = DOCS / "report.html"
    html_path.write_text(html)
    pdf = DOCS / "report.pdf"
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={pdf}", html_path.as_uri()], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    html_path.unlink()
    if missing:
        print("WARNING, placeholders without results:", *sorted(set(missing)), sep="\n  ")
    print(f"wrote {DOCS / 'report.md'} and {pdf} ({pdf.stat().st_size / 1e3:.0f} kB)")


if __name__ == "__main__":
    main()
