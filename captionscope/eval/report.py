"""Write metrics.csv, summary.md and examples.md from per-image results."""
from __future__ import annotations

import math
import random
from pathlib import Path

import pandas as pd

from captionscope.eval.metrics import bootstrap_ci, paired_bootstrap_diff

METRICS = ["P@5", "P@10", "R@10", "F1@10", "halluc", "P(ret)", "F1(ret)", "n_returned"]
SYN_METRICS = ["P@5_syn", "P@10_syn", "R@10_syn", "F1@10_syn", "halluc_syn"]
METRIC_LABELS = {
    "P@5": "P@5",
    "P@10": "P@10",
    "R@10": "R@10",
    "F1@10": "F1@10",
    "halluc": "Halluc. rate ↓",
    "P(ret)": "P (returned)",
    "F1(ret)": "F1 (returned)",
    "n_returned": "Avg # kw",
    "P@5_syn": "P@5 (syn)",
    "P@10_syn": "P@10 (syn)",
    "R@10_syn": "R@10 (syn)",
    "F1@10_syn": "F1@10 (syn)",
    "halluc_syn": "Halluc. (syn) ↓",
}


def aggregate(per_image: pd.DataFrame, n_boot: int, ci: float, seed: int, metrics=None) -> pd.DataFrame:
    metrics = metrics or [m for m in METRICS + SYN_METRICS if m in per_image.columns]
    rows = []
    for method, g in per_image.groupby("method", sort=False):
        for m in metrics:
            mean, lo, hi = bootstrap_ci(g[m].to_numpy(), n_boot, ci, seed)
            rows.append(
                {"method": method, "metric": m, "mean": mean, "ci_low": lo, "ci_high": hi,
                 "n_images": int(g[m].notna().sum())}
            )
    return pd.DataFrame(rows)


def paired_diffs(per_image: pd.DataFrame, ref: str, others: list[str], metrics, n_boot, ci, seed) -> pd.DataFrame:
    rows = []
    a = per_image[per_image.method == ref].set_index("image_id")
    for o in others:
        b = per_image[per_image.method == o].set_index("image_id").loc[a.index]
        for m in metrics:
            d, lo, hi = paired_bootstrap_diff(a[m].to_numpy(), b[m].to_numpy(), n_boot, ci, seed)
            rows.append({"method": ref, "vs": o, "metric": m, "diff": d, "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows)


def _fmt(mean, lo, hi, digits=3) -> str:
    if mean is None or (isinstance(mean, float) and math.isnan(mean)):
        return "not run"
    return f"{mean:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


def metric_table(agg: pd.DataFrame, metrics: list[str], labels: dict[str, str],
                 extra: dict[str, dict[str, str]] | None = None, methods: list[str] | None = None) -> str:
    """Markdown table: one row per method, mean [CI] per metric, plus optional extra columns."""
    extra = extra or {}
    cols = [METRIC_LABELS.get(m, m) for m in metrics] + list(extra)
    lines = ["| Method | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for method in methods or list(agg.method.unique()):
        g = agg[agg.method == method].set_index("metric")
        cells = []
        for m in metrics:
            if m not in g.index:
                cells.append("not run")
                continue
            r = g.loc[m]
            cells.append(f"{r['mean']:.2f}" if m == "n_returned" else _fmt(r["mean"], r["ci_low"], r["ci_high"]))
        cells += [col.get(method, "not run") for col in extra.values()]
        lines.append(f"| {labels.get(method, method)} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def diffs_table(diffs: pd.DataFrame, labels: dict[str, str]) -> str:
    metrics = list(diffs.metric.unique())
    lines = ["| vs | " + " | ".join(METRIC_LABELS.get(m, m) for m in metrics) + " |",
             "|---|" + "---|" * len(metrics)]
    for o in diffs.vs.unique():
        g = diffs[diffs.vs == o].set_index("metric")
        cells = [f"{g.loc[m, 'diff']:+.3f} [{g.loc[m, 'ci_low']:+.3f}, {g.loc[m, 'ci_high']:+.3f}]" for m in metrics]
        lines.append(f"| {labels.get(o, o)} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _mark(j) -> str:
    if j["correct"]:
        return f"**{j['keyword']}** ✓"
    if j["hallucinated"]:
        return f"~~{j['keyword']}~~ ✗"
    return j["keyword"]


def choose_examples(per_image: pd.DataFrame, main: str, n: int, seed: int) -> list[tuple[int, str]]:
    """About a third random, a third the main method's lowest F1@10, a third its highest hallucination."""
    m = per_image[per_image.method == main].copy()
    m["F1@10"] = m["F1@10"].fillna(-1)
    m["halluc"] = m["halluc"].fillna(-1)
    picked: list[tuple[int, str]] = []
    n_rand = n // 3
    n_fail = (n - n_rand) // 2
    n_hall = n - n_rand - n_fail
    ids = list(m.image_id)
    rng = random.Random(seed)
    for i in rng.sample(ids, min(n_rand, len(ids))):
        picked.append((i, "random sample"))
    used = {i for i, _ in picked}
    for i in m.sort_values(["F1@10", "image_id"]).image_id:
        if len([p for p in picked if p[1].startswith("failure")]) >= n_fail:
            break
        if i not in used:
            picked.append((i, f"failure: lowest {main} F1@10"))
            used.add(i)
    for i in m.sort_values(["halluc", "image_id"], ascending=[False, True]).image_id:
        if len([p for p in picked if p[1].startswith("hallucination")]) >= n_hall:
            break
        if i not in used:
            picked.append((i, f"hallucination: highest {main} hallucination rate"))
            used.add(i)
    return picked


def examples_markdown(picked, gts, raws, judgements, per_image, methods, labels, main: str = "hybrid") -> str:
    out = [
        "# Qualitative examples (test set)",
        "",
        "Legend: **bold ✓** = correct (supported by >= 2 captions); ~~strike ✗~~ = hallucinated "
        "(no caption mentions it); plain = mentioned by a caption but not supported.",
        "",
        f"Selection is automatic and reproducible: a third random, a third the lowest F1@10 of `{main}`, "
        "a third its highest hallucination rate.",
        "",
    ]
    for n, (image_id, why) in enumerate(picked, 1):
        gt, raw = gts[image_id], raws[image_id]
        out += [
            f"## {n}. Image {image_id} ({why})",
            "",
            f"![{image_id}](http://images.cocodataset.org/val2017/{image_id:012d}.jpg)",
            "",
            "**Human captions:**",
            "",
            *[f"- {c}" for c in gt.captions],
            "",
            f"**Ground truth (>= 2 captions):** {', '.join(sorted(gt.supported)) or '(none)'}",
            "",
            f"**BLIP caption:** {raw.blip_caption}",
            "",
            f"**Florence-2 objects:** {', '.join(sorted({o['label'] for o in raw.florence_objects})) or '(none)'}",
            "",
            f"**Florence-2 detailed caption:** {raw.florence_caption}",
            "",
            f"**Florence-2 short caption:** {raw.florence_short}",
            "",
            "| Method | F1@10 | Keywords (ranked) |",
            "|---|---|---|",
        ]
        for method in methods:
            j = judgements[method][image_id]
            f1v = per_image[(per_image.method == method) & (per_image.image_id == image_id)]["F1@10"].iloc[0]
            kws = ", ".join(_mark(x) for x in j) or "(none)"
            out.append(f"| {labels.get(method, method)} | {f1v:.2f} | {kws} |")
        out.append("")
    return "\n".join(out)
