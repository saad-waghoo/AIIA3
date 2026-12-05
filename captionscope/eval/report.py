"""Write metrics.csv, summary.md and examples.md from per-image results."""
from __future__ import annotations

import math
import random
from pathlib import Path

import pandas as pd

from captionscope.eval.metrics import bootstrap_ci, paired_bootstrap_diff

METRICS = ["P@5", "P@10", "R@10", "F1@10", "halluc", "n_returned"]
METRIC_LABELS = {
    "P@5": "P@5",
    "P@10": "P@10",
    "R@10": "R@10",
    "F1@10": "F1@10",
    "halluc": "Halluc. rate (lower is better)",
    "n_returned": "Avg # keywords",
}


def aggregate(per_image: pd.DataFrame, n_boot: int, ci: float, seed: int) -> pd.DataFrame:
    rows = []
    for method, g in per_image.groupby("method", sort=False):
        for m in METRICS:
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


def summary_markdown(
    agg: pd.DataFrame,
    diffs: pd.DataFrame,
    timing: pd.DataFrame | None,
    labels: dict[str, str],
    meta: dict,
    tuning_best: dict,
) -> str:
    lines = [
        "# CaptionScope evaluation summary",
        "",
        f"- Dataset: MS COCO captions val2017, {meta['n_test']} test images (seed {meta['seed']}); "
        f"hybrid tuned on a separate {meta['n_dev']}-image dev set",
        f"- Ground truth: spaCy ({meta['spacy']}) NOUN/ADJ/VERB lemmas appearing in >= {meta['min_support']} of 5 captions",
        f"- Hardware: {meta['hardware']}",
        f"- Code version: `{meta['git']}`, run at {meta['timestamp']}",
        f"- Values are means with {int(meta['ci'] * 100)}% bootstrap CIs ({meta['n_boot']} resamples over images)",
        "",
        "| Method | " + " | ".join(METRIC_LABELS[m] for m in METRICS) + " | Latency s/img |",
        "|---|" + "---|" * (len(METRICS) + 1),
    ]
    for method in agg.method.unique():
        g = agg[agg.method == method].set_index("metric")
        cells = []
        for m in METRICS:
            r = g.loc[m]
            cells.append(f"{r['mean']:.2f}" if m == "n_returned" else _fmt(r["mean"], r["ci_low"], r["ci_high"]))
        lat = "not run"
        if timing is not None and method in set(timing.method):
            t = timing[timing.method == method].iloc[0]
            lat = f"{t['mean_s']:.3f}"
        lines.append(f"| {labels.get(method, method)} | " + " | ".join(cells) + f" | {lat} |")

    lines += ["", "## Tuned hybrid settings (chosen on dev only)", ""]
    for k, v in tuning_best.items():
        lines.append(f"- {k}: `{v}`")

    if diffs is not None and len(diffs):
        ref = diffs.method.iloc[0]
        lines += [
            "",
            f"## Paired differences: {labels.get(ref, ref)} minus each other method",
            "",
            "Positive means the hybrid is higher. For hallucination rate, negative is better. "
            "CIs come from a paired bootstrap over the same test images.",
            "",
            "| vs | " + " | ".join(diffs.metric.unique()) + " |",
            "|---|" + "---|" * diffs.metric.nunique(),
        ]
        for o in diffs.vs.unique():
            g = diffs[diffs.vs == o].set_index("metric")
            cells = [
                f"{g.loc[m, 'diff']:+.3f} [{g.loc[m, 'ci_low']:+.3f}, {g.loc[m, 'ci_high']:+.3f}]"
                for m in diffs.metric.unique()
            ]
            lines.append(f"| {labels.get(o, o)} | " + " | ".join(cells) + " |")

    if timing is not None:
        lines += [
            "",
            "## Inference time",
            "",
            f"End-to-end per-image latency at batch size 1 on {meta['hardware']}, mean over "
            f"{int(timing['n'].iloc[0])} test images after one warm-up image. "
            "Model loading and the CLIP zero-shot vocabulary encoding (one-off) are excluded.",
            "",
            "| Method | mean s | median s | std s |",
            "|---|---|---|---|",
        ]
        for _, t in timing.iterrows():
            lines.append(f"| {labels.get(t.method, t.method)} | {t.mean_s:.3f} | {t.median_s:.3f} | {t.std_s:.3f} |")
    return "\n".join(lines) + "\n"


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


def examples_markdown(picked, gts, raws, judgements, per_image, methods, labels) -> str:
    out = [
        "# Qualitative examples (test set)",
        "",
        "Legend: **bold ✓** = correct (supported by >= 2 captions); ~~strike ✗~~ = hallucinated "
        "(no caption mentions it); plain = mentioned by a caption but not supported.",
        "",
        "Selection is automatic and reproducible: a third random, a third the hybrid's lowest F1@10, "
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
