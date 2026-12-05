"""Reproduce the full evaluation.

    python -m captionscope.eval.run --config configs/eval.yaml
    python -m captionscope.eval.run --config configs/eval.yaml --limit 50   # smoke test

Steps: load COCO + fixed splits -> ground truth -> run/cached models ->
fit TF-IDF and CLIP vocabulary on the pool -> tune hybrid on dev ->
evaluate every method once on test -> latency benchmark -> write results/.
A --limit run writes to results/smoke/ so it never overwrites the real results.
"""
from __future__ import annotations

import argparse
import dataclasses
import itertools
import json
import random
import subprocess
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from captionscope.config import REPO_ROOT, hardware_string, load_config, pick_device, resolve
from captionscope.data import get_splits, image_path, load_coco_captions
from captionscope.eval.ground_truth import build_ground_truth_many, load_spacy
from captionscope.eval.metrics import image_metrics, judge_keywords, make_lemmatizer
from captionscope.eval.report import (
    aggregate,
    choose_examples,
    examples_markdown,
    paired_diffs,
    summary_markdown,
)
from captionscope.extract.spacy_keywords import SpacyKeywords
from captionscope.extract.tfidf import CaptionTfidf
from captionscope.methods.captioner import BlipKeyBert, BlipTfidf
from captionscope.methods.clip_zeroshot import ClipZeroShot, build_vocabulary
from captionscope.methods.hybrid import Hybrid, HybridParams
from captionscope.methods.vlm import FlorenceKeywords
from captionscope.pipeline import ModelHub, RawOutputStore, time_stages

LABELS = {
    "blip_tfidf": "Captioner: BLIP + TF-IDF unigram (original code)",
    "blip_tfidf_bigram": "Captioner: BLIP + TF-IDF uni+bigram (original code)",
    "blip_keybert": "Captioner: BLIP + KeyBERT",
    "florence": "VLM only: Florence-2 (objects + detailed caption)",
    "clip_zeroshot": "CLIP zero-shot (1,000-word vocabulary)",
    "hybrid_noclip": "Ablation: hybrid without CLIP re-ranking",
    "captioner_clip": "Ablation: captioner candidates + CLIP re-rank",
    "vlm_clip": "Ablation: VLM candidates + CLIP re-rank",
    "hybrid": "Hybrid (main): captioner ∪ VLM, CLIP re-ranked",
}


def git_version() -> str:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, text=True).strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no", "--", "captionscope", "configs"], cwd=REPO_ROOT, text=True).strip()
        return sha + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def build_methods(cfg, hub, images, splits, nlp):
    sk = SpacyKeywords(cfg["ground_truth"]["spacy_model"], cfg["ground_truth"]["pos"])
    pool_docs = [" ".join(images[i].captions) for i in splits["pool"]]
    max_df = cfg["methods"]["tfidf_max_df"]
    tfidf_uni = CaptionTfidf((1, 1), max_df).fit(pool_docs)
    tfidf_bi = CaptionTfidf((1, 2), max_df).fit(pool_docs)
    vocab = build_vocabulary(
        [images[i].captions for i in splits["pool"]], nlp,
        cfg["methods"]["zeroshot_vocab_size"], cfg["ground_truth"]["pos"],
    )
    prompt = cfg["methods"]["clip_prompt"]
    hy = dict(clip=hub.clip, spacy_kw=sk, tfidf=tfidf_uni, keybert=hub.keybert)
    methods = {
        "blip_tfidf": BlipTfidf(tfidf_uni, sk, "blip_tfidf"),
        "blip_tfidf_bigram": BlipTfidf(tfidf_bi, sk, "blip_tfidf_bigram"),
        "blip_keybert": BlipKeyBert(hub.keybert, sk),
        "florence": FlorenceKeywords(sk),
        "clip_zeroshot": ClipZeroShot(hub.clip, vocab, prompt),
        "hybrid_noclip": Hybrid(**hy, use_clip=False, name="hybrid_noclip"),
        "captioner_clip": Hybrid(**hy, sources=("captioner",), name="captioner_clip"),
        "vlm_clip": Hybrid(**hy, sources=("vlm_objects", "vlm_caption"), name="vlm_clip"),
        "hybrid": Hybrid(**hy, name="hybrid"),
    }
    return methods, vocab


def evaluate(method, ids, raws, gts, lemmatize, ks, top_k):
    preds, judg, rows = {}, {}, []
    for i in ids:
        p = method.predict(raws[i], top_k=top_k)
        j = judge_keywords([k for k, _ in p], gts[i], lemmatize)
        preds[i], judg[i] = p, j
        rows.append({"method": method.name, "image_id": i, **image_metrics(j, gts[i], ks)})
    return preds, judg, rows


def tune_hybrid(hybrid: Hybrid, dev_ids, raws, gts, lemmatize, cfg, top_k):
    """Grid search on dev. Objective: mean F1@10, ties broken by mean P@5."""
    grid = cfg["hybrid"]
    ks = cfg["eval"]["ks"]
    rows = []
    cands = {i: hybrid.candidates(raws[i]) for i in dev_ids}
    for prompt in grid["prompts"]:
        for i in dev_ids:
            hybrid.score_candidates(raws[i], cands[i], prompt)
        for w, thr in itertools.product(grid["agreement_weight"], grid["min_score"]):
            params = HybridParams(prompt, w, thr)
            ms = [
                image_metrics(judge_keywords([k for k, _ in hybrid.rank(cands[i], params, top_k)], gts[i], lemmatize), gts[i], ks)
                for i in dev_ids
            ]
            df = pd.DataFrame(ms)
            rows.append({"prompt": prompt, "agreement_weight": w, "min_score": thr,
                         **{m: df[m].mean() for m in ["P@5", "P@10", "R@10", "F1@10", "halluc", "n_returned"]}})
    table = pd.DataFrame(rows).sort_values(["F1@10", "P@5"], ascending=False, kind="stable")
    best = table.iloc[0]
    min_score = None if pd.isna(best["min_score"]) else float(best["min_score"])
    return HybridParams(best["prompt"], float(best["agreement_weight"]), min_score), table


def measure_latency(hub, methods, paths, n_images):
    """Uncached end-to-end latency per method, batch size 1, after a warm-up image."""
    stage_rows, post = [], {m: [] for m in methods}
    for k, path in enumerate(tqdm(paths[: n_images + 1], desc="latency")):
        image = Image.open(path).convert("RGB")
        raw, t = time_stages(hub, image)
        for name, m in methods.items():
            if hasattr(hub.clip, "_text_cache"):
                hub.clip._text_cache.clear()      # no cross-image text-embedding reuse
            start = time.perf_counter()
            m.predict(raw)
            elapsed = time.perf_counter() - start
            if k > 0:
                post[name].append(sum(t[s] for s in m.stages) + elapsed)
        if k > 0:
            stage_rows.append(t)
    rows = []
    for name, v in post.items():
        v = np.array(v)
        rows.append({"method": name, "mean_s": v.mean(), "median_s": np.median(v), "std_s": v.std(), "n": len(v)})
    return pd.DataFrame(rows), pd.DataFrame(stage_rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/eval.yaml")
    ap.add_argument("--limit", type=int, default=None, help="evaluate only the first N test images (smoke test)")
    ap.add_argument("--skip-timing", action="store_true")
    ap.add_argument("--timing-images", type=int, default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    limit = args.limit or cfg["eval"].get("max_test_images")
    seed = cfg["seed"]
    random.seed(seed)
    np.random.seed(seed)
    import torch

    torch.manual_seed(seed)

    out_dir = resolve(cfg["results_dir"]) / ("smoke" if limit else "")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = pick_device(cfg["device"])
    hardware = hardware_string(device)
    print(f"device: {device} | {hardware}")

    images = load_coco_captions(cfg)
    splits = get_splits(cfg, images)
    test_ids = splits["test"][:limit] if limit else splits["test"]
    dev_ids = splits["dev"]

    nlp = load_spacy(cfg["ground_truth"]["spacy_model"])
    gts = build_ground_truth_many(
        [(i, images[i].captions) for i in test_ids + dev_ids], nlp,
        cfg["ground_truth"]["min_support"], cfg["ground_truth"]["pos"],
    )
    lemmatize = make_lemmatizer(nlp)

    hub = ModelHub(cfg, device)
    store = RawOutputStore(cfg)
    store.fill(hub, [(i, image_path(cfg, images[i])) for i in dev_ids], desc="dev models")
    store.fill(hub, [(i, image_path(cfg, images[i])) for i in test_ids], desc="test models")
    raws = {i: store.get(i) for i in test_ids + dev_ids}

    methods, vocab = build_methods(cfg, hub, images, splits, nlp)
    top_k = max(cfg["eval"]["ks"])

    print("tuning hybrid on dev ...")
    best, tuning = tune_hybrid(methods["hybrid"], dev_ids, raws, gts, lemmatize, cfg, top_k)
    tuning.to_csv(out_dir / "hybrid_dev_tuning.csv", index=False)
    for name in ["hybrid", "captioner_clip", "vlm_clip"]:
        methods[name].params = best
    print(f"best dev params: {best}")

    print("evaluating on test ...")
    all_rows, judgements, predictions = [], {}, {}
    for name, m in methods.items():
        preds, judg, rows = evaluate(m, test_ids, raws, gts, lemmatize, cfg["eval"]["ks"], top_k)
        predictions[name], judgements[name] = preds, {
            i: [dataclasses.asdict(x) for x in js] for i, js in judg.items()
        }
        all_rows += rows
    per_image = pd.DataFrame(all_rows)
    per_image.to_csv(out_dir / "per_image_metrics.csv", index=False)

    with open(out_dir / "predictions_test.jsonl", "w") as f:
        for i in test_ids:
            f.write(json.dumps({
                "image_id": i,
                "blip_caption": raws[i].blip_caption,
                "florence_caption": raws[i].florence_caption,
                "florence_objects": sorted({o["label"] for o in raws[i].florence_objects}),
                "ground_truth": sorted(gts[i].supported),
                "predictions": {n: predictions[n][i] for n in methods},
            }) + "\n")

    e = cfg["eval"]
    agg = aggregate(per_image, e["bootstrap_samples"], e["ci"], seed)
    agg.to_csv(out_dir / "metrics.csv", index=False)
    others = [n for n in methods if n != "hybrid"]
    diffs = paired_diffs(per_image, "hybrid", others, ["P@5", "F1@10", "halluc"], e["bootstrap_samples"], e["ci"], seed)
    diffs.to_csv(out_dir / "paired_differences.csv", index=False)

    timing = None
    if not args.skip_timing:
        n_t = args.timing_images or e.get("timing_images", 50)
        timing, stages = measure_latency(hub, methods, [image_path(cfg, images[i]) for i in test_ids], min(n_t, len(test_ids) - 1))
        timing["hardware"] = hardware
        timing.to_csv(out_dir / "timing.csv", index=False)
        stages.describe().T.to_csv(out_dir / "timing_stages.csv")

    meta = {
        "n_test": len(test_ids), "n_dev": len(dev_ids), "seed": seed,
        "spacy": cfg["ground_truth"]["spacy_model"], "min_support": cfg["ground_truth"]["min_support"],
        "hardware": hardware, "git": git_version(),
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "ci": e["ci"], "n_boot": e["bootstrap_samples"],
    }
    best_dict = {"prompt": best.prompt, "agreement_weight": best.agreement_weight, "min_score": best.min_score}
    (out_dir / "summary.md").write_text(summary_markdown(agg, diffs, timing, LABELS, meta, best_dict))
    (out_dir / "run_meta.json").write_text(json.dumps({**meta, "hybrid_params": best_dict,
                                                       "zeroshot_vocab_size": len(vocab)}, indent=2))

    picked = choose_examples(per_image, "hybrid", e["n_examples"], seed)
    (out_dir / "examples.md").write_text(
        examples_markdown(picked, gts, raws, judgements, per_image, list(methods), LABELS)
    )
    print((out_dir / "summary.md").read_text())
    print(f"wrote results to {out_dir}")


if __name__ == "__main__":
    main()
