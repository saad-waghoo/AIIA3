"""Reproduce the full evaluation.

    python -m captionscope.eval.run --config configs/eval.yaml
    python -m captionscope.eval.run --config configs/eval.yaml --limit 50   # smoke test

Steps:
  1. load COCO + the fixed seed-42 splits (test / dev / train / fit)
  2. ground truth from human captions; run (or load cached) model outputs
  3. fit TF-IDF and the CLIP vocabulary on FIT captions
  4. tune both CLIP hybrids on DEV
  5. train the learned re-ranker on TRAIN (C chosen on DEV by log loss) and
     pick its adaptive-length threshold on DEV; Platt-scale the CLIP hybrid on TRAIN
  6. evaluate every method ONCE on TEST (exact + synonym metrics), calibration,
     latency; then the same frozen methods on Flickr30k (transfer)
  7. write results/ (tables, figures, examples)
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
from captionscope.data import (
    flickr_image_path,
    get_splits,
    image_path,
    load_coco_captions,
    load_flickr30k,
)
from captionscope.eval.calibration import PlattScaler, brier, ece, reliability
from captionscope.eval.ground_truth import build_ground_truth_many, load_spacy
from captionscope.eval.metrics import image_metrics, judge_keywords, make_lemmatizer
from captionscope.eval.report import (
    METRICS,
    SYN_METRICS,
    aggregate,
    choose_examples,
    diffs_table,
    examples_markdown,
    metric_table,
    paired_diffs,
)
from captionscope.extract.spacy_keywords import SpacyKeywords
from captionscope.extract.tfidf import CaptionTfidf
from captionscope.methods.captioner import BlipKeyBert, BlipTfidf
from captionscope.methods.clip_zeroshot import ClipZeroShot, build_vocabulary
from captionscope.methods.hybrid import Hybrid, HybridParams
from captionscope.methods.reranker import LEARNED_SOURCES, LearnedReranker, document_frequency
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
    "hybrid_short": "Ablation: hybrid with Florence short caption (no detailed)",
    "hybrid": "Hybrid: captioner ∪ VLM, CLIP re-ranked",
    "hybrid_learned": "Hybrid + learned re-ranker (top 10)",
    "hybrid_learned_adaptive": "Hybrid + learned re-ranker, adaptive length",
}
MAIN = "hybrid_learned_adaptive"
BASELINE = "blip_tfidf"


def git_version() -> str:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, text=True).strip()
        dirty = subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=no", "--", "captionscope", "configs"],
            cwd=REPO_ROOT, text=True,
        ).strip()
        return sha + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


# ---------------------------------------------------------------- methods

def build_methods(cfg, hub, images, splits, nlp):
    gt_cfg = cfg["ground_truth"]
    sk = SpacyKeywords(gt_cfg["spacy_model"], gt_cfg["pos"])
    fit = splits["fit"]
    fit_docs = [" ".join(images[i].captions) for i in fit]
    max_df = cfg["methods"]["tfidf_max_df"]
    tfidf_uni = CaptionTfidf((1, 1), max_df).fit(fit_docs)
    tfidf_bi = CaptionTfidf((1, 2), max_df).fit(fit_docs)
    fit_caps = [images[i].captions for i in fit]
    vocab = build_vocabulary(fit_caps, nlp, cfg["methods"]["zeroshot_vocab_size"], gt_cfg["pos"])
    prior = document_frequency(fit_caps, nlp, gt_cfg["pos"])
    prompt = cfg["methods"]["clip_prompt"]
    hy = dict(clip=hub.clip, spacy_kw=sk, tfidf=tfidf_uni, keybert=hub.keybert)
    learned_base = Hybrid(**hy, sources=LEARNED_SOURCES, name="learned_base")
    methods = {
        "blip_tfidf": BlipTfidf(tfidf_uni, sk, "blip_tfidf"),
        "blip_tfidf_bigram": BlipTfidf(tfidf_bi, sk, "blip_tfidf_bigram"),
        "blip_keybert": BlipKeyBert(hub.keybert, sk),
        "florence": FlorenceKeywords(sk),
        "clip_zeroshot": ClipZeroShot(hub.clip, vocab, prompt),
        "hybrid_noclip": Hybrid(**hy, use_clip=False, name="hybrid_noclip"),
        "captioner_clip": Hybrid(**hy, sources=("captioner",), name="captioner_clip"),
        "vlm_clip": Hybrid(**hy, sources=("vlm_objects", "vlm_caption"), name="vlm_clip"),
        "hybrid_short": Hybrid(**hy, sources=("captioner", "vlm_objects", "vlm_short"), name="hybrid_short"),
        "hybrid": Hybrid(**hy, name="hybrid"),
        "hybrid_learned": LearnedReranker(learned_base, prior, len(fit), nlp, name="hybrid_learned"),
        "hybrid_learned_adaptive": LearnedReranker(learned_base, prior, len(fit), nlp,
                                                   name="hybrid_learned_adaptive", adaptive=True),
    }
    return methods, vocab


def evaluate(method, ids, raws, gts, lemmatize, ks, top_k, synonyms):
    preds, judg, rows = {}, {}, []
    for i in tqdm(ids, desc=method.name, leave=False):
        p = method.predict(raws[i], top_k=top_k)
        j = judge_keywords([k for k, _ in p], gts[i], lemmatize, use_synonyms=synonyms)
        preds[i], judg[i] = p, j
        rows.append({"method": method.name, "image_id": i, **image_metrics(j, gts[i], ks, synonyms)})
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
            rows.append({"method": hybrid.name, "prompt": prompt, "agreement_weight": w, "min_score": thr,
                         **{m: df[m].mean() for m in ["P@5", "P@10", "R@10", "F1@10", "halluc", "n_returned"]}})
    table = pd.DataFrame(rows).sort_values(["F1@10", "P@5"], ascending=False, kind="stable")
    best = table.iloc[0]
    min_score = None if pd.isna(best["min_score"]) else float(best["min_score"])
    return HybridParams(best["prompt"], float(best["agreement_weight"]), min_score), table


def candidate_dataset(rr: LearnedReranker, ids, raws, gts, lemmatize):
    """Features and 0/1 labels (keyword is a supported ground-truth keyword) for all candidates."""
    X, y, groups = [], [], []
    for i in tqdm(ids, desc="candidates", leave=False):
        cands, F = rr.scored_candidates(raws[i])
        if not cands:
            continue
        j = judge_keywords([c.keyword for c in cands], gts[i], lemmatize)
        X.append(F)
        y.extend(int(x.correct) for x in j)
        groups.extend([i] * len(cands))
    return np.vstack(X), np.asarray(y), groups


def train_reranker(methods, train_ids, dev_ids, raws, gts, lemmatize, cfg, top_k):
    from sklearn.metrics import log_loss, roc_auc_score

    rr, rr_ad = methods["hybrid_learned"], methods["hybrid_learned_adaptive"]
    Xtr, ytr, _ = candidate_dataset(rr, train_ids, raws, gts, lemmatize)
    Xdv, ydv, _ = candidate_dataset(rr, dev_ids, raws, gts, lemmatize)
    c_rows = []
    for C in cfg["reranker"]["C"]:
        rr.fit(Xtr, ytr, C)
        p = rr.proba(Xdv)
        c_rows.append({"C": C, "dev_log_loss": log_loss(ydv, p), "dev_auc": roc_auc_score(ydv, p)})
    c_table = pd.DataFrame(c_rows)
    best_C = float(c_table.sort_values("dev_log_loss").iloc[0]["C"])
    rr.fit(Xtr, ytr, best_C)
    rr_ad.model = rr.model

    # adaptive threshold on dev: maximise F1 over the returned set
    ranked = {i: rr.ranked(raws[i]) for i in dev_ids}
    t_rows = []
    for t in cfg["reranker"]["thresholds"]:
        ms = []
        for i in dev_ids:
            sel = rr.select(ranked[i], top_k, t)
            ms.append(image_metrics(judge_keywords([c.keyword for c, _ in sel], gts[i], lemmatize), gts[i], cfg["eval"]["ks"]))
        df = pd.DataFrame(ms)
        t_rows.append({"threshold": t, **{m: df[m].mean() for m in ["P(ret)", "R@10", "F1(ret)", "halluc", "n_returned"]}})
    t_table = pd.DataFrame(t_rows)
    best_t = float(t_table.sort_values(["F1(ret)", "threshold"], ascending=[False, False]).iloc[0]["threshold"])
    rr_ad.threshold = best_t
    info = {"C": best_C, "threshold": best_t, "n_train_candidates": int(len(ytr)),
            "train_positive_rate": float(ytr.mean()), "coefficients": rr.coefficients()}
    return info, c_table, t_table


def fit_platt(hybrid: Hybrid, train_ids, raws, gts, lemmatize) -> PlattScaler:
    """Map the CLIP hybrid's ranking score to P(correct), fitted on train candidates."""
    scores, labels = [], []
    for i in train_ids:
        ranked = hybrid.predict(raws[i], top_k=10**6)
        j = judge_keywords([k for k, _ in ranked], gts[i], lemmatize)
        scores += [s for _, s in ranked]
        labels += [int(x.correct) for x in j]
    return PlattScaler().fit(scores, labels)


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


def ensure_outputs(store, hub, items, desc, cache_only):
    if cache_only:
        missing = store.missing([i for i, _ in items])
        if missing:
            raise SystemExit(f"--cache-only: {len(missing)} {desc} images have no cached model outputs")
        return
    store.fill(hub, items, desc=desc)


def run_methods(methods, ids, raws, gts, lemmatize, cfg, top_k, synonyms):
    all_rows, judgements, predictions = [], {}, {}
    for name, m in methods.items():
        preds, judg, rows = evaluate(m, ids, raws, gts, lemmatize, cfg["eval"]["ks"], top_k, synonyms)
        predictions[name] = preds
        judgements[name] = {i: [dataclasses.asdict(x) for x in js] for i, js in judg.items()}
        all_rows += rows
    return pd.DataFrame(all_rows), judgements, predictions


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/eval.yaml")
    ap.add_argument("--limit", type=int, default=None, help="evaluate only the first N test images (smoke test)")
    ap.add_argument("--skip-timing", action="store_true")
    ap.add_argument("--skip-flickr", action="store_true")
    ap.add_argument("--cache-only", action="store_true", help="never run models; fail if outputs are not cached")
    ap.add_argument("--timing-images", type=int, default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    e = cfg["eval"]
    limit = args.limit or e.get("max_test_images")
    seed = cfg["seed"]
    random.seed(seed)
    np.random.seed(seed)
    import torch

    torch.manual_seed(seed)
    synonyms = bool(e.get("synonyms", False))
    if synonyms:
        from captionscope.eval.synonyms import ensure_wordnet

        ensure_wordnet()

    out_dir = resolve(cfg["results_dir"]) / ("smoke" if limit else "")
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)
    device = pick_device(cfg["device"])
    hardware = hardware_string(device)
    print(f"device: {device} | {hardware}")

    images = load_coco_captions(cfg)
    splits = get_splits(cfg, images)
    test_ids = splits["test"][:limit] if limit else splits["test"]
    dev_ids, train_ids = splits["dev"], splits["train"]

    nlp = load_spacy(cfg["ground_truth"]["spacy_model"])
    gt_args = (nlp, cfg["ground_truth"]["min_support"], cfg["ground_truth"]["pos"])
    gts = build_ground_truth_many([(i, images[i].captions) for i in test_ids + dev_ids + train_ids], *gt_args)
    lemmatize = make_lemmatizer(nlp)

    hub = ModelHub(cfg, device)
    store = RawOutputStore(cfg)
    for name, ids in [("dev", dev_ids), ("train", train_ids), ("test", test_ids)]:
        ensure_outputs(store, hub, [(i, image_path(cfg, images[i])) for i in ids], name, args.cache_only)
    raws = {i: store.get(i) for i in test_ids + dev_ids + train_ids}

    methods, vocab = build_methods(cfg, hub, images, splits, nlp)
    top_k = max(e["ks"])

    # ---- tuning on dev (both CLIP hybrids) ----
    print("tuning hybrids on dev ...")
    best, tuning = tune_hybrid(methods["hybrid"], dev_ids, raws, gts, lemmatize, cfg, top_k)
    best_short, tuning_short = tune_hybrid(methods["hybrid_short"], dev_ids, raws, gts, lemmatize, cfg, top_k)
    pd.concat([tuning, tuning_short]).to_csv(out_dir / "hybrid_dev_tuning.csv", index=False)
    for name in ["hybrid", "captioner_clip", "vlm_clip"]:
        methods[name].params = best
    methods["hybrid_short"].params = best_short
    methods["hybrid_learned"].base.params = HybridParams(best.prompt, 0.0, None)
    print(f"hybrid: {best} | hybrid_short: {best_short}")

    # ---- learned re-ranker (train) + adaptive threshold (dev) ----
    print("training learned re-ranker ...")
    rr_info, c_table, t_table = train_reranker(methods, train_ids, dev_ids, raws, gts, lemmatize, cfg, top_k)
    c_table.to_csv(out_dir / "reranker_dev_C.csv", index=False)
    t_table.to_csv(out_dir / "reranker_dev_thresholds.csv", index=False)
    print(f"re-ranker: C={rr_info['C']} threshold={rr_info['threshold']}")

    # ---- Platt scaling of the CLIP hybrid score (train) ----
    platt = fit_platt(methods["hybrid"], train_ids, raws, gts, lemmatize)

    # ---- test ----
    print("evaluating on test ...")
    per_image, judgements, predictions = run_methods(methods, test_ids, raws, gts, lemmatize, cfg, top_k, synonyms)
    per_image.to_csv(out_dir / "per_image_metrics.csv", index=False)
    with open(out_dir / "predictions_test.jsonl", "w") as f:
        for i in test_ids:
            f.write(json.dumps({
                "image_id": i,
                "blip_caption": raws[i].blip_caption,
                "florence_caption": raws[i].florence_caption,
                "florence_short": raws[i].florence_short,
                "florence_objects": sorted({o["label"] for o in raws[i].florence_objects}),
                "ground_truth": sorted(gts[i].supported),
                "predictions": {n: predictions[n][i] for n in methods},
            }) + "\n")

    agg = aggregate(per_image, e["bootstrap_samples"], e["ci"], seed)
    agg.to_csv(out_dir / "metrics.csv", index=False)
    diff_metrics = ["P@5", "F1@10", "F1(ret)", "halluc"]
    diffs_main = paired_diffs(per_image, MAIN, [n for n in methods if n != MAIN], diff_metrics,
                              e["bootstrap_samples"], e["ci"], seed)
    diffs_hybrid = paired_diffs(per_image, "hybrid", [n for n in methods if n != "hybrid"], diff_metrics,
                                e["bootstrap_samples"], e["ci"], seed)
    pd.concat([diffs_main, diffs_hybrid]).to_csv(out_dir / "paired_differences.csv", index=False)

    # ---- calibration on test ----
    n_bins = cfg["reranker"]["calibration_bins"]
    cal_sets = {
        "CLIP hybrid + Platt scaling": (
            [p for i in test_ids for p in platt([s for _, s in predictions["hybrid"][i]])],
            [x["correct"] for i in test_ids for x in judgements["hybrid"][i]],
        ),
        "Learned re-ranker": (
            [s for i in test_ids for _, s in predictions["hybrid_learned"][i]],
            [x["correct"] for i in test_ids for x in judgements["hybrid_learned"][i]],
        ),
    }
    cal_rows, curves, eces = [], {}, {}
    for label, (conf, corr) in cal_sets.items():
        eces[label] = ece(conf, corr, n_bins)
        curves[label] = reliability(conf, corr, n_bins)
        cal_rows.append({"score": label, "ECE": eces[label], "Brier": brier(conf, corr),
                         "mean_confidence": float(np.mean(conf)), "accuracy": float(np.mean(corr)), "n_keywords": len(conf)})
    calib = pd.DataFrame(cal_rows)
    calib.to_csv(out_dir / "calibration.csv", index=False)
    pd.DataFrame([{**r, "score": k} for k, rows in curves.items() for r in rows]).to_csv(
        out_dir / "calibration_bins.csv", index=False)

    from captionscope.eval.figures import reliability_plot, threshold_plot

    reliability_plot(curves, eces, out_dir / "figures" / "calibration.png")
    threshold_plot(t_table.to_dict("records"), rr_info["threshold"], out_dir / "figures" / "threshold_tradeoff.png")

    # ---- Flickr30k transfer ----
    f_agg = f_diffs = None
    n_f30k = 0
    if not args.skip_flickr and "flickr30k" in cfg:
        print("evaluating on Flickr30k ...")
        f30k = load_flickr30k(cfg)
        f_ids = sorted(f30k)[:limit] if limit else sorted(f30k)
        n_f30k = len(f_ids)
        ensure_outputs(store, hub, [(i, flickr_image_path(cfg, f30k[i])) for i in f_ids], "flickr30k", args.cache_only)
        f_gts = build_ground_truth_many([(i, f30k[i].captions) for i in f_ids], *gt_args)
        f_raws = {i: store.get(i) for i in f_ids}
        f_per, _, _ = run_methods(methods, f_ids, f_raws, f_gts, lemmatize, cfg, top_k, synonyms)
        (out_dir / "flickr30k").mkdir(exist_ok=True)
        f_per.to_csv(out_dir / "flickr30k" / "per_image_metrics.csv", index=False)
        f_agg = aggregate(f_per, e["bootstrap_samples"], e["ci"], seed)
        f_agg.to_csv(out_dir / "flickr30k" / "metrics.csv", index=False)
        f_diffs = paired_diffs(f_per, MAIN, [BASELINE, "hybrid"], diff_metrics, e["bootstrap_samples"], e["ci"], seed)
        f_diffs.to_csv(out_dir / "flickr30k" / "paired_differences.csv", index=False)

    # ---- latency ----
    timing = None
    if not args.skip_timing:
        n_t = args.timing_images or e.get("timing_images", 50)
        timing, stages = measure_latency(hub, methods, [image_path(cfg, images[i]) for i in test_ids], min(n_t, len(test_ids) - 1))
        timing["hardware"] = hardware
        timing.to_csv(out_dir / "timing.csv", index=False)
        stages.describe().T.to_csv(out_dir / "timing_stages.csv")

    # ---- summary ----
    meta = {
        "n_test": len(test_ids), "n_dev": len(dev_ids), "n_train": len(train_ids), "n_fit": len(splits["fit"]),
        "n_flickr30k": n_f30k, "seed": seed,
        "spacy": cfg["ground_truth"]["spacy_model"], "min_support": cfg["ground_truth"]["min_support"],
        "hardware": hardware, "git": git_version(),
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "ci": e["ci"], "n_boot": e["bootstrap_samples"],
    }
    hp = lambda p: {"prompt": p.prompt, "agreement_weight": p.agreement_weight, "min_score": p.min_score}  # noqa: E731
    lat = {} if timing is None else {r.method: f"{r.mean_s:.3f}" for r in timing.itertuples()}
    order = list(methods)
    md = [
        "# CaptionScope evaluation summary",
        "",
        f"- Test: MS COCO val2017, {meta['n_test']} images (seed {seed}). Tuning: separate {meta['n_dev']}-image dev set. "
        f"Re-ranker training: {meta['n_train']} train images. TF-IDF / vocabulary: captions of {meta['n_fit']} fit images.",
        f"- Ground truth: spaCy ({meta['spacy']}) NOUN/ADJ/VERB lemmas in >= {meta['min_support']} of 5 captions",
        f"- Hardware: {hardware}; code `{meta['git']}`, run {meta['timestamp']}",
        f"- Means with {int(e['ci'] * 100)}% bootstrap CIs ({e['bootstrap_samples']} resamples over images). ↓ = lower is better.",
        "",
        "## COCO test set (exact matching)",
        "",
        metric_table(agg, METRICS, LABELS, {"Latency s/img": lat}, order),
    ]
    if synonyms:
        md += ["", "## COCO test set, synonym-aware matching (WordNet first sense)", "",
               metric_table(agg, SYN_METRICS, LABELS, methods=order)]
    md += [
        "", "## Settings chosen on dev / train", "",
        f"- CLIP hybrid: `{hp(best)}`",
        f"- Hybrid with short caption: `{hp(best_short)}`",
        f"- Learned re-ranker: logistic regression, C = {rr_info['C']} (dev log loss), adaptive threshold = "
        f"{rr_info['threshold']} (dev F1 over returned words), trained on {rr_info['n_train_candidates']} candidates "
        f"({rr_info['train_positive_rate']:.1%} positive)",
        f"- Re-ranker coefficients (standardised features): `{rr_info['coefficients']}`",
        "",
        f"## Paired differences: {LABELS[MAIN]} minus each method", "",
        "Positive = higher for the main method. For hallucination, negative is better.", "",
        diffs_table(diffs_main, LABELS),
        "", f"## Paired differences: {LABELS['hybrid']} minus each method", "",
        diffs_table(diffs_hybrid, LABELS),
        "", "## Calibration of confidence scores (COCO test, returned keywords)", "",
        "| Score | ECE ↓ | Brier ↓ | Mean confidence | Accuracy | Keywords |", "|---|---|---|---|---|---|",
        *[f"| {r.score} | {r.ECE:.3f} | {r.Brier:.3f} | {r.mean_confidence:.3f} | {r.accuracy:.3f} | {r.n_keywords} |"
          for r in calib.itertuples()],
        "", "![Calibration](figures/calibration.png)", "", "![Threshold trade-off](figures/threshold_tradeoff.png)",
    ]
    if f_agg is not None:
        md += ["", f"## Flickr30k 1k test split (transfer: everything fitted and tuned on COCO), {n_f30k} images", "",
               metric_table(f_agg, METRICS, LABELS, methods=order), "",
               f"Paired differences on Flickr30k, {LABELS[MAIN]} minus:", "", diffs_table(f_diffs, LABELS)]
        if synonyms:
            md += ["", "Flickr30k, synonym-aware:", "", metric_table(f_agg, SYN_METRICS, LABELS, methods=order)]
    if timing is not None:
        md += ["", "## Inference time", "",
               f"End-to-end per-image latency at batch size 1 on {hardware}, mean over {int(timing['n'].iloc[0])} "
               "test images after one warm-up image. Model loading and one-off setup (CLIP vocabulary encoding) excluded.",
               "", "| Method | mean s | median s | std s |", "|---|---|---|---|",
               *[f"| {LABELS.get(t.method, t.method)} | {t.mean_s:.3f} | {t.median_s:.3f} | {t.std_s:.3f} |"
                 for t in timing.itertuples()]]
    (out_dir / "summary.md").write_text("\n".join(md) + "\n")
    (out_dir / "run_meta.json").write_text(json.dumps({
        **meta, "hybrid_params": hp(best), "hybrid_short_params": hp(best_short),
        "reranker": rr_info, "zeroshot_vocab_size": len(vocab),
        "platt": {"coef": float(platt.lr.coef_[0][0]), "intercept": float(platt.lr.intercept_[0])},
    }, indent=2))

    # re-ranker model for the demo
    import joblib

    joblib.dump(methods["hybrid_learned"].model, out_dir / "reranker.joblib")

    picked = choose_examples(per_image, MAIN, e["n_examples"], seed)
    (out_dir / "examples.md").write_text(
        examples_markdown(picked, gts, raws, judgements, per_image, order, LABELS, main=MAIN)
    )
    print((out_dir / "summary.md").read_text())
    print(f"wrote results to {out_dir}")


if __name__ == "__main__":
    main()
