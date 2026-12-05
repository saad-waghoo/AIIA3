# CaptionScope: ranked keywords for an image, evaluated on MS COCO and Flickr30k

[![tests](https://github.com/saad-waghoo/AIIA3/actions/workflows/tests.yml/badge.svg)](https://github.com/saad-waghoo/AIIA3/actions/workflows/tests.yml)

Upload an image with **no caption** and CaptionScope returns ranked keywords, each with a calibrated
confidence (an estimate of the chance the word is right). The project compares several ways of doing
this, from the original TF-IDF approach (now the baseline) to a hybrid that pools candidates from an
image captioner and a vision-language model, re-ranks them with CLIP and a learned re-ranker, and
returns fewer words when it is unsure. Everything is evaluated on 1,000 MS COCO images with bootstrap
confidence intervals, and on Flickr30k to test transfer to a second dataset.

**Project page:** https://huggingface.co/spaces/saadwaghoo/captionscope
(the interactive demo runs locally for now; see [Demo](#demo-gradio-hugging-face-spaces-ready))

![CaptionScope demo: pick a photo, choose Find keywords, and compare five methods' ranked keywords with their scores](docs/demo.gif)

> Started as a TF-IDF keyword extractor for Flickr8k captions (still in `src/` and `main.py`, see
> [Original project](#original-project-tf-idf-on-flickr8k)). That code is reused unchanged as a baseline.

## Problem

Given only pixels, produce a short ranked list of words a person would use to describe the image
(objects, attributes, actions). Two failure modes matter: **missing** the important content (low
recall) and **hallucinating** things that are not there.

## Methods

Each component is a separate, swappable module (`captionscope/models`, `captionscope/extract`,
`captionscope/methods`). Model names and settings live in [`configs/eval.yaml`](configs/eval.yaml).

| Method (id) | How it works | Score shown |
|---|---|---|
| Captioner + TF-IDF (`blip_tfidf`, `blip_tfidf_bigram`) | BLIP-base caption, then the **original** `src/` TF-IDF code (unigram, or unigram+bigram). IDF is fitted on held-out COCO captions (the "pool" split). | TF-IDF weight |
| Captioner + KeyBERT (`blip_keybert`) | BLIP caption, then KeyBERT with all-MiniLM-L6-v2. | KeyBERT cosine |
| VLM only (`florence`) | Florence-2-base. It is task-prompted, not instruction-following, so we use its `<OD>` object labels (largest total box area first) followed by content words of its `<MORE_DETAILED_CAPTION>`. | none (no native confidence) |
| CLIP zero-shot (`clip_zeroshot`) | CLIP ViT-B/32 scores a fixed vocabulary: the 1,000 most frequent content lemmas in the pool captions. | CLIP cosine |
| CLIP hybrid (`hybrid`) | Union of candidates from the captioner (all BLIP content words + TF-IDF + KeyBERT) and the VLM (OD labels + detailed-caption words), re-ranked by CLIP cosine plus an optional bonus per extra source that agrees. Prompt template, agreement bonus and score threshold are tuned on dev only. | CLIP cosine (+ bonus); Platt-scaled to a probability for the calibration analysis |
| Learned re-ranker (`hybrid_learned`) | The same candidates plus Florence-2's one-sentence caption, scored by a **logistic regression** trained on 1,000 separate COCO images. 17 features per candidate: CLIP score (raw, z-scored within the image, rank), which models proposed it and at what rank, detection box area, part of speech, and how common the word is in COCO captions. Returns the top 10 by probability. | P(correct), calibrated |
| **Learned + adaptive length (main, `hybrid_learned_adaptive`)** | As above, but returns only candidates whose probability clears a threshold chosen on dev (at least one word is always returned). Aimed at the hybrid's main weakness: padding the list with words no caption supports. | P(correct), calibrated |

Ablations: `hybrid_noclip` (same candidates ranked by source agreement, no CLIP),
`captioner_clip` (captioner candidates only, CLIP re-ranked), `vlm_clip` (VLM candidates only, CLIP re-ranked),
`hybrid_short` (Florence-2's one-sentence `<CAPTION>` instead of its long description, to test whether the
long description is what causes hallucinations). Together with `blip_*` and `florence` these give
captioner-only vs VLM-only, with vs without CLIP, and hand-tuned vs learned ranking.

## Evaluation design

- **Data:** MS COCO 2017 **val** captions (5,000 images, 5 human captions each; 2 of the sampled
  images have 6). A fixed shuffle with **seed 42** cuts it into four disjoint splits:

  | Split | Images | Used for |
  |---|---|---|
  | test | 1,000 | reported results only, evaluated once |
  | dev | 200 | all tuning: hybrid grid, re-ranker regularisation, adaptive threshold |
  | train | 1,000 | training the learned re-ranker and Platt scaling |
  | fit | 2,800 | captions only: TF-IDF IDF weights, CLIP vocabulary, word-frequency feature |

  No method or tuning step sees test captions.
- **Second test set (transfer):** the standard Flickr30k 1,000-image test split (Karpathy split).
  Nothing is refitted or retuned on it: every method is applied exactly as frozen on COCO.
- **Ground truth:** every caption is processed with spaCy `en_core_web_sm`. We keep lower-cased lemmas
  of alphabetic, non-stop-word tokens tagged NOUN, ADJ or VERB. A lemma is a **supported keyword** if it
  appears in **at least 2** of the image's captions. Requiring 2 captions filters out one annotator's
  idiosyncrasies while keeping the main content.
- **Matching:** predicted keywords are lemmatised the same way, and surface forms are mapped to the lemma
  the captions used (so "skiing" matches "ski"). A multi-word keyword is correct only if all its
  content words are supported. A repeated keyword (e.g. "dogs" after "dog") is never counted twice.
- **Metrics per image**, averaged over the test images:
  - **P@5, P@10:** distinct correct keywords in the top k, divided by k. Returning fewer than k counts
    the empty slots as wrong; we also report the average number returned.
  - **R@10:** share of the supported keywords covered by the top 10.
  - **F1@10:** harmonic mean of P@10 and R@10.
  - **Hallucination rate:** share of returned keywords (top 10) that **no** caption mentions at all,
    in any part of speech. A multi-word keyword counts as mentioned only if one caption contains all its words.
  - **P (returned), F1 (returned):** precision over the words actually returned, and its F1 with R@10.
    These score variable-length output fairly; P@k would count every unused slot as an error.
  - **Synonym-aware variants (`_syn`):** the same metrics, but a keyword also counts if it shares
    WordNet's most frequent sense with a supported keyword ("sofa" for "couch", "bike" for "bicycle").
    Hypernyms ("animal" for "dog") are not accepted. Exact matching stays the primary metric.
  - **Calibration:** on the test set, keywords are grouped by stated confidence, and each group's average
    confidence is compared with how often its keywords were actually correct (expected calibration error,
    ECE) and Brier score.
- **Uncertainty:** 95% percentile bootstrap CIs (1,000 resamples over images), plus paired-bootstrap
  differences between the hybrid and every other method.
- **Tuning:** the CLIP hybrids' prompt template, agreement bonus and minimum CLIP score are grid-searched
  on **dev** (objective: F1@10). The re-ranker's regularisation strength is chosen by dev log loss, and
  its adaptive threshold by dev F1 (returned). Each chosen setting is then applied **once** to test.
- **Latency:** uncached end-to-end time per image at batch size 1, mean over 50 test images after a
  warm-up, on the hardware stated in the results.

### Limits of this ground truth

- **Synonyms and hypernyms count as wrong** in the primary metric: "puppy" vs "dog", "sofa" vs "couch",
  "animal" vs "cat". This penalises the VLM and CLIP methods, whose vocabulary differs from COCO annotators',
  more than the BLIP methods, because BLIP was trained on COCO-style captions. The synonym-aware metrics
  recover true synonyms but deliberately not hypernyms.
- **"Hallucination" is a lower bound on caption support, not on visual truth:** five captions describe
  only part of an image. A keyword that is visibly correct but unmentioned (a lamp in the background) is
  counted as a hallucination.
- **Tagging noise:** spaCy tags short captions imperfectly (e.g. "surfboard" occasionally tagged ADJ),
  and its rule-based lemmatiser has known errors. One frequent one ("riding" → "rid") is patched in
  `captionscope/eval/ground_truth.py`.
- **Multi-word concepts** such as "hot dog" or "fire hydrant" are split into words.
- **Bias:** COCO's 80 object categories bias the captions, and therefore the ground truth, towards those objects.

## Results

All numbers come from `python -m captionscope.eval.run --config configs/eval.yaml`; the generated
tables are in [`results/summary.md`](results/summary.md) and [`results/metrics.csv`](results/metrics.csv).

> **Final results are being generated.** The learned re-ranker and the Flickr30k evaluation need
> about an hour of model inference. Until that run lands, [`results/summary.md`](results/summary.md)
> holds the earlier baseline run (commit `1eeae90`: 1,000 COCO test images, before the train/fit split,
> re-ranker, synonym metrics and Flickr30k were added). The final run will change those numbers slightly,
> because TF-IDF and the CLIP vocabulary are now fitted on the 2,800-image fit split instead of 3,800 images.

## Reproduce

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_coco.py --config configs/eval.yaml   # ~241 MB zip + ~350 MB images, into data/coco (git-ignored)
python scripts/download_flickr30k.py --config configs/eval.yaml   # ~142 MB, into data/flickr30k (git-ignored)
python -m pytest                                              # unit tests
python -m captionscope.eval.run --config configs/eval.yaml --limit 50   # smoke test -> results/smoke/
python -m captionscope.eval.run --config configs/eval.yaml              # full run -> results/
```

- Model outputs are cached in `cache/` (keyed by model name and generation settings), so reruns and
  re-tuning take seconds. Delete `cache/` to recompute from scratch. `--cache-only` refuses to run
  any model, and `--skip-flickr` / `--skip-timing` skip those parts.
- The synonym metric downloads WordNet (~11 MB) into `data/nltk_data/` on first use. Set
  `eval.synonyms: false` in the config to skip it.
- **Tests:** `python -m pytest` runs 37 unit tests (ground truth, metrics, extraction, methods, re-ranker,
  calibration, demo rendering). GitHub Actions runs them on every push (`.github/workflows/tests.yml`)
  with the light dependencies in `requirements-ci.txt`.
- Runs on CPU (slow), Apple-silicon GPU (MPS) or CUDA. `device: auto` in the config picks the best available.
- **Colab:** [`notebooks/colab_eval.ipynb`](notebooks/colab_eval.ipynb) runs the whole evaluation on a free T4.

Outputs in `results/`:

| File | Contents |
|---|---|
| `metrics.csv` | mean and 95% CI for every method × metric (exact and synonym-aware) |
| `summary.md` | all tables: results, settings chosen on dev/train, paired differences, calibration, Flickr30k, latency |
| `paired_differences.csv` | main method (and CLIP hybrid) minus each other method, paired bootstrap |
| `per_image_metrics.csv` | every metric for every test image and method |
| `predictions_test.jsonl` | captions, ground truth and every method's keywords per image |
| `hybrid_dev_tuning.csv` | the full dev-set grid search for both CLIP hybrids |
| `reranker_dev_C.csv`, `reranker_dev_thresholds.csv` | re-ranker model selection and threshold sweep on dev |
| `calibration.csv`, `calibration_bins.csv` | ECE, Brier and the reliability-diagram bins |
| `figures/calibration.png`, `figures/threshold_tradeoff.png` | reliability diagram; dev threshold trade-off |
| `flickr30k/` | the same metrics on Flickr30k |
| `timing.csv`, `timing_stages.csv` | latency per method and per model stage |
| `reranker.joblib` | the trained re-ranker (exported to JSON for the demo) |
| `examples.md` | 20 qualitative examples, including the worst failures |

## Demo (Gradio, Hugging Face Spaces ready)

```bash
python scripts/export_demo_assets.py   # TF-IDF weights, CLIP vocabulary, tuned settings, re-ranker -> captionscope/app/assets.json
python -m captionscope.app.demo        # or: python app.py
```

A landing page leads to the tool. Upload a photo (or click one of four public-domain example photos) to
see:
- **CaptionScope's answer:** the learned re-ranker with adaptive length. Each word shows its
  calibrated confidence and which models suggested it (BLIP, Florence-2 or both).
- **Four other methods side by side**, each word with its CLIP score.

**Fast mode** skips Florence-2, the slowest model. **Uploads are not stored:** images are processed in
memory, and Gradio's temporary copy is deleted automatically within about 10 minutes. The page says so too.

**Deploying to Hugging Face Spaces:** `python scripts/build_space.py` assembles a ready-to-upload
folder in `dist/space/`: only the demo code, a CPU `requirements.txt` and a Spaces `README.md` header.
[`docs/DEPLOY.md`](docs/DEPLOY.md) walks through creating the Space and uploading it in the browser.
The free CPU tier works; expect several seconds per photo, or about a second in fast mode.

## Project structure

```
captionscope/
  models/     blip.py, florence.py, clip_scorer.py
  extract/    tfidf.py (wraps src/), keybert_ext.py, spacy_keywords.py
  methods/    captioner.py, vlm.py, clip_zeroshot.py, hybrid.py, reranker.py
  eval/       ground_truth.py, metrics.py, synonyms.py, calibration.py, figures.py, report.py, run.py
  app/        demo.py, render.py, style.css, examples/
  pipeline.py, cache.py, data.py, config.py
configs/eval.yaml       models, k, seeds, split sizes, tuning grid
scripts/                download_coco.py, download_flickr30k.py, precompute.py,
                        export_demo_assets.py, build_space.py
notebooks/              colab_eval.ipynb
docs/                   DEPLOY.md
tests/                  ground truth, metrics, extraction, methods, re-ranker, calibration, demo
results/                generated outputs
src/, main.py, demo_app.py, demo_frontend/   original Flickr8k TF-IDF project
```

## Dataset licence

- **COCO annotations** (the captions used for ground truth, the TF-IDF weights and the CLIP vocabulary)
  belong to the COCO Consortium and are licensed under
  [Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/)
  ([terms of use](https://cocodataset.org/#termsofuse), checked 2026-12-05).
- **COCO images** are not owned by the COCO Consortium. Their use must follow the
  [Flickr Terms of Use](https://www.flickr.com/help/terms), and each image carries its own Creative
  Commons licence, listed in the annotation file. In our 1,000-image test sample: 275 BY-NC-SA, 124 BY-NC,
  286 BY-NC-ND, 177 BY, 83 BY-SA, 55 BY-ND. **No images are committed to this repository.**
  `results/examples.md` links to them on images.cocodataset.org instead.
- The data is downloaded by `scripts/download_coco.py` into `data/coco/`, which is git-ignored.
- **Flickr30k** (Young et al., TACL 2014): the images come from Flickr, and their use must follow the
  Flickr Terms of Use. The dataset authors provide them for **non-commercial research and educational
  purposes** only ([dataset page](https://shannon.cs.illinois.edu/DenotationGraph/), checked 2026-12-05).
  We use the 1,000-image test split from the Hugging Face mirror
  `nlphuji/flickr_1k_test_image_text_retrieval`, downloaded into the git-ignored `data/flickr30k/`.
- **Demo example photos:** four COCO images marked "No known copyright restrictions" (Flickr Commons),
  credited in `captionscope/app/examples/CREDITS.md`.

## Credits

- Lin et al., *Microsoft COCO: Common Objects in Context*, ECCV 2014; Chen et al., *Microsoft COCO Captions*, 2015.
- Li et al., *BLIP*, ICML 2022 ([Salesforce/blip-image-captioning-base](https://huggingface.co/Salesforce/blip-image-captioning-base)).
- Xiao et al., *Florence-2*, CVPR 2024 ([microsoft/Florence-2-base](https://huggingface.co/microsoft/Florence-2-base), native port [florence-community/Florence-2-base](https://huggingface.co/florence-community/Florence-2-base)).
- Radford et al., *CLIP*, ICML 2021 ([openai/clip-vit-base-patch32](https://huggingface.co/openai/clip-vit-base-patch32)).
- Grootendorst, *KeyBERT* (2020); Reimers & Gurevych, *Sentence-BERT* (all-MiniLM-L6-v2).
- Young et al., *From image descriptions to visual denotations*, TACL 2014 (Flickr30k); Karpathy & Fei-Fei, CVPR 2015 (test split).
- Miller, *WordNet*, 1995 (via NLTK); Platt, *Probabilistic outputs for SVMs*, 1999 (Platt scaling).
- spaCy (Explosion), scikit-learn, Hugging Face Transformers, Gradio.

## Original project: TF-IDF on Flickr8k

The first version of CaptionScope extracted the top 5 keywords per image from the **human** Flickr8k
captions with TF-IDF (unigram vs unigram+bigram), and included a small static website for browsing the
results. That code is unchanged:

```bash
# needs the Flickr8k captions in data/raw/ (https://www.kaggle.com/datasets/adityajn105/flickr8k)
python3 main.py                     # writes outputs/
python3 demo_app.py --port 8001     # static results viewer
```

Its `CaptionPreprocessor` and `TfidfKeywordExtractor` classes are reused by `captionscope/extract/tfidf.py`
for the TF-IDF baseline.
