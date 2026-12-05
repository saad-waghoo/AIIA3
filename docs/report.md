# CaptionScope: Calibrated Image Keywords from Captioner–VLM Fusion

<div class="byline">Saad Waghoo · Technical report · Code: <a href="https://github.com/saad-waghoo/AIIA3">github.com/saad-waghoo/AIIA3</a> · Project page: <a href="https://huggingface.co/spaces/saadwaghoo/captionscope">huggingface.co/spaces/saadwaghoo/captionscope</a></div>

<div class="abstract" markdown="1">
**Abstract.** CaptionScope returns ranked keywords for a caption-free image. Extracting keywords from a single
BLIP caption with TF-IDF (the original method) is precise but misses much of the image. Pooling candidates
from BLIP and the Florence-2 vision-language model and re-ranking them by CLIP similarity raises F1@10 from
0.295 [0.285, 0.304] to 0.407 [0.398, 0.416] on 1,000 MS COCO test images, but more than doubles the
share of words that no human caption mentions (0.227 → 0.524).
A logistic-regression re-ranker over 17 cheap candidate features, trained on 1,000 separate images, raises
F1@10 further to 0.468 [0.459, 0.478]. Letting it return only words whose predicted probability
clears a threshold chosen on a dev set gives the best F1 over returned words of any method,
0.573 [0.561, 0.584] against 0.491 [0.475, 0.506] for the baseline, at a
hallucination rate of 0.219 [0.209, 0.232], which is statistically indistinguishable from
the baseline's 0.227 [0.211, 0.243] while recovering far more of the ground-truth keywords
(R@10 0.602 vs 0.449). Its probabilities are calibrated
(ECE 0.028). The gains hold on Flickr30k with nothing re-tuned. An ablation
shows that Florence-2's long description is the main source of hallucinated words.
</div>

## 1. Introduction

Image keywords ("dog", "frisbee", "grass", "jump") are useful for search, alt text and tagging, but a
caption-free photo gives no text to extract them from. A natural pipeline is to generate a caption and
then extract keywords from it, which is how the original version of this project worked on human-written
Flickr8k captions using TF-IDF. Two problems appear as soon as the caption is machine-generated:
a single short caption **misses** much of the image, and richer vision-language models (VLMs) that
describe more of the image also **invent** details that are not there.

This report asks three questions:

1. Does pooling candidate words from a captioner and a VLM, then re-ranking them by image–text similarity
   (CLIP), beat extracting keywords from a single caption?
2. Can a small learned model turn the available signals into a **calibrated** confidence per word, so that
   a system can return fewer words when it is unsure and hallucinate less?
3. Do the conclusions hold on a second dataset without any re-tuning?

All methods are evaluated on 1,000 MS COCO images with bootstrap confidence intervals and paired
comparisons, and again on 1,000 Flickr30k images.

## 2. Methods

**Models (all frozen, used off the shelf).** BLIP-base [Li et al. 2022] generates a one-line caption.
Florence-2-base [Xiao et al. 2024] is task-prompted rather than instruction-following, so three of its
built-in tasks are used: object detection (`<OD>`), a long description (`<MORE_DETAILED_CAPTION>`) and a
short caption (`<CAPTION>`). CLIP ViT-B/32 [Radford et al. 2021] scores how well a text prompt matches the
image. KeyBERT [Grootendorst 2020] with all-MiniLM-L6-v2 ranks caption words by embedding similarity.

**Baselines.**

- *BLIP + TF-IDF* reuses the original project's preprocessing and TF-IDF code unchanged; IDF weights are
  fitted on held-out COCO captions, then the BLIP caption is scored. A unigram+bigram variant is also run.
- *BLIP + KeyBERT* applies KeyBERT to the BLIP caption.
- *Florence-2 only* lists detected object labels (largest total box area first), then content words of
  the long description in order.
- *CLIP zero-shot* scores a fixed vocabulary of the 1,000 most frequent content lemmas in held-out captions
  with the prompt "a photo of {word}." and returns the top 10.

**CLIP hybrid.** The candidate set is the union of every content word (noun, adjective, verb; spaCy
lemmas) from the BLIP caption, its TF-IDF and KeyBERT picks, Florence-2's object labels and the content
words of its long description. Candidates are merged by lemma and ranked by
`cos(CLIP(image), CLIP("a photo of {w}.")) + β·(sources(w) − 1)`, where `sources(w)` counts how many of
the three sources proposed `w`. The prompt template, β and an optional minimum score are grid-searched on
the dev set.

**Learned re-ranker.** The same candidates, plus words from Florence-2's short caption, are each described
by 17 features: the CLIP score (raw, z-scored within the image, and as a rank percentile), which sources
proposed the word and its rank in the BLIP and long-description lists, the detection box area, the word's
part of speech, how common it is in held-out COCO captions, and the number of candidates in the image.
A standardised logistic regression is trained on 1,000 separate COCO images to predict whether a candidate
is a ground-truth keyword. Its regularisation strength is chosen by dev log loss. Because it is trained
with log loss on held-out data, its probability is used directly as the confidence. The *adaptive* variant
returns every candidate whose probability clears a threshold chosen on dev (always at least one word),
so the list shortens when the evidence is weak.

**Calibration baseline.** For comparison, the CLIP hybrid's score is mapped to a probability with Platt
scaling [Platt 1999] fitted on the same training images. This changes the numbers but not the ranking.

## 3. Evaluation design

**Data and splits.** MS COCO 2017 val captions [Lin et al. 2014; Chen et al. 2015], 5 human captions per
image, are shuffled once with seed 42 into four disjoint splits:

| Split | Images | Used for |
|---|---|---|
| test | 1000 | reported results only, evaluated once |
| dev | 200 | every tuning decision (hybrid grid, re-ranker C, adaptive threshold) |
| train | 1000 | fitting the learned re-ranker and Platt scaling |
| fit | 2800 | captions only: TF-IDF IDF weights, CLIP vocabulary, word-frequency feature |

The second test set is the Flickr30k 1,000-image test split [Young et al. 2014; Karpathy & Fei-Fei 2015]
(1000 images). Nothing is refitted or re-tuned on it.

**Ground truth.** Each caption is processed with spaCy `en_core_web_sm`; alphabetic, non-stop-word
tokens tagged NOUN, ADJ or VERB are kept as lower-cased lemmas. A lemma is a *supported* keyword if it
appears in at least 2 of the image's captions; requiring two captions removes one
annotator's idiosyncrasies. Predicted keywords are lemmatised the same way and mapped to the lemma the
captions used. A multi-word keyword is correct only if all its content words are supported, and a repeat
("dogs" after "dog") is never counted twice.

**Metrics.** P@5 and P@10 divide the number of correct keywords in the top *k* by *k*, so returning fewer
than *k* words counts the empty slots as wrong. R@10 is the share of supported keywords covered, and F1@10
combines the two. Because the adaptive method deliberately returns fewer words, precision and F1 over the
words actually returned (P (ret.), F1 (ret.)) are also reported. The *hallucination rate* is the share
of returned words that no caption mentions at all, in any part of speech. Synonym-aware variants also accept
a word that shares WordNet's most frequent sense with a supported keyword (sofa/couch, bike/bicycle), but
never a hypernym (animal for dog). Calibration is measured by expected calibration error (ECE, 10 bins)
and Brier score over all returned keywords [Guo et al. 2017].

**Statistics.** Every metric is averaged per image and reported with a 95% percentile bootstrap
interval (1000 resamples over images). Method comparisons use a paired bootstrap over the same
images. Latency is measured end to end at batch size 1 without caches, on Apple M5 (MPS GPU backend).

## 4. Results

### 4.1 Main comparison (COCO test, exact matching)

Means with 95% bootstrap intervals in small print. P@k and F1@10 count unused slots as errors; P (ret.) and
F1 (ret.) score only the words a method actually returned. ↓ marks lower-is-better.

| Method | P@5 | F1@10 | P (ret.) | F1 (ret.) | Halluc. ↓ | # words |
|---|---|---|---|---|---|---|
| BLIP + TF-IDF (original method) | 0.440 <small>[0.424, 0.454]</small> | 0.295 <small>[0.285, 0.304]</small> | 0.588 <small>[0.569, 0.607]</small> | 0.491 <small>[0.475, 0.506]</small> | 0.227 <small>[0.211, 0.243]</small> | 3.9 |
| BLIP + TF-IDF uni+bigram | 0.446 <small>[0.427, 0.465]</small> | 0.361 <small>[0.347, 0.374]</small> | 0.523 <small>[0.503, 0.542]</small> | 0.460 <small>[0.444, 0.475]</small> | 0.289 <small>[0.272, 0.306]</small> | 6.2 |
| BLIP + KeyBERT | 0.444 <small>[0.429, 0.459]</small> | 0.295 <small>[0.286, 0.305]</small> | 0.584 <small>[0.565, 0.601]</small> | 0.491 <small>[0.475, 0.506]</small> | 0.233 <small>[0.217, 0.250]</small> | 3.9 |
| Florence-2 only | 0.263 <small>[0.252, 0.275]</small> | 0.319 <small>[0.309, 0.329]</small> | 0.244 <small>[0.236, 0.252]</small> | 0.319 <small>[0.309, 0.329]</small> | 0.623 <small>[0.613, 0.632]</small> | 10.0 |
| CLIP zero-shot | 0.243 <small>[0.232, 0.252]</small> | 0.215 <small>[0.207, 0.222]</small> | 0.164 <small>[0.157, 0.170]</small> | 0.215 <small>[0.207, 0.222]</small> | 0.735 <small>[0.726, 0.744]</small> | 10.0 |
| Hybrid, no CLIP (ablation) | 0.471 <small>[0.458, 0.484]</small> | 0.399 <small>[0.390, 0.408]</small> | 0.307 <small>[0.300, 0.315]</small> | 0.399 <small>[0.390, 0.408]</small> | 0.535 <small>[0.527, 0.544]</small> | 10.0 |
| Captioner + CLIP (ablation) | 0.447 <small>[0.432, 0.462]</small> | 0.298 <small>[0.288, 0.307]</small> | 0.582 <small>[0.563, 0.599]</small> | 0.492 <small>[0.476, 0.506]</small> | 0.234 <small>[0.219, 0.251]</small> | 4.0 |
| VLM + CLIP (ablation) | 0.385 <small>[0.373, 0.397]</small> | 0.348 <small>[0.340, 0.357]</small> | 0.268 <small>[0.261, 0.275]</small> | 0.348 <small>[0.340, 0.357]</small> | 0.590 <small>[0.581, 0.598]</small> | 10.0 |
| Hybrid, short VLM caption (ablation) | 0.553 <small>[0.539, 0.565]</small> | 0.432 <small>[0.422, 0.441]</small> | 0.403 <small>[0.392, 0.413]</small> | 0.483 <small>[0.473, 0.494]</small> | 0.414 <small>[0.403, 0.424]</small> | 8.6 |
| CLIP hybrid | 0.499 <small>[0.486, 0.512]</small> | 0.407 <small>[0.398, 0.416]</small> | 0.314 <small>[0.307, 0.321]</small> | 0.407 <small>[0.398, 0.416]</small> | 0.524 <small>[0.515, 0.533]</small> | 10.0 |
| Learned re-ranker, top 10 | 0.580 <small>[0.566, 0.593]</small> | 0.468 <small>[0.459, 0.478]</small> | 0.361 <small>[0.353, 0.369]</small> | 0.468 <small>[0.459, 0.478]</small> | 0.443 <small>[0.434, 0.451]</small> | 10.0 |
| **Learned re-ranker, adaptive (main)** | 0.567 <small>[0.553, 0.579]</small> | 0.396 <small>[0.387, 0.404]</small> | 0.580 <small>[0.566, 0.592]</small> | 0.573 <small>[0.561, 0.584]</small> | 0.219 <small>[0.209, 0.232]</small> | 5.4 |

**Pooling and CLIP help recall, at a hallucination cost.** The CLIP hybrid beats every single-source method on
F1@10 (paired difference over BLIP + TF-IDF: +0.112 [+0.104, +0.121]), mainly through recall
(R@10 0.612 vs 0.449). But because it always fills ten slots from a pool that
includes Florence-2's long description, its hallucination rate rises by +0.297 [+0.280, +0.313] over the
baseline. CLIP re-ranking itself is worth only a little over ranking by source agreement (F1@10
+0.008 [+0.001, +0.015]), and on the captioner's candidates alone it changes almost nothing, because a
single BLIP caption yields only about 4.0 usable words, so re-ordering cannot add
any.

**The long Florence-2 description is the main hallucination source.** Replacing it with Florence-2's
one-sentence caption (*hybrid, short VLM caption*) lowers hallucination from 0.524 to
0.414 and *raises* F1@10 to 0.432 [0.422, 0.441]: the extra detail in the long
description adds more wrong words than right ones.

**A learned re-ranker beats hand-tuned fusion.** With the same candidates plus the short caption, the
logistic regression lifts F1@10 to 0.468 [0.459, 0.478] and P@5 to 0.580 [0.566, 0.593]
(paired difference, CLIP hybrid minus learned re-ranker: -0.061 [-0.068, -0.055] in F1@10). Its largest standardised
coefficients are the within-image CLIP z-score (0.73), how common the word
is in COCO captions (0.631), presence in Florence-2's short caption
(0.465) and the number of agreeing sources
(0.418). Presence in the long description has a *negative* weight
(-0.117), matching the ablation above. A relative CLIP score
(z-score within the image) matters far more than the raw cosine (0.152).

**Adaptive length removes the hallucination cost.** Returning only words with probability ≥
0.2 (chosen on dev; see Figure 2) gives 5.4 words
per image on average. Against the original BLIP + TF-IDF method this improves P@5 by
+0.127 [+0.115, +0.139] and F1 over returned words by
+0.082 [+0.070, +0.093], with a hallucination difference of
-0.007 [-0.022, +0.009], an interval that includes zero. Against the CLIP hybrid it
cuts hallucination sharply (paired difference -0.304 [-0.316, -0.292]). The cost is a lower F1@10 than the
top-10 re-ranker, by construction: fewer words means more empty slots.

### 4.2 Synonym-aware matching

Accepting WordNet first-sense synonyms changes the picture very little: the ranking of methods and every
conclusion above are the same. Measured hallucination drops slightly for all methods (for example
0.227 → 0.202 for BLIP + TF-IDF, 0.623 →
0.589 for Florence-2, 0.735 → 0.687 for
CLIP zero-shot), so vocabulary mismatch explains only a small part of the "hallucinated" words.

| Method | P@5 | F1@10 | Halluc. ↓ |
|---|---|---|---|
| BLIP + TF-IDF (original method) | 0.451 <small>[0.436, 0.465]</small> | 0.304 <small>[0.294, 0.313]</small> | 0.202 <small>[0.186, 0.218]</small> |
| BLIP + TF-IDF uni+bigram | 0.465 <small>[0.445, 0.484]</small> | 0.373 <small>[0.359, 0.386]</small> | 0.262 <small>[0.245, 0.279]</small> |
| BLIP + KeyBERT | 0.455 <small>[0.440, 0.470]</small> | 0.305 <small>[0.295, 0.314]</small> | 0.209 <small>[0.193, 0.225]</small> |
| Florence-2 only | 0.276 <small>[0.264, 0.288]</small> | 0.333 <small>[0.323, 0.343]</small> | 0.589 <small>[0.579, 0.599]</small> |
| CLIP zero-shot | 0.249 <small>[0.238, 0.258]</small> | 0.220 <small>[0.212, 0.227]</small> | 0.687 <small>[0.677, 0.697]</small> |
| Hybrid, no CLIP (ablation) | 0.481 <small>[0.467, 0.494]</small> | 0.411 <small>[0.402, 0.420]</small> | 0.499 <small>[0.491, 0.509]</small> |
| Captioner + CLIP (ablation) | 0.457 <small>[0.443, 0.472]</small> | 0.307 <small>[0.297, 0.317]</small> | 0.210 <small>[0.194, 0.226]</small> |
| VLM + CLIP (ablation) | 0.392 <small>[0.380, 0.404]</small> | 0.359 <small>[0.350, 0.367]</small> | 0.556 <small>[0.547, 0.566]</small> |
| Hybrid, short VLM caption (ablation) | 0.562 <small>[0.548, 0.574]</small> | 0.443 <small>[0.434, 0.452]</small> | 0.384 <small>[0.372, 0.394]</small> |
| CLIP hybrid | 0.508 <small>[0.494, 0.521]</small> | 0.417 <small>[0.409, 0.426]</small> | 0.491 <small>[0.482, 0.501]</small> |
| Learned re-ranker, top 10 | 0.586 <small>[0.572, 0.598]</small> | 0.477 <small>[0.467, 0.486]</small> | 0.408 <small>[0.399, 0.417]</small> |
| **Learned re-ranker, adaptive (main)** | 0.571 <small>[0.557, 0.584]</small> | 0.401 <small>[0.392, 0.410]</small> | 0.194 <small>[0.184, 0.206]</small> |

### 4.3 Calibration

| Score | ECE ↓ | Brier ↓ | Mean confidence | Accuracy | Keywords |
|---|---|---|---|---|---|
| CLIP hybrid + Platt scaling | 0.019 | 0.157 | 0.304 | 0.314 | 10000 |
| Learned re-ranker | 0.028 | 0.154 | 0.364 | 0.361 | 10000 |

Both confidence scores are well calibrated on the test set. Platt scaling makes the CLIP hybrid's score
calibrated without changing its ranking, so calibration alone is not what makes the learned re-ranker better.
Its advantage is that its probabilities *rank* candidates better (accuracy of returned words
0.361 vs 0.314, Brier
0.154 vs 0.157), which is what makes a fixed
threshold work.

<div class="figrow" markdown="1">
<figure markdown="1">

![Reliability diagram](report_figures/calibration.png)

<figcaption>Figure 1. Reliability diagram on COCO test: predicted confidence against the share of keywords
that were correct.</figcaption>
</figure>
<figure markdown="1">

![Threshold trade-off](report_figures/threshold_tradeoff.png)

<figcaption>Figure 2. Choosing the adaptive threshold on dev: precision of returned words rises and
hallucination falls as the threshold rises, while recall falls.</figcaption>
</figure>
</div>

### 4.4 Transfer to Flickr30k

| Method | P@5 | F1@10 | P (ret.) | F1 (ret.) | Halluc. ↓ | # words |
|---|---|---|---|---|---|---|
| BLIP + TF-IDF (original method) | 0.348 <small>[0.334, 0.362]</small> | 0.215 <small>[0.206, 0.223]</small> | 0.512 <small>[0.492, 0.531]</small> | 0.358 <small>[0.344, 0.371]</small> | 0.316 <small>[0.297, 0.335]</small> | 3.5 |
| BLIP + TF-IDF uni+bigram | 0.370 <small>[0.350, 0.387]</small> | 0.251 <small>[0.240, 0.262]</small> | 0.447 <small>[0.427, 0.467]</small> | 0.335 <small>[0.321, 0.348]</small> | 0.386 <small>[0.367, 0.406]</small> | 5.3 |
| BLIP + KeyBERT | 0.353 <small>[0.339, 0.367]</small> | 0.218 <small>[0.210, 0.227]</small> | 0.507 <small>[0.487, 0.525]</small> | 0.362 <small>[0.348, 0.375]</small> | 0.321 <small>[0.303, 0.338]</small> | 3.5 |
| Florence-2 only | 0.181 <small>[0.170, 0.192]</small> | 0.281 <small>[0.271, 0.291]</small> | 0.231 <small>[0.223, 0.239]</small> | 0.281 <small>[0.271, 0.291]</small> | 0.643 <small>[0.634, 0.654]</small> | 10.0 |
| CLIP zero-shot | 0.159 <small>[0.150, 0.169]</small> | 0.140 <small>[0.133, 0.148]</small> | 0.116 <small>[0.110, 0.122]</small> | 0.140 <small>[0.133, 0.148]</small> | 0.795 <small>[0.787, 0.803]</small> | 10.0 |
| Hybrid, no CLIP (ablation) | 0.388 <small>[0.375, 0.400]</small> | 0.338 <small>[0.329, 0.347]</small> | 0.278 <small>[0.270, 0.286]</small> | 0.338 <small>[0.329, 0.347]</small> | 0.581 <small>[0.573, 0.590]</small> | 10.0 |
| Captioner + CLIP (ablation) | 0.356 <small>[0.342, 0.369]</small> | 0.219 <small>[0.210, 0.227]</small> | 0.506 <small>[0.486, 0.523]</small> | 0.362 <small>[0.348, 0.375]</small> | 0.321 <small>[0.304, 0.339]</small> | 3.6 |
| VLM + CLIP (ablation) | 0.354 <small>[0.342, 0.366]</small> | 0.311 <small>[0.302, 0.320]</small> | 0.257 <small>[0.249, 0.265]</small> | 0.311 <small>[0.302, 0.320]</small> | 0.602 <small>[0.593, 0.611]</small> | 10.0 |
| Hybrid, short VLM caption (ablation) | 0.486 <small>[0.473, 0.500]</small> | 0.368 <small>[0.359, 0.377]</small> | 0.349 <small>[0.339, 0.358]</small> | 0.399 <small>[0.389, 0.409]</small> | 0.495 <small>[0.485, 0.505]</small> | 9.0 |
| CLIP hybrid | 0.453 <small>[0.440, 0.466]</small> | 0.362 <small>[0.353, 0.371]</small> | 0.299 <small>[0.291, 0.307]</small> | 0.362 <small>[0.353, 0.371]</small> | 0.548 <small>[0.538, 0.557]</small> | 10.0 |
| Learned re-ranker, top 10 | 0.522 <small>[0.509, 0.536]</small> | 0.411 <small>[0.402, 0.420]</small> | 0.340 <small>[0.331, 0.348]</small> | 0.411 <small>[0.402, 0.420]</small> | 0.485 <small>[0.476, 0.494]</small> | 10.0 |
| **Learned re-ranker, adaptive (main)** | 0.506 <small>[0.492, 0.519]</small> | 0.331 <small>[0.322, 0.339]</small> | 0.529 <small>[0.515, 0.542]</small> | 0.470 <small>[0.459, 0.482]</small> | 0.287 <small>[0.273, 0.299]</small> | 5.2 |

With every component fitted and tuned on COCO, all methods score lower on Flickr30k, whose captions describe
people and activities in more varied language. The ordering is unchanged. The adaptive re-ranker still beats
BLIP + TF-IDF in F1 over returned words (+0.112 [+0.101, +0.124]) and in P@5
(+0.157 [+0.145, +0.170]), and here its hallucination rate is also lower than the
baseline's (-0.029 [-0.045, -0.013]). Against the CLIP hybrid it again cuts
hallucination sharply (-0.261 [-0.273, -0.249]).

### 4.5 Cost

| Method | Mean s / image | Median s |
|---|---|---|
| BLIP + TF-IDF (original method) | 0.245 | 0.247 |
| BLIP + TF-IDF uni+bigram | 0.245 | 0.248 |
| BLIP + KeyBERT | 0.253 | 0.256 |
| Florence-2 only | 2.010 | 1.976 |
| CLIP zero-shot | 0.012 | 0.011 |
| Hybrid, no CLIP (ablation) | 2.280 | 2.248 |
| Captioner + CLIP (ablation) | 0.281 | 0.284 |
| VLM + CLIP (ablation) | 2.051 | 2.017 |
| Hybrid, short VLM caption (ablation) | 1.378 | 1.302 |
| CLIP hybrid | 2.308 | 2.277 |
| Learned re-ranker, top 10 | 2.677 | 2.634 |
| Learned re-ranker, adaptive (main) | 2.677 | 2.634 |

Florence-2 dominates the cost: about 2.01 s per image on Apple M5 (MPS GPU backend) against
0.24 s for BLIP + TF-IDF. The re-ranker adds Florence-2's short caption, bringing the main method
to 2.68 s per image at batch size 1.

## 5. Error analysis

The 20 examples in `results/examples.md` (a third random, a third the main method's lowest F1@10, a third
its highest hallucination rate) show four recurring failure types.

1. **The caption describes the wrong thing.** Most of the lowest-scoring images are ones where BLIP's caption
   is fluent but about the background or a detail: "the sky is cloudy" for a photo of Big Ben over a river,
   "the tray is blue" for a meal tray with carrots, beans and an egg, "a bunch of bananas" for a street market,
   "a pair of ski poles" for two skiers on a mountain. Every downstream word inherits the miss, and the
   adaptive method correctly returns very few words for these images, but cannot recover the content.
2. **The ground truth misses correct words.** Some "hallucinations" are visibly right but absent from the
   captions: "black", "white" and "photo" for an old black-and-white photograph of a train, "suitcase" and
   "bag" for a photo the captions call "luggage", "television" where they say "tv". This is the main
   limitation of a caption-derived ground truth, and the synonym metric only partly addresses it.
3. **Genuine recognition errors.** BLIP calls crackers "pizza", and produces a broken caption ("a person
   holding a dont with a dont") for a doughnut burger. Florence-2's detection vocabulary includes labels like
   "kitchen & dining room table" that never match caption words.
4. **Generic filler.** Verbs from caption templates such as "sitting on" ("sit") and words like "group" or
   "people" are often unsupported. The part-of-speech and word-frequency features reduce but do not remove
   them.

## 6. Limitations

- **The ground truth is a proxy.** Five captions describe only part of an image, so a word that is visibly
  correct but unmentioned counts as a hallucination; "hallucination" here means *unsupported by the
  captions*, not necessarily *absent from the image*. The two-caption rule is a judgement call.
- **Vocabulary mismatch** penalises methods that do not speak "COCO caption" English: synonyms are only
  partly recovered by the WordNet metric, and hypernyms not at all.
- **Frozen models.** No vision model is trained or fine-tuned; the only learned component is a logistic
  regression on 17 features.
- **Tagging noise.** spaCy mis-tags some short captions, and its rule-based lemmatiser has known errors (one
  frequent case, "riding" → "rid", is patched).
- **Scale.** 1,000 test images give tight intervals for averages, but rare categories are thinly covered.

## 7. Conclusion

Pooling a captioner and a VLM gives much better coverage than extracting keywords from one caption, but
naive fusion pays for it in hallucinated words, and most of that cost comes from the VLM's long description.
A small learned re-ranker that combines CLIP similarity with source agreement and word frequency is the most
accurate ranking tested, and its calibrated probabilities let the system decide how many words to return.
The resulting method keeps the original TF-IDF method's low hallucination rate while finding substantially
more of the ground-truth keywords, and the conclusions transfer to Flickr30k unchanged.

**Future work.** (i) A human-judged subset to measure how many caption-unsupported words are truly absent
from the image; (ii) a trained baseline, such as a multi-label classifier on frozen CLIP image features;
(iii) replacing the template-driven candidate sources with an instruction-following VLM prompted directly
for tags; (iv) richer synonym and hypernym handling in the evaluation.

## Reproducibility

`python -m captionscope.eval.run --config configs/eval.yaml` regenerates every number in this report
from the cached model outputs. The code version for these results is `d2604ad`, run on
2026-12-05 19:44 UTC. Seeds, model names and the tuning grids are in `configs/eval.yaml`. A Colab notebook
runs the whole evaluation on a free GPU, and 38 unit tests cover the ground truth, metrics, extraction,
methods, re-ranker and calibration code.

## References

- Chen, X. et al. (2015). Microsoft COCO Captions: Data Collection and Evaluation Server. arXiv:1504.00325.
- Grootendorst, M. (2020). KeyBERT: Minimal keyword extraction with BERT.
- Guo, C., Pleiss, G., Sun, Y., Weinberger, K. Q. (2017). On Calibration of Modern Neural Networks. ICML.
- Karpathy, A., Fei-Fei, L. (2015). Deep Visual-Semantic Alignments for Generating Image Descriptions. CVPR.
- Li, J., Li, D., Xiong, C., Hoi, S. (2022). BLIP: Bootstrapping Language-Image Pre-training. ICML.
- Lin, T.-Y. et al. (2014). Microsoft COCO: Common Objects in Context. ECCV.
- Miller, G. A. (1995). WordNet: A Lexical Database for English. CACM.
- Platt, J. (1999). Probabilistic Outputs for Support Vector Machines. Advances in Large Margin Classifiers.
- Radford, A. et al. (2021). Learning Transferable Visual Models From Natural Language Supervision. ICML.
- Reimers, N., Gurevych, I. (2019). Sentence-BERT. EMNLP.
- Xiao, B. et al. (2024). Florence-2: Advancing a Unified Representation for a Variety of Vision Tasks. CVPR.
- Young, P., Lai, A., Hodosh, M., Hockenmaier, J. (2014). From Image Descriptions to Visual Denotations. TACL.
