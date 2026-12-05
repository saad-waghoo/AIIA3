# CaptionScope: Calibrated Image Keywords from Captioner–VLM Fusion

<div class="byline">Saad Waghoo · Technical report · Code: <a href="https://github.com/saad-waghoo/AIIA3">github.com/saad-waghoo/AIIA3</a> · Project page: <a href="https://huggingface.co/spaces/saadwaghoo/captionscope">huggingface.co/spaces/saadwaghoo/captionscope</a></div>

<div class="abstract" markdown="1">
**Abstract.** CaptionScope returns ranked keywords for a caption-free image. Extracting keywords from a single
BLIP caption with TF-IDF (the original method) is precise but misses much of the image. Pooling candidates
from BLIP and the Florence-2 vision-language model and re-ranking them by CLIP similarity raises F1@10 from
{{ci:blip_tfidf:F1@10}} to {{ci:hybrid:F1@10}} on 1,000 MS COCO test images, but more than doubles the
share of words that no human caption mentions ({{m:blip_tfidf:halluc}} → {{m:hybrid:halluc}}).
A logistic-regression re-ranker over 17 cheap candidate features, trained on 1,000 separate images, raises
F1@10 further to {{ci:hybrid_learned:F1@10}}. Letting it return only words whose predicted probability
clears a threshold chosen on a dev set gives the best F1 over returned words of any method,
{{ci:hybrid_learned_adaptive:F1(ret)}} against {{ci:blip_tfidf:F1(ret)}} for the baseline, at a
hallucination rate of {{ci:hybrid_learned_adaptive:halluc}}, which is statistically indistinguishable from
the baseline's {{ci:blip_tfidf:halluc}} while recovering far more of the ground-truth keywords
(R@10 {{m:hybrid_learned_adaptive:R@10}} vs {{m:blip_tfidf:R@10}}). Its probabilities are calibrated
(ECE {{cal:Learned re-ranker:ECE}}). The gains hold on Flickr30k with nothing re-tuned. An ablation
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
| test | {{meta:n_test}} | reported results only, evaluated once |
| dev | {{meta:n_dev}} | every tuning decision (hybrid grid, re-ranker C, adaptive threshold) |
| train | {{meta:n_train}} | fitting the learned re-ranker and Platt scaling |
| fit | {{meta:n_fit}} | captions only: TF-IDF IDF weights, CLIP vocabulary, word-frequency feature |

The second test set is the Flickr30k 1,000-image test split [Young et al. 2014; Karpathy & Fei-Fei 2015]
({{meta:n_flickr30k}} images). Nothing is refitted or re-tuned on it.

**Ground truth.** Each caption is processed with spaCy `en_core_web_sm`; alphabetic, non-stop-word
tokens tagged NOUN, ADJ or VERB are kept as lower-cased lemmas. A lemma is a *supported* keyword if it
appears in at least {{meta:min_support}} of the image's captions; requiring two captions removes one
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
interval ({{meta:n_boot}} resamples over images). Method comparisons use a paired bootstrap over the same
images. Latency is measured end to end at batch size 1 without caches, on {{meta:hardware}}.

## 4. Results

### 4.1 Main comparison (COCO test, exact matching)

Means with 95% bootstrap intervals in small print. P@k and F1@10 count unused slots as errors; P (ret.) and
F1 (ret.) score only the words a method actually returned. ↓ marks lower-is-better.

{{table:main}}

**Pooling and CLIP help recall, at a hallucination cost.** The CLIP hybrid beats every single-source method on
F1@10 (paired difference over BLIP + TF-IDF: {{d:hybrid:blip_tfidf:F1@10}}), mainly through recall
(R@10 {{m:hybrid:R@10}} vs {{m:blip_tfidf:R@10}}). But because it always fills ten slots from a pool that
includes Florence-2's long description, its hallucination rate rises by {{d:hybrid:blip_tfidf:halluc}} over the
baseline. CLIP re-ranking itself is worth only a little over ranking by source agreement (F1@10
{{d:hybrid:hybrid_noclip:F1@10}}), and on the captioner's candidates alone it changes almost nothing, because a
single BLIP caption yields only about {{m:captioner_clip:n_returned:1}} usable words, so re-ordering cannot add
any.

**The long Florence-2 description is the main hallucination source.** Replacing it with Florence-2's
one-sentence caption (*hybrid, short VLM caption*) lowers hallucination from {{m:hybrid:halluc}} to
{{m:hybrid_short:halluc}} and *raises* F1@10 to {{ci:hybrid_short:F1@10}}: the extra detail in the long
description adds more wrong words than right ones.

**A learned re-ranker beats hand-tuned fusion.** With the same candidates plus the short caption, the
logistic regression lifts F1@10 to {{ci:hybrid_learned:F1@10}} and P@5 to {{ci:hybrid_learned:P@5}}
(paired difference, CLIP hybrid minus learned re-ranker: {{d:hybrid:hybrid_learned:F1@10}} in F1@10). Its largest standardised
coefficients are the within-image CLIP z-score ({{meta:reranker.coefficients.clip_z}}), how common the word
is in COCO captions ({{meta:reranker.coefficients.log_prior_df}}), presence in Florence-2's short caption
({{meta:reranker.coefficients.src_short}}) and the number of agreeing sources
({{meta:reranker.coefficients.n_sources}}). Presence in the long description has a *negative* weight
({{meta:reranker.coefficients.src_caption}}), matching the ablation above. A relative CLIP score
(z-score within the image) matters far more than the raw cosine ({{meta:reranker.coefficients.clip}}).

**Adaptive length removes the hallucination cost.** Returning only words with probability ≥
{{meta:reranker.threshold}} (chosen on dev; see Figure 2) gives {{m:hybrid_learned_adaptive:n_returned:1}} words
per image on average. Against the original BLIP + TF-IDF method this improves P@5 by
{{d:hybrid_learned_adaptive:blip_tfidf:P@5}} and F1 over returned words by
{{d:hybrid_learned_adaptive:blip_tfidf:F1(ret)}}, with a hallucination difference of
{{d:hybrid_learned_adaptive:blip_tfidf:halluc}}, an interval that includes zero. Against the CLIP hybrid it
cuts hallucination sharply (paired difference {{d:hybrid_learned_adaptive:hybrid:halluc}}). The cost is a lower F1@10 than the
top-10 re-ranker, by construction: fewer words means more empty slots.

### 4.2 Synonym-aware matching

Accepting WordNet first-sense synonyms changes the picture very little: the ranking of methods and every
conclusion above are the same. Measured hallucination drops slightly for all methods (for example
{{m:blip_tfidf:halluc}} → {{m:blip_tfidf:halluc_syn}} for BLIP + TF-IDF, {{m:florence:halluc}} →
{{m:florence:halluc_syn}} for Florence-2, {{m:clip_zeroshot:halluc}} → {{m:clip_zeroshot:halluc_syn}} for
CLIP zero-shot), so vocabulary mismatch explains only a small part of the "hallucinated" words.

{{table:syn}}

### 4.3 Calibration

{{table:calibration}}

Both confidence scores are well calibrated on the test set. Platt scaling makes the CLIP hybrid's score
calibrated without changing its ranking, so calibration alone is not what makes the learned re-ranker better.
Its advantage is that its probabilities *rank* candidates better (accuracy of returned words
{{cal:Learned re-ranker:accuracy}} vs {{cal:CLIP hybrid + Platt scaling:accuracy}}, Brier
{{cal:Learned re-ranker:Brier}} vs {{cal:CLIP hybrid + Platt scaling:Brier}}), which is what makes a fixed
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

{{table:flickr}}

With every component fitted and tuned on COCO, all methods score lower on Flickr30k, whose captions describe
people and activities in more varied language. The ordering is unchanged. The adaptive re-ranker still beats
BLIP + TF-IDF in F1 over returned words ({{fd:hybrid_learned_adaptive:blip_tfidf:F1(ret)}}) and in P@5
({{fd:hybrid_learned_adaptive:blip_tfidf:P@5}}), and here its hallucination rate is also lower than the
baseline's ({{fd:hybrid_learned_adaptive:blip_tfidf:halluc}}). Against the CLIP hybrid it again cuts
hallucination sharply ({{fd:hybrid_learned_adaptive:hybrid:halluc}}).

### 4.5 Cost

{{table:latency}}

Florence-2 dominates the cost: about {{lat:florence}} s per image on {{meta:hardware}} against
{{lat:blip_tfidf}} s for BLIP + TF-IDF. The re-ranker adds Florence-2's short caption, bringing the main method
to {{lat:hybrid_learned_adaptive}} s per image at batch size 1.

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
from the cached model outputs. The code version for these results is `{{meta:git}}`, run on
{{meta:timestamp}}. Seeds, model names and the tuning grids are in `configs/eval.yaml`. A Colab notebook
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
