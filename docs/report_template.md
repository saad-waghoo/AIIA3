# CaptionScope: Calibrated Image Keywords from Captioner–VLM Fusion

<div class="byline">Saad Waghoo · Technical report · Code: <a href="https://github.com/saad-waghoo/AIIA3">github.com/saad-waghoo/AIIA3</a> · Project page: <a href="https://huggingface.co/spaces/saadwaghoo/captionscope">huggingface.co/spaces/saadwaghoo/captionscope</a></div>

<div class="abstract" markdown="1">
**Abstract.** ABSTRACT_PLACEHOLDER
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

RESULTS_PLACEHOLDER

## 5. Error analysis

ERRORS_PLACEHOLDER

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

CONCLUSION_PLACEHOLDER

## Reproducibility

`python -m captionscope.eval.run --config configs/eval.yaml` regenerates every number in this report
from the cached model outputs. The code version for these results is `{{meta:git}}`, run on
{{meta:timestamp}}. Seeds, model names and the tuning grids are in `configs/eval.yaml`. A Colab notebook
runs the whole evaluation on a free GPU, and 37 unit tests cover the ground truth, metrics, extraction,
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
