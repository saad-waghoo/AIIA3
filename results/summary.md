# CaptionScope evaluation summary

- Dataset: MS COCO captions val2017, 1000 test images (seed 42); hybrid tuned on a separate 200-image dev set
- Ground truth: spaCy (en_core_web_sm) NOUN/ADJ/VERB lemmas appearing in >= 2 of 5 captions
- Hardware: Apple M5 (MPS GPU backend)
- Code version: `775a595-dirty`, run at 2026-12-05 17:05 UTC
- Values are means with 95% bootstrap CIs (1000 resamples over images)

| Method | P@5 | P@10 | R@10 | F1@10 | Halluc. rate (lower is better) | Avg # keywords | Latency s/img |
|---|---|---|---|---|---|---|---|
| Captioner: BLIP + TF-IDF unigram (original code) | 0.440 [0.424, 0.454] | 0.225 [0.217, 0.233] | 0.449 [0.434, 0.464] | 0.295 [0.285, 0.304] | 0.227 [0.212, 0.244] | 3.86 | 0.263 |
| Captioner: BLIP + TF-IDF uni+bigram (original code) | 0.446 [0.426, 0.465] | 0.320 [0.306, 0.334] | 0.453 [0.438, 0.468] | 0.362 [0.348, 0.375] | 0.292 [0.275, 0.310] | 6.24 | 0.263 |
| Captioner: BLIP + KeyBERT | 0.444 [0.429, 0.459] | 0.226 [0.218, 0.234] | 0.450 [0.435, 0.465] | 0.295 [0.286, 0.305] | 0.233 [0.217, 0.250] | 3.91 | 0.272 |
| VLM only: Florence-2 (objects + detailed caption) | 0.263 [0.252, 0.275] | 0.244 [0.236, 0.252] | 0.489 [0.474, 0.505] | 0.319 [0.309, 0.329] | 0.623 [0.613, 0.632] | 10.00 | 2.117 |
| CLIP zero-shot (1,000-word vocabulary) | 0.243 [0.232, 0.252] | 0.166 [0.159, 0.171] | 0.336 [0.321, 0.348] | 0.217 [0.209, 0.225] | 0.735 [0.727, 0.744] | 10.00 | 0.015 |
| Ablation: hybrid without CLIP re-ranking | 0.471 [0.458, 0.484] | 0.307 [0.300, 0.315] | 0.603 [0.589, 0.616] | 0.399 [0.390, 0.408] | 0.535 [0.527, 0.544] | 10.00 | 2.400 |
| Ablation: captioner candidates + CLIP re-rank | 0.447 [0.432, 0.462] | 0.228 [0.220, 0.235] | 0.453 [0.439, 0.468] | 0.298 [0.288, 0.307] | 0.234 [0.219, 0.251] | 3.95 | 0.297 |
| Ablation: VLM candidates + CLIP re-rank | 0.385 [0.373, 0.397] | 0.268 [0.261, 0.275] | 0.529 [0.516, 0.541] | 0.348 [0.340, 0.357] | 0.590 [0.581, 0.598] | 10.00 | 2.157 |
| Hybrid (main): captioner ∪ VLM, CLIP re-ranked | 0.499 [0.486, 0.512] | 0.314 [0.307, 0.321] | 0.612 [0.600, 0.625] | 0.407 [0.398, 0.416] | 0.524 [0.515, 0.533] | 10.00 | 2.431 |

## Tuned hybrid settings (chosen on dev only)

- prompt: `a photo of {}.`
- agreement_weight: `0.06`
- min_score: `None`

## Paired differences: Hybrid (main): captioner ∪ VLM, CLIP re-ranked minus each other method

Positive means the hybrid is higher. For hallucination rate, negative is better. CIs come from a paired bootstrap over the same test images.

| vs | P@5 | F1@10 | halluc |
|---|---|---|---|
| Captioner: BLIP + TF-IDF unigram (original code) | +0.059 [+0.048, +0.071] | +0.112 [+0.104, +0.121] | +0.297 [+0.280, +0.312] |
| Captioner: BLIP + TF-IDF uni+bigram (original code) | +0.053 [+0.038, +0.069] | +0.045 [+0.034, +0.056] | +0.232 [+0.214, +0.248] |
| Captioner: BLIP + KeyBERT | +0.055 [+0.044, +0.067] | +0.112 [+0.103, +0.120] | +0.291 [+0.274, +0.306] |
| VLM only: Florence-2 (objects + detailed caption) | +0.236 [+0.222, +0.249] | +0.088 [+0.079, +0.098] | -0.099 [-0.110, -0.089] |
| CLIP zero-shot (1,000-word vocabulary) | +0.256 [+0.242, +0.272] | +0.190 [+0.180, +0.200] | -0.211 [-0.222, -0.201] |
| Ablation: hybrid without CLIP re-ranking | +0.028 [+0.021, +0.036] | +0.008 [+0.001, +0.015] | -0.011 [-0.019, -0.003] |
| Ablation: captioner candidates + CLIP re-rank | +0.052 [+0.041, +0.064] | +0.109 [+0.101, +0.117] | +0.290 [+0.273, +0.304] |
| Ablation: VLM candidates + CLIP re-rank | +0.114 [+0.104, +0.125] | +0.058 [+0.052, +0.065] | -0.066 [-0.071, -0.060] |

## Inference time

End-to-end per-image latency at batch size 1 on Apple M5 (MPS GPU backend), mean over 50 test images after one warm-up image. Model loading and the CLIP zero-shot vocabulary encoding (one-off) are excluded.

| Method | mean s | median s | std s |
|---|---|---|---|
| Captioner: BLIP + TF-IDF unigram (original code) | 0.263 | 0.262 | 0.060 |
| Captioner: BLIP + TF-IDF uni+bigram (original code) | 0.263 | 0.262 | 0.059 |
| Captioner: BLIP + KeyBERT | 0.272 | 0.270 | 0.060 |
| VLM only: Florence-2 (objects + detailed caption) | 2.117 | 2.059 | 0.441 |
| CLIP zero-shot (1,000-word vocabulary) | 0.015 | 0.012 | 0.005 |
| Ablation: hybrid without CLIP re-ranking | 2.400 | 2.363 | 0.469 |
| Ablation: captioner candidates + CLIP re-rank | 0.297 | 0.296 | 0.061 |
| Ablation: VLM candidates + CLIP re-rank | 2.157 | 2.106 | 0.443 |
| Hybrid (main): captioner ∪ VLM, CLIP re-ranked | 2.431 | 2.391 | 0.470 |
