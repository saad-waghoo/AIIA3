# CaptionScope evaluation summary

- Test: MS COCO val2017, 1000 images (seed 42). Tuning: separate 200-image dev set. Re-ranker training: 1000 train images. TF-IDF / vocabulary: captions of 2800 fit images.
- Ground truth: spaCy (en_core_web_sm) NOUN/ADJ/VERB lemmas in >= 2 of 5 captions
- Hardware: Apple M5 (MPS GPU backend); code `d2604ad`, run 2026-12-05 19:44 UTC
- Means with 95% bootstrap CIs (1000 resamples over images). ↓ = lower is better.

## COCO test set (exact matching)

| Method | P@5 | P@10 | R@10 | F1@10 | Halluc. rate ↓ | P (returned) | F1 (returned) | Avg # kw | Latency s/img |
|---|---|---|---|---|---|---|---|---|---|
| Captioner: BLIP + TF-IDF unigram (original code) | 0.440 [0.424, 0.454] | 0.225 [0.217, 0.233] | 0.449 [0.434, 0.464] | 0.295 [0.285, 0.304] | 0.227 [0.211, 0.243] | 0.588 [0.569, 0.607] | 0.491 [0.475, 0.506] | 3.86 | 0.245 |
| Captioner: BLIP + TF-IDF uni+bigram (original code) | 0.446 [0.427, 0.465] | 0.319 [0.305, 0.333] | 0.454 [0.439, 0.469] | 0.361 [0.347, 0.374] | 0.289 [0.272, 0.306] | 0.523 [0.503, 0.542] | 0.460 [0.444, 0.475] | 6.18 | 0.245 |
| Captioner: BLIP + KeyBERT | 0.444 [0.429, 0.459] | 0.226 [0.218, 0.234] | 0.450 [0.435, 0.465] | 0.295 [0.286, 0.305] | 0.233 [0.217, 0.250] | 0.584 [0.565, 0.601] | 0.491 [0.475, 0.506] | 3.91 | 0.253 |
| VLM only: Florence-2 (objects + detailed caption) | 0.263 [0.252, 0.275] | 0.244 [0.236, 0.252] | 0.489 [0.474, 0.505] | 0.319 [0.309, 0.329] | 0.623 [0.613, 0.632] | 0.244 [0.236, 0.252] | 0.319 [0.309, 0.329] | 10.00 | 2.010 |
| CLIP zero-shot (1,000-word vocabulary) | 0.243 [0.232, 0.252] | 0.164 [0.157, 0.170] | 0.332 [0.318, 0.346] | 0.215 [0.207, 0.222] | 0.735 [0.726, 0.744] | 0.164 [0.157, 0.170] | 0.215 [0.207, 0.222] | 10.00 | 0.012 |
| Ablation: hybrid without CLIP re-ranking | 0.471 [0.458, 0.484] | 0.307 [0.300, 0.315] | 0.603 [0.589, 0.616] | 0.399 [0.390, 0.408] | 0.535 [0.527, 0.544] | 0.307 [0.300, 0.315] | 0.399 [0.390, 0.408] | 10.00 | 2.280 |
| Ablation: captioner candidates + CLIP re-rank | 0.447 [0.432, 0.462] | 0.228 [0.220, 0.235] | 0.453 [0.439, 0.468] | 0.298 [0.288, 0.307] | 0.234 [0.219, 0.251] | 0.582 [0.563, 0.599] | 0.492 [0.476, 0.506] | 3.95 | 0.281 |
| Ablation: VLM candidates + CLIP re-rank | 0.385 [0.373, 0.397] | 0.268 [0.261, 0.275] | 0.529 [0.516, 0.541] | 0.348 [0.340, 0.357] | 0.590 [0.581, 0.598] | 0.268 [0.261, 0.275] | 0.348 [0.340, 0.357] | 10.00 | 2.051 |
| Ablation: hybrid with Florence short caption (no detailed) | 0.553 [0.539, 0.565] | 0.333 [0.325, 0.341] | 0.650 [0.636, 0.663] | 0.432 [0.422, 0.441] | 0.414 [0.403, 0.424] | 0.403 [0.392, 0.413] | 0.483 [0.473, 0.494] | 8.58 | 1.378 |
| Hybrid: captioner ∪ VLM, CLIP re-ranked | 0.499 [0.486, 0.512] | 0.314 [0.307, 0.321] | 0.612 [0.600, 0.625] | 0.407 [0.398, 0.416] | 0.524 [0.515, 0.533] | 0.314 [0.307, 0.321] | 0.407 [0.398, 0.416] | 10.00 | 2.308 |
| Hybrid + learned re-ranker (top 10) | 0.580 [0.566, 0.593] | 0.361 [0.353, 0.369] | 0.706 [0.693, 0.718] | 0.468 [0.459, 0.478] | 0.443 [0.434, 0.451] | 0.361 [0.353, 0.369] | 0.468 [0.459, 0.478] | 10.00 | 2.677 |
| Hybrid + learned re-ranker, adaptive length | 0.567 [0.553, 0.579] | 0.303 [0.295, 0.311] | 0.602 [0.588, 0.616] | 0.396 [0.387, 0.404] | 0.219 [0.209, 0.232] | 0.580 [0.566, 0.592] | 0.573 [0.561, 0.584] | 5.37 | 2.677 |

## COCO test set, synonym-aware matching (WordNet first sense)

| Method | P@5 (syn) | P@10 (syn) | R@10 (syn) | F1@10 (syn) | Halluc. (syn) ↓ |
|---|---|---|---|---|---|
| Captioner: BLIP + TF-IDF unigram (original code) | 0.451 [0.436, 0.465] | 0.231 [0.223, 0.239] | 0.470 [0.455, 0.486] | 0.304 [0.294, 0.313] | 0.202 [0.186, 0.218] |
| Captioner: BLIP + TF-IDF uni+bigram (original code) | 0.465 [0.445, 0.484] | 0.330 [0.315, 0.343] | 0.470 [0.455, 0.485] | 0.373 [0.359, 0.386] | 0.262 [0.245, 0.279] |
| Captioner: BLIP + KeyBERT | 0.455 [0.440, 0.470] | 0.232 [0.224, 0.239] | 0.472 [0.457, 0.487] | 0.305 [0.295, 0.314] | 0.209 [0.193, 0.225] |
| VLM only: Florence-2 (objects + detailed caption) | 0.276 [0.264, 0.288] | 0.253 [0.245, 0.261] | 0.516 [0.501, 0.532] | 0.333 [0.323, 0.343] | 0.589 [0.579, 0.599] |
| CLIP zero-shot (1,000-word vocabulary) | 0.249 [0.238, 0.258] | 0.166 [0.160, 0.172] | 0.347 [0.333, 0.360] | 0.220 [0.212, 0.227] | 0.687 [0.677, 0.697] |
| Ablation: hybrid without CLIP re-ranking | 0.481 [0.467, 0.494] | 0.315 [0.307, 0.323] | 0.627 [0.613, 0.640] | 0.411 [0.402, 0.420] | 0.499 [0.491, 0.509] |
| Ablation: captioner candidates + CLIP re-rank | 0.457 [0.443, 0.472] | 0.233 [0.226, 0.241] | 0.475 [0.460, 0.490] | 0.307 [0.297, 0.317] | 0.210 [0.194, 0.226] |
| Ablation: VLM candidates + CLIP re-rank | 0.392 [0.380, 0.404] | 0.275 [0.267, 0.282] | 0.550 [0.537, 0.562] | 0.359 [0.350, 0.367] | 0.556 [0.547, 0.566] |
| Ablation: hybrid with Florence short caption (no detailed) | 0.562 [0.548, 0.574] | 0.341 [0.333, 0.348] | 0.674 [0.661, 0.687] | 0.443 [0.434, 0.452] | 0.384 [0.372, 0.394] |
| Hybrid: captioner ∪ VLM, CLIP re-ranked | 0.508 [0.494, 0.521] | 0.320 [0.313, 0.328] | 0.634 [0.621, 0.647] | 0.417 [0.409, 0.426] | 0.491 [0.482, 0.501] |
| Hybrid + learned re-ranker (top 10) | 0.586 [0.572, 0.598] | 0.366 [0.357, 0.374] | 0.726 [0.712, 0.739] | 0.477 [0.467, 0.486] | 0.408 [0.399, 0.417] |
| Hybrid + learned re-ranker, adaptive length | 0.571 [0.557, 0.584] | 0.306 [0.298, 0.313] | 0.618 [0.604, 0.632] | 0.401 [0.392, 0.410] | 0.194 [0.184, 0.206] |

## Settings chosen on dev / train

- CLIP hybrid: `{'prompt': 'a photo of {}.', 'agreement_weight': 0.06, 'min_score': None}`
- Hybrid with short caption: `{'prompt': 'a photo of {}.', 'agreement_weight': 0.12, 'min_score': None}`
- Learned re-ranker: logistic regression, C = 10.0 (dev log loss), adaptive threshold = 0.2 (dev F1 over returned words), trained on 33530 candidates (12.5% positive)
- Re-ranker coefficients (standardised features): `{'clip': 0.152, 'clip_z': 0.73, 'clip_rank_pct': 0.09, 'n_sources': 0.418, 'src_captioner': 0.285, 'src_objects': 0.154, 'src_caption': -0.117, 'src_short': 0.465, 'log_rank_captioner': 0.042, 'log_rank_caption': -0.173, 'sqrt_od_area': 0.003, 'log_prior_df': 0.631, 'pos_noun': 0.117, 'pos_adj': -0.209, 'pos_verb': 0.03, 'n_words': 0.19, 'log_n_candidates': -0.114}`

## Paired differences: Hybrid + learned re-ranker, adaptive length minus each method

Positive = higher for the main method. For hallucination, negative is better.

| vs | P@5 | F1@10 | F1 (returned) | Halluc. rate ↓ |
|---|---|---|---|---|
| Captioner: BLIP + TF-IDF unigram (original code) | +0.127 [+0.115, +0.139] | +0.101 [+0.093, +0.109] | +0.082 [+0.070, +0.093] | -0.007 [-0.022, +0.009] |
| Captioner: BLIP + TF-IDF uni+bigram (original code) | +0.120 [+0.105, +0.136] | +0.035 [+0.024, +0.046] | +0.113 [+0.100, +0.124] | -0.069 [-0.086, -0.053] |
| Captioner: BLIP + KeyBERT | +0.123 [+0.110, +0.135] | +0.101 [+0.093, +0.108] | +0.082 [+0.071, +0.093] | -0.014 [-0.029, +0.001] |
| VLM only: Florence-2 (objects + detailed caption) | +0.303 [+0.288, +0.318] | +0.077 [+0.066, +0.087] | +0.254 [+0.242, +0.265] | -0.403 [-0.415, -0.390] |
| CLIP zero-shot (1,000-word vocabulary) | +0.324 [+0.309, +0.339] | +0.181 [+0.171, +0.192] | +0.358 [+0.346, +0.372] | -0.515 [-0.529, -0.501] |
| Ablation: hybrid without CLIP re-ranking | +0.096 [+0.085, +0.108] | -0.003 [-0.011, +0.004] | +0.174 [+0.165, +0.182] | -0.315 [-0.326, -0.304] |
| Ablation: captioner candidates + CLIP re-rank | +0.120 [+0.108, +0.131] | +0.098 [+0.090, +0.106] | +0.081 [+0.070, +0.092] | -0.015 [-0.030, -0.000] |
| Ablation: VLM candidates + CLIP re-rank | +0.182 [+0.168, +0.195] | +0.047 [+0.038, +0.057] | +0.225 [+0.213, +0.236] | -0.370 [-0.383, -0.357] |
| Ablation: hybrid with Florence short caption (no detailed) | +0.014 [+0.007, +0.022] | -0.036 [-0.041, -0.030] | +0.090 [+0.082, +0.097] | -0.195 [-0.205, -0.185] |
| Hybrid: captioner ∪ VLM, CLIP re-ranked | +0.068 [+0.057, +0.079] | -0.011 [-0.018, -0.004] | +0.166 [+0.156, +0.175] | -0.304 [-0.316, -0.292] |
| Hybrid + learned re-ranker (top 10) | -0.014 [-0.017, -0.010] | -0.072 [-0.078, -0.066] | +0.105 [+0.097, +0.113] | -0.223 [-0.232, -0.212] |

## Paired differences: Hybrid: captioner ∪ VLM, CLIP re-ranked minus each method

| vs | P@5 | F1@10 | F1 (returned) | Halluc. rate ↓ |
|---|---|---|---|---|
| Captioner: BLIP + TF-IDF unigram (original code) | +0.059 [+0.048, +0.071] | +0.112 [+0.104, +0.121] | -0.084 [-0.097, -0.071] | +0.297 [+0.280, +0.313] |
| Captioner: BLIP + TF-IDF uni+bigram (original code) | +0.053 [+0.038, +0.068] | +0.046 [+0.035, +0.057] | -0.053 [-0.066, -0.040] | +0.235 [+0.217, +0.251] |
| Captioner: BLIP + KeyBERT | +0.055 [+0.044, +0.067] | +0.112 [+0.103, +0.120] | -0.084 [-0.097, -0.071] | +0.291 [+0.274, +0.306] |
| VLM only: Florence-2 (objects + detailed caption) | +0.236 [+0.222, +0.249] | +0.088 [+0.079, +0.098] | +0.088 [+0.079, +0.098] | -0.099 [-0.110, -0.089] |
| CLIP zero-shot (1,000-word vocabulary) | +0.256 [+0.243, +0.272] | +0.192 [+0.182, +0.203] | +0.192 [+0.182, +0.203] | -0.211 [-0.222, -0.201] |
| Ablation: hybrid without CLIP re-ranking | +0.028 [+0.021, +0.036] | +0.008 [+0.001, +0.015] | +0.008 [+0.001, +0.015] | -0.011 [-0.019, -0.003] |
| Ablation: captioner candidates + CLIP re-rank | +0.052 [+0.041, +0.064] | +0.109 [+0.101, +0.117] | -0.085 [-0.097, -0.072] | +0.290 [+0.273, +0.304] |
| Ablation: VLM candidates + CLIP re-rank | +0.114 [+0.104, +0.125] | +0.058 [+0.052, +0.065] | +0.058 [+0.052, +0.065] | -0.066 [-0.071, -0.060] |
| Ablation: hybrid with Florence short caption (no detailed) | -0.054 [-0.063, -0.043] | -0.025 [-0.032, -0.017] | -0.076 [-0.085, -0.068] | +0.110 [+0.099, +0.122] |
| Hybrid + learned re-ranker (top 10) | -0.081 [-0.093, -0.071] | -0.061 [-0.068, -0.055] | -0.061 [-0.068, -0.055] | +0.081 [+0.075, +0.088] |
| Hybrid + learned re-ranker, adaptive length | -0.068 [-0.079, -0.057] | +0.011 [+0.004, +0.018] | -0.166 [-0.175, -0.156] | +0.304 [+0.292, +0.316] |

## Calibration of confidence scores (COCO test, returned keywords)

| Score | ECE ↓ | Brier ↓ | Mean confidence | Accuracy | Keywords |
|---|---|---|---|---|---|
| CLIP hybrid + Platt scaling | 0.019 | 0.157 | 0.304 | 0.314 | 10000 |
| Learned re-ranker | 0.028 | 0.154 | 0.364 | 0.361 | 10000 |

![Calibration](figures/calibration.png)

![Threshold trade-off](figures/threshold_tradeoff.png)

## Flickr30k 1k test split (transfer: everything fitted and tuned on COCO), 1000 images

| Method | P@5 | P@10 | R@10 | F1@10 | Halluc. rate ↓ | P (returned) | F1 (returned) | Avg # kw |
|---|---|---|---|---|---|---|---|---|
| Captioner: BLIP + TF-IDF unigram (original code) | 0.348 [0.334, 0.362] | 0.176 [0.168, 0.183] | 0.295 [0.282, 0.306] | 0.215 [0.206, 0.223] | 0.316 [0.297, 0.335] | 0.512 [0.492, 0.531] | 0.358 [0.344, 0.371] | 3.46 |
| Captioner: BLIP + TF-IDF uni+bigram (original code) | 0.370 [0.350, 0.387] | 0.235 [0.223, 0.246] | 0.296 [0.283, 0.307] | 0.251 [0.240, 0.262] | 0.386 [0.367, 0.406] | 0.447 [0.427, 0.467] | 0.335 [0.321, 0.348] | 5.35 |
| Captioner: BLIP + KeyBERT | 0.353 [0.339, 0.367] | 0.179 [0.171, 0.186] | 0.300 [0.287, 0.312] | 0.218 [0.210, 0.227] | 0.321 [0.303, 0.338] | 0.507 [0.487, 0.525] | 0.362 [0.348, 0.375] | 3.54 |
| VLM only: Florence-2 (objects + detailed caption) | 0.181 [0.170, 0.192] | 0.231 [0.223, 0.239] | 0.385 [0.371, 0.399] | 0.281 [0.271, 0.291] | 0.643 [0.634, 0.654] | 0.231 [0.223, 0.239] | 0.281 [0.271, 0.291] | 10.00 |
| CLIP zero-shot (1,000-word vocabulary) | 0.159 [0.150, 0.169] | 0.116 [0.110, 0.122] | 0.189 [0.179, 0.200] | 0.140 [0.133, 0.148] | 0.795 [0.787, 0.803] | 0.116 [0.110, 0.122] | 0.140 [0.133, 0.148] | 10.00 |
| Ablation: hybrid without CLIP re-ranking | 0.388 [0.375, 0.400] | 0.278 [0.270, 0.286] | 0.462 [0.448, 0.474] | 0.338 [0.329, 0.347] | 0.581 [0.573, 0.590] | 0.278 [0.270, 0.286] | 0.338 [0.329, 0.347] | 10.00 |
| Ablation: captioner candidates + CLIP re-rank | 0.356 [0.342, 0.369] | 0.179 [0.172, 0.186] | 0.300 [0.288, 0.312] | 0.219 [0.210, 0.227] | 0.321 [0.304, 0.339] | 0.506 [0.486, 0.523] | 0.362 [0.348, 0.375] | 3.56 |
| Ablation: VLM candidates + CLIP re-rank | 0.354 [0.342, 0.366] | 0.257 [0.249, 0.265] | 0.420 [0.407, 0.433] | 0.311 [0.302, 0.320] | 0.602 [0.593, 0.611] | 0.257 [0.249, 0.265] | 0.311 [0.302, 0.320] | 10.00 |
| Ablation: hybrid with Florence short caption (no detailed) | 0.486 [0.473, 0.500] | 0.304 [0.295, 0.312] | 0.498 [0.485, 0.511] | 0.368 [0.359, 0.377] | 0.495 [0.485, 0.505] | 0.349 [0.339, 0.358] | 0.399 [0.389, 0.409] | 8.97 |
| Hybrid: captioner ∪ VLM, CLIP re-ranked | 0.453 [0.440, 0.466] | 0.299 [0.291, 0.307] | 0.491 [0.478, 0.503] | 0.362 [0.353, 0.371] | 0.548 [0.538, 0.557] | 0.299 [0.291, 0.307] | 0.362 [0.353, 0.371] | 10.00 |
| Hybrid + learned re-ranker (top 10) | 0.522 [0.509, 0.536] | 0.340 [0.331, 0.348] | 0.556 [0.542, 0.568] | 0.411 [0.402, 0.420] | 0.485 [0.476, 0.494] | 0.340 [0.331, 0.348] | 0.411 [0.402, 0.420] | 10.00 |
| Hybrid + learned re-ranker, adaptive length | 0.506 [0.492, 0.519] | 0.271 [0.263, 0.279] | 0.452 [0.438, 0.464] | 0.331 [0.322, 0.339] | 0.287 [0.273, 0.299] | 0.529 [0.515, 0.542] | 0.470 [0.459, 0.482] | 5.21 |

Paired differences on Flickr30k, Hybrid + learned re-ranker, adaptive length minus:

| vs | P@5 | F1@10 | F1 (returned) | Halluc. rate ↓ |
|---|---|---|---|---|
| Captioner: BLIP + TF-IDF unigram (original code) | +0.157 [+0.145, +0.170] | +0.116 [+0.108, +0.124] | +0.112 [+0.101, +0.124] | -0.029 [-0.045, -0.013] |
| Hybrid: captioner ∪ VLM, CLIP re-ranked | +0.053 [+0.041, +0.065] | -0.031 [-0.039, -0.024] | +0.108 [+0.099, +0.117] | -0.261 [-0.273, -0.249] |

Flickr30k, synonym-aware:

| Method | P@5 (syn) | P@10 (syn) | R@10 (syn) | F1@10 (syn) | Halluc. (syn) ↓ |
|---|---|---|---|---|---|
| Captioner: BLIP + TF-IDF unigram (original code) | 0.357 [0.343, 0.370] | 0.180 [0.173, 0.187] | 0.308 [0.295, 0.320] | 0.221 [0.213, 0.230] | 0.295 [0.277, 0.313] |
| Captioner: BLIP + TF-IDF uni+bigram (original code) | 0.381 [0.362, 0.399] | 0.241 [0.229, 0.252] | 0.308 [0.295, 0.320] | 0.259 [0.248, 0.270] | 0.364 [0.346, 0.384] |
| Captioner: BLIP + KeyBERT | 0.362 [0.349, 0.376] | 0.183 [0.176, 0.190] | 0.314 [0.301, 0.327] | 0.226 [0.217, 0.234] | 0.299 [0.281, 0.315] |
| VLM only: Florence-2 (objects + detailed caption) | 0.193 [0.182, 0.204] | 0.241 [0.233, 0.249] | 0.406 [0.392, 0.420] | 0.295 [0.285, 0.304] | 0.615 [0.605, 0.626] |
| CLIP zero-shot (1,000-word vocabulary) | 0.167 [0.157, 0.178] | 0.122 [0.116, 0.129] | 0.206 [0.195, 0.217] | 0.149 [0.142, 0.157] | 0.761 [0.751, 0.769] |
| Ablation: hybrid without CLIP re-ranking | 0.398 [0.385, 0.410] | 0.286 [0.279, 0.295] | 0.482 [0.469, 0.494] | 0.350 [0.341, 0.360] | 0.552 [0.543, 0.562] |
| Ablation: captioner candidates + CLIP re-rank | 0.365 [0.351, 0.379] | 0.183 [0.176, 0.190] | 0.315 [0.301, 0.327] | 0.226 [0.217, 0.234] | 0.299 [0.282, 0.316] |
| Ablation: VLM candidates + CLIP re-rank | 0.367 [0.355, 0.379] | 0.267 [0.260, 0.275] | 0.444 [0.431, 0.456] | 0.325 [0.316, 0.334] | 0.565 [0.556, 0.575] |
| Ablation: hybrid with Florence short caption (no detailed) | 0.495 [0.481, 0.508] | 0.311 [0.302, 0.319] | 0.518 [0.505, 0.531] | 0.378 [0.369, 0.388] | 0.468 [0.458, 0.479] |
| Hybrid: captioner ∪ VLM, CLIP re-ranked | 0.463 [0.450, 0.476] | 0.307 [0.299, 0.315] | 0.512 [0.499, 0.525] | 0.374 [0.365, 0.383] | 0.514 [0.504, 0.523] |
| Hybrid + learned re-ranker (top 10) | 0.528 [0.514, 0.542] | 0.344 [0.335, 0.351] | 0.573 [0.559, 0.586] | 0.419 [0.410, 0.428] | 0.459 [0.450, 0.468] |
| Hybrid + learned re-ranker, adaptive length | 0.511 [0.497, 0.526] | 0.274 [0.266, 0.281] | 0.466 [0.452, 0.479] | 0.336 [0.327, 0.345] | 0.271 [0.258, 0.283] |

## Inference time

End-to-end per-image latency at batch size 1 on Apple M5 (MPS GPU backend), mean over 50 test images after one warm-up image. Model loading and one-off setup (CLIP vocabulary encoding) excluded.

| Method | mean s | median s | std s |
|---|---|---|---|
| Captioner: BLIP + TF-IDF unigram (original code) | 0.245 | 0.247 | 0.043 |
| Captioner: BLIP + TF-IDF uni+bigram (original code) | 0.245 | 0.248 | 0.044 |
| Captioner: BLIP + KeyBERT | 0.253 | 0.256 | 0.043 |
| VLM only: Florence-2 (objects + detailed caption) | 2.010 | 1.976 | 0.407 |
| CLIP zero-shot (1,000-word vocabulary) | 0.012 | 0.011 | 0.001 |
| Ablation: hybrid without CLIP re-ranking | 2.280 | 2.248 | 0.428 |
| Ablation: captioner candidates + CLIP re-rank | 0.281 | 0.284 | 0.046 |
| Ablation: VLM candidates + CLIP re-rank | 2.051 | 2.017 | 0.413 |
| Ablation: hybrid with Florence short caption (no detailed) | 1.378 | 1.302 | 0.340 |
| Hybrid: captioner ∪ VLM, CLIP re-ranked | 2.308 | 2.277 | 0.429 |
| Hybrid + learned re-ranker (top 10) | 2.677 | 2.634 | 0.427 |
| Hybrid + learned re-ranker, adaptive length | 2.677 | 2.634 | 0.427 |
