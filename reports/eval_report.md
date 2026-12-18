# Eval report

Golden pairs: 360 (107 relevant, 60 with an author label). Prompt version `f3302713`.

## Quality vs cost

| model | F1 [95% CI] | precision | recall | $/1K pairs | $/run (310 post-gate pairs, gates v2) | p50 | p95 | local s/1K pairs | fmt-fail |
|---|---|---|---|---|---|---|---|---|---|
| haiku-4-5 | 0.701 [0.621, 0.774] | 0.886 | 0.579 | $3.8096 | $1.18 | 1026 ms | 2839 ms | n/a | 0.3% |
| sonnet-4-6 | 0.822 [0.760, 0.874] | 0.900 | 0.757 | $3.9069 | $1.21 | 1368 ms | 2049 ms | n/a | 0.0% |
| mbert-base | 0.816 [0.759, 0.868] | 0.784 | 0.850 | $0 API | $0 API | 9 ms | 12 ms | 4.5 s | 0.0% |
| mbert-large | 0.822 [0.765, 0.875] | 0.822 | 0.822 | $0 API | $0 API | 15 ms | 23 ms | 11.5 s | 0.0% |
| qwen-lora | 0.818 [0.758, 0.873] | 0.865 | 0.776 | $0 API | $0 API | 93 ms | 120 ms | 98.2 s | 0.0% |
| qwen-zeroshot | 0.554 [0.481, 0.620] | 0.444 | 0.738 | $0 API | $0 API | 112 ms | 276 ms | 139.4 s | 0.0% |
| tfidf-lr | 0.795 [0.733, 0.851] | 0.777 | 0.813 | $0 API | $0 API | 1 ms | 1 ms | 0.2 s | 0.0% |
| teacher-opus | 0.937 [0.901, 0.968] | 0.970 | 0.907 | n/a | n/a | n/a | n/a | n/a | 0.0% |

Cost and latency come from recorded token usage and recorded `latency_ms`. `$/1K pairs` is the mean cost per pair scaled to 1000 pairs. `$/run` is the mean cost per pair times 310 pairs: the 822 candidate pairs of the committed snapshot that pass gates v2.

`local` rows are distilled students scored from committed prediction files: marginal API cost is $0 (`$0 API`), `local s/1K pairs` is the measured laptop inference time (`evals/students/bench.json`). Student latency is per-item local inference and excludes the network, unlike the Bedrock latencies. `labeler` rows (the teacher ceiling) are kept out of the paired differences.

## Precision / recall / F1

Positive = relevant. 95% percentile bootstrap CIs over pairs (2000 resamples, seed 0). Last column is TP/FP/FN/TN.

| model / view | n | precision | recall | F1 | TP/FP/FN/TN |
|---|---|---|---|---|---|
| haiku-4-5 / model-only (all pairs) | 360 | 0.886 [0.804, 0.957] | 0.579 [0.487, 0.670] | 0.701 [0.621, 0.774] | 62/8/45/245 |
| haiku-4-5 / model-only (test split) | 180 | 0.892 [0.778, 0.976] | 0.600 [0.469, 0.721] | 0.717 [0.603, 0.814] | 33/4/22/121 |
| haiku-4-5 / end-to-end, gates v1 (test split) | 180 | 0.885 [0.750, 1.000] | 0.418 [0.288, 0.542] | 0.568 [0.431, 0.682] | 23/3/32/122 |
| haiku-4-5 / end-to-end, gates v2 (test split) | 180 | 0.903 [0.786, 1.000] | 0.509 [0.377, 0.640] | 0.651 [0.522, 0.758] | 28/3/27/122 |
| haiku-4-5 / model-only (dev split) | 180 | 0.879 [0.763, 0.973] | 0.558 [0.420, 0.690] | 0.682 [0.554, 0.789] | 29/4/23/124 |
| haiku-4-5 / end-to-end, gates v1 (dev split) | 180 | 0.885 [0.750, 1.000] | 0.442 [0.310, 0.580] | 0.590 [0.455, 0.707] | 23/3/29/125 |
| haiku-4-5 / end-to-end, gates v2 (dev split) | 180 | 0.903 [0.789, 1.000] | 0.538 [0.404, 0.673] | 0.675 [0.550, 0.785] | 28/3/24/125 |
| haiku-4-5 / author-labeled rows only | 60 | 0.909 [0.692, 1.000] | 0.588 [0.353, 0.824] | 0.714 [0.480, 0.880] | 10/1/7/42 |
| sonnet-4-6 / model-only (all pairs) | 360 | 0.900 [0.833, 0.957] | 0.757 [0.673, 0.837] | 0.822 [0.760, 0.874] | 81/9/26/244 |
| sonnet-4-6 / model-only (test split) | 180 | 0.872 [0.773, 0.959] | 0.745 [0.622, 0.852] | 0.804 [0.713, 0.881] | 41/6/14/119 |
| sonnet-4-6 / end-to-end, gates v1 (test split) | 180 | 0.829 [0.697, 0.943] | 0.527 [0.396, 0.660] | 0.644 [0.523, 0.750] | 29/6/26/119 |
| sonnet-4-6 / end-to-end, gates v2 (test split) | 180 | 0.854 [0.740, 0.953] | 0.636 [0.500, 0.765] | 0.729 [0.614, 0.824] | 35/6/20/119 |
| sonnet-4-6 / model-only (dev split) | 180 | 0.930 [0.846, 1.000] | 0.769 [0.647, 0.879] | 0.842 [0.753, 0.914] | 40/3/12/125 |
| sonnet-4-6 / end-to-end, gates v1 (dev split) | 180 | 0.938 [0.844, 1.000] | 0.577 [0.442, 0.709] | 0.714 [0.594, 0.816] | 30/2/22/126 |
| sonnet-4-6 / end-to-end, gates v2 (dev split) | 180 | 0.951 [0.875, 1.000] | 0.750 [0.627, 0.865] | 0.839 [0.747, 0.909] | 39/2/13/126 |
| sonnet-4-6 / author-labeled rows only | 60 | 0.917 [0.714, 1.000] | 0.647 [0.412, 0.870] | 0.759 [0.545, 0.909] | 11/1/6/42 |
| mbert-base / model-only (all pairs) | 360 | 0.784 [0.708, 0.853] | 0.850 [0.779, 0.914] | 0.816 [0.759, 0.868] | 91/25/16/228 |
| mbert-base / model-only (test split) | 180 | 0.780 [0.672, 0.878] | 0.836 [0.729, 0.929] | 0.807 [0.722, 0.880] | 46/13/9/112 |
| mbert-base / end-to-end, gates v1 (test split) | 180 | 0.767 [0.639, 0.889] | 0.600 [0.471, 0.727] | 0.673 [0.559, 0.776] | 33/10/22/115 |
| mbert-base / end-to-end, gates v2 (test split) | 180 | 0.769 [0.652, 0.879] | 0.727 [0.604, 0.843] | 0.748 [0.651, 0.831] | 40/12/15/113 |
| mbert-base / model-only (dev split) | 180 | 0.789 [0.681, 0.889] | 0.865 [0.763, 0.951] | 0.826 [0.740, 0.897] | 45/12/7/116 |
| mbert-base / end-to-end, gates v1 (dev split) | 180 | 0.773 [0.649, 0.886] | 0.654 [0.528, 0.783] | 0.708 [0.600, 0.809] | 34/10/18/118 |
| mbert-base / end-to-end, gates v2 (dev split) | 180 | 0.786 [0.679, 0.887] | 0.846 [0.745, 0.940] | 0.815 [0.729, 0.889] | 44/12/8/116 |
| mbert-base / author-labeled rows only | 60 | 0.733 [0.500, 0.938] | 0.647 [0.421, 0.867] | 0.688 [0.480, 0.842] | 11/4/6/39 |
| mbert-large / model-only (all pairs) | 360 | 0.822 [0.750, 0.893] | 0.822 [0.748, 0.891] | 0.822 [0.765, 0.875] | 88/19/19/234 |
| mbert-large / model-only (test split) | 180 | 0.827 [0.720, 0.925] | 0.782 [0.667, 0.885] | 0.804 [0.711, 0.879] | 43/9/12/116 |
| mbert-large / end-to-end, gates v1 (test split) | 180 | 0.833 [0.700, 0.944] | 0.545 [0.412, 0.672] | 0.659 [0.536, 0.760] | 30/6/25/119 |
| mbert-large / end-to-end, gates v2 (test split) | 180 | 0.837 [0.717, 0.943] | 0.655 [0.528, 0.776] | 0.735 [0.623, 0.822] | 36/7/19/118 |
| mbert-large / model-only (dev split) | 180 | 0.818 [0.708, 0.919] | 0.865 [0.765, 0.948] | 0.841 [0.759, 0.912] | 45/10/7/118 |
| mbert-large / end-to-end, gates v1 (dev split) | 180 | 0.805 [0.667, 0.927] | 0.635 [0.509, 0.769] | 0.710 [0.598, 0.810] | 33/8/19/120 |
| mbert-large / end-to-end, gates v2 (dev split) | 180 | 0.830 [0.724, 0.931] | 0.846 [0.742, 0.938] | 0.838 [0.758, 0.911] | 44/9/8/119 |
| mbert-large / author-labeled rows only | 60 | 0.733 [0.500, 0.941] | 0.647 [0.412, 0.867] | 0.688 [0.467, 0.850] | 11/4/6/39 |
| qwen-lora / model-only (all pairs) | 360 | 0.865 [0.793, 0.929] | 0.776 [0.698, 0.851] | 0.818 [0.758, 0.873] | 83/13/24/240 |
| qwen-lora / model-only (test split) | 180 | 0.816 [0.703, 0.920] | 0.727 [0.603, 0.833] | 0.769 [0.667, 0.848] | 40/9/15/116 |
| qwen-lora / end-to-end, gates v1 (test split) | 180 | 0.811 [0.676, 0.933] | 0.545 [0.406, 0.673] | 0.652 [0.529, 0.753] | 30/7/25/118 |
| qwen-lora / end-to-end, gates v2 (test split) | 180 | 0.837 [0.714, 0.943] | 0.655 [0.524, 0.774] | 0.735 [0.623, 0.826] | 36/7/19/118 |
| qwen-lora / model-only (dev split) | 180 | 0.915 [0.827, 0.981] | 0.827 [0.717, 0.926] | 0.869 [0.791, 0.932] | 43/4/9/124 |
| qwen-lora / end-to-end, gates v1 (dev split) | 180 | 0.889 [0.778, 0.974] | 0.615 [0.490, 0.754] | 0.727 [0.621, 0.828] | 32/4/20/124 |
| qwen-lora / end-to-end, gates v2 (dev split) | 180 | 0.913 [0.824, 0.980] | 0.808 [0.694, 0.915] | 0.857 [0.776, 0.923] | 42/4/10/124 |
| qwen-lora / author-labeled rows only | 60 | 0.750 [0.467, 1.000] | 0.529 [0.296, 0.765] | 0.621 [0.364, 0.800] | 9/3/8/40 |
| qwen-zeroshot / model-only (all pairs) | 360 | 0.444 [0.370, 0.518] | 0.738 [0.651, 0.819] | 0.554 [0.481, 0.620] | 79/99/28/154 |
| qwen-zeroshot / model-only (test split) | 180 | 0.419 [0.318, 0.522] | 0.655 [0.519, 0.780] | 0.511 [0.406, 0.606] | 36/50/19/75 |
| qwen-zeroshot / end-to-end, gates v1 (test split) | 180 | 0.615 [0.457, 0.765] | 0.436 [0.316, 0.566] | 0.511 [0.386, 0.626] | 24/15/31/110 |
| qwen-zeroshot / end-to-end, gates v2 (test split) | 180 | 0.566 [0.434, 0.702] | 0.545 [0.417, 0.673] | 0.556 [0.437, 0.661] | 30/23/25/102 |
| qwen-zeroshot / model-only (dev split) | 180 | 0.467 [0.365, 0.566] | 0.827 [0.714, 0.922] | 0.597 [0.496, 0.684] | 43/49/9/79 |
| qwen-zeroshot / end-to-end, gates v1 (dev split) | 180 | 0.696 [0.567, 0.825] | 0.615 [0.481, 0.745] | 0.653 [0.539, 0.757] | 32/14/20/114 |
| qwen-zeroshot / end-to-end, gates v2 (dev split) | 180 | 0.700 [0.588, 0.818] | 0.808 [0.692, 0.909] | 0.750 [0.656, 0.835] | 42/18/10/110 |
| qwen-zeroshot / author-labeled rows only | 60 | 0.476 [0.269, 0.700] | 0.588 [0.353, 0.824] | 0.526 [0.313, 0.703] | 10/11/7/32 |
| tfidf-lr / model-only (all pairs) | 360 | 0.777 [0.699, 0.854] | 0.813 [0.739, 0.882] | 0.795 [0.733, 0.851] | 87/25/20/228 |
| tfidf-lr / model-only (test split) | 180 | 0.820 [0.708, 0.917] | 0.745 [0.623, 0.860] | 0.781 [0.685, 0.864] | 41/9/14/116 |
| tfidf-lr / end-to-end, gates v1 (test split) | 180 | 0.829 [0.690, 0.947] | 0.527 [0.388, 0.655] | 0.644 [0.512, 0.747] | 29/6/26/119 |
| tfidf-lr / end-to-end, gates v2 (test split) | 180 | 0.800 [0.683, 0.907] | 0.655 [0.522, 0.774] | 0.720 [0.608, 0.812] | 36/9/19/116 |
| tfidf-lr / model-only (dev split) | 180 | 0.742 [0.630, 0.847] | 0.885 [0.790, 0.962] | 0.807 [0.722, 0.881] | 46/16/6/112 |
| tfidf-lr / end-to-end, gates v1 (dev split) | 180 | 0.733 [0.605, 0.857] | 0.635 [0.510, 0.767] | 0.680 [0.568, 0.781] | 33/12/19/116 |
| tfidf-lr / end-to-end, gates v2 (dev split) | 180 | 0.738 [0.625, 0.845] | 0.865 [0.768, 0.951] | 0.796 [0.710, 0.872] | 45/16/7/112 |
| tfidf-lr / author-labeled rows only | 60 | 0.769 [0.500, 1.000] | 0.588 [0.353, 0.812] | 0.667 [0.444, 0.839] | 10/3/7/40 |
| teacher-opus / model-only (all pairs) | 360 | 0.970 [0.933, 1.000] | 0.907 [0.850, 0.955] | 0.937 [0.901, 0.968] | 97/3/10/250 |
| teacher-opus / model-only (test split) | 180 | 0.958 [0.894, 1.000] | 0.836 [0.732, 0.926] | 0.893 [0.824, 0.949] | 46/2/9/123 |
| teacher-opus / end-to-end, gates v1 (test split) | 180 | 0.943 [0.853, 1.000] | 0.600 [0.469, 0.724] | 0.733 [0.622, 0.824] | 33/2/22/123 |
| teacher-opus / end-to-end, gates v2 (test split) | 180 | 0.951 [0.878, 1.000] | 0.709 [0.581, 0.823] | 0.812 [0.716, 0.891] | 39/2/16/123 |
| teacher-opus / model-only (dev split) | 180 | 0.981 [0.940, 1.000] | 0.981 [0.934, 1.000] | 0.981 [0.949, 1.000] | 51/1/1/127 |
| teacher-opus / end-to-end, gates v1 (dev split) | 180 | 0.974 [0.917, 1.000] | 0.712 [0.592, 0.830] | 0.822 [0.733, 0.902] | 37/1/15/127 |
| teacher-opus / end-to-end, gates v2 (dev split) | 180 | 0.980 [0.939, 1.000] | 0.962 [0.904, 1.000] | 0.971 [0.933, 1.000] | 50/1/2/127 |
| teacher-opus / author-labeled rows only | 60 | 0.786 [0.545, 1.000] | 0.647 [0.409, 0.867] | 0.710 [0.483, 0.870] | 11/3/6/40 |

## Paired difference in F1

- sonnet-4-6 minus haiku-4-5: model-only 0.122 [0.058, 0.188], end-to-end (test pairs, gates v2) 0.078 [-0.025, 0.194] (significant at the model-only level).
- mbert-base minus sonnet-4-6: model-only -0.006 [-0.070, 0.061], end-to-end (test pairs, gates v2) 0.018 [-0.081, 0.121] (no significant difference at the model-only level).
- mbert-base minus haiku-4-5: model-only 0.116 [0.041, 0.195], end-to-end (test pairs, gates v2) 0.097 [-0.004, 0.212] (significant at the model-only level).
- mbert-large minus sonnet-4-6: model-only 0.000 [-0.061, 0.066], end-to-end (test pairs, gates v2) 0.006 [-0.100, 0.105] (no significant difference at the model-only level).
- mbert-large minus haiku-4-5: model-only 0.122 [0.050, 0.202], end-to-end (test pairs, gates v2) 0.084 [-0.024, 0.199] (significant at the model-only level).
- qwen-lora minus sonnet-4-6: model-only -0.005 [-0.071, 0.068], end-to-end (test pairs, gates v2) 0.006 [-0.095, 0.106] (no significant difference at the model-only level).
- qwen-lora minus haiku-4-5: model-only 0.117 [0.040, 0.199], end-to-end (test pairs, gates v2) 0.084 [-0.020, 0.195] (significant at the model-only level).
- qwen-zeroshot minus sonnet-4-6: model-only -0.268 [-0.345, -0.195], end-to-end (test pairs, gates v2) -0.174 [-0.296, -0.058] (significant at the model-only level).
- qwen-zeroshot minus haiku-4-5: model-only -0.146 [-0.235, -0.056], end-to-end (test pairs, gates v2) -0.096 [-0.226, 0.036] (significant at the model-only level).
- tfidf-lr minus sonnet-4-6: model-only -0.028 [-0.103, 0.049], end-to-end (test pairs, gates v2) -0.009 [-0.128, 0.105] (no significant difference at the model-only level).
- tfidf-lr minus haiku-4-5: model-only 0.094 [0.010, 0.183], end-to-end (test pairs, gates v2) 0.069 [-0.054, 0.186] (significant at the model-only level).

## Distilled students

Headline rows use the seed picked on the training-validation split (`evals/students/manifest.json`), chosen before scoring on the golden set. Model-only F1 point estimates by seed:

| student | headline seed | seeds | F1 per seed | mean +/- sd |
|---|---|---|---|---|
| mbert-base | 0 | 0, 1, 2 | 0.816, 0.814, 0.762 | 0.797 +/- 0.030 |
| mbert-large | 0 | 0, 1, 2 | 0.822, 0.807, 0.820 | 0.817 +/- 0.008 |
| qwen-lora | 1 | 0, 1, 2 | 0.786, 0.818, 0.842 | 0.815 +/- 0.028 |
| qwen-zeroshot | 0 | 0 | 0.554 | 0.554 +/- 0.000 |
| tfidf-lr | 0 | 0 | 0.795 | 0.795 +/- 0.000 |

Learning curve (model-only F1, mean over runs):

| student | train labels | runs | F1 |
|---|---|---|---|
| mbert-base | 500 | 3 | 0.683 |
| mbert-base | 1000 | 3 | 0.750 |
| mbert-base | 2000 | 3 | 0.800 |
| mbert-base | 3368 | 3 | 0.805 |
| tfidf-lr | 500 | 3 | 0.772 |
| tfidf-lr | 1000 | 3 | 0.793 |
| tfidf-lr | 2000 | 3 | 0.780 |
| tfidf-lr | 3368 | 3 | 0.795 |

Unseen-feed slice (model-only F1 [95% CI]). Students were trained on HN plus the paged RSS feeds arstechnica, electrek, techcrunch. Golden RSS items from any other feed are unseen; HN items and items from those three feeds are seen.

| model | unseen feeds (n=48, relevant=20) | seen feeds (n=312, relevant=87) |
|---|---|---|
| haiku-4-5 | 0.778 [0.600, 0.909] | 0.681 [0.583, 0.760] |
| sonnet-4-6 | 0.821 [0.667, 0.936] | 0.823 [0.757, 0.884] |
| mbert-base | 0.809 [0.667, 0.913] | 0.818 [0.755, 0.877] |
| mbert-large | 0.837 [0.690, 0.941] | 0.819 [0.752, 0.877] |
| qwen-lora | 0.837 [0.692, 0.939] | 0.812 [0.745, 0.871] |
| qwen-zeroshot | 0.586 [0.423, 0.724] | 0.546 [0.465, 0.624] |
| tfidf-lr | 0.791 [0.634, 0.912] | 0.795 [0.724, 0.855] |
| teacher-opus | 0.947 [0.857, 1.000] | 0.935 [0.893, 0.970] |

Teacher quality (`data/distill/teacher/agreement.json`): self-agreement K vs T (n=480) binary kappa 0.936, category kappa 0.877, raw binary agreement 97.3%; teacher pass G vs golden (n=360) F1 0.937, P 0.970, R 0.907.

## Labeler agreement

- Labelers (pass A vs B, n=360): binary agreement 98.3% (Wilson 95% [96.4%, 99.2%]), binary kappa 0.959, category kappa 0.844, 6 binary disagreements.
- Author blind review vs consensus (n=60, blind labels): binary agreement 80.0% (Wilson 95% [68.2%, 88.2%]), binary kappa 0.514, category kappa 0.171.
- Same rows after the author's 5 post-unblinding corrections (the labels the golden set uses): binary agreement 85.0% (Wilson 95% [73.9%, 91.9%]), binary kappa 0.610, category kappa 0.212. Not a blind figure.

## Format failures

- haiku-4-5: 0.3% (1 calls without a valid judgment; fail-closed, scored as not relevant). By status: budget_exceeded=0, error=0, invalid_output=1, ok=359, refused=0
- sonnet-4-6: 0.0% (0 calls without a valid judgment; fail-closed, scored as not relevant). By status: budget_exceeded=0, error=0, invalid_output=0, ok=360, refused=0
- mbert-base: 0.0% (0 calls without a valid judgment; fail-closed, scored as not relevant). By status: budget_exceeded=0, error=0, invalid_output=0, ok=360, refused=0
- mbert-large: 0.0% (0 calls without a valid judgment; fail-closed, scored as not relevant). By status: budget_exceeded=0, error=0, invalid_output=0, ok=360, refused=0
- qwen-lora: 0.0% (0 calls without a valid judgment; fail-closed, scored as not relevant). By status: budget_exceeded=0, error=0, invalid_output=0, ok=360, refused=0
- qwen-zeroshot: 0.0% (0 calls without a valid judgment; fail-closed, scored as not relevant). By status: budget_exceeded=0, error=0, invalid_output=0, ok=360, refused=0
- tfidf-lr: 0.0% (0 calls without a valid judgment; fail-closed, scored as not relevant). By status: budget_exceeded=0, error=0, invalid_output=0, ok=360, refused=0
- teacher-opus: 0.0% (0 calls without a valid judgment; fail-closed, scored as not relevant). By status: budget_exceeded=0, error=0, invalid_output=0, ok=360, refused=0

## Gate backtest

On the held-out test split (180 of the 360 golden pairs), gates v2 drop **54.4%** of golden pairs (98/180) and lose **7 of 55** relevant pairs (for comparison, v1: 65.6% dropped, 17/55 lost). On the full unlabeled snapshot (822 candidate pairs) the gates drop 71.4% (v1), 62.3% (v2).

Gates v2 were tuned by looking only at the dev split; the test split is the headline. Both splits are a seeded 50/50 draw stratified by company and relevance (`data/golden/split.json`; dev 180, test 180).

| gates | split | n | dropped | dropped % | relevant lost |
|---|---|---|---|---|---|
| **v1** | **test** | 180 | 118 | 65.6% | 17 of 55 |
| **v2** | **test** | 180 | 98 | 54.4% | 7 of 55 |
| v1 | dev | 180 | 119 | 66.1% | 15 of 52 |
| v2 | dev | 180 | 97 | 53.9% | 1 of 52 |
| v1 | all | 360 | 237 | 65.8% | 32 of 107 |
| v2 | all | 360 | 195 | 54.2% | 8 of 107 |

Full unlabeled snapshot (all candidate pairs):

| gates | pairs | passed | dropped % |
|---|---|---|---|
| v1 | 822 | 235 | 71.4% |
| v2 | 822 | 310 | 62.3% |

Per gate (dropped / relevant lost). A pair failing several gates counts under each.

| gate | v1 test | v1 dev | v1 all | v2 test | v2 dev | v2 all |
|---|---|---|---|---|---|---|
| date | 16 / 6 | 12 / 5 | 28 / 11 | 3 / 1 | 3 / 1 | 6 / 2 |
| entity | 101 / 9 | 107 / 8 | 208 / 17 | 92 / 4 | 94 / 0 | 186 / 4 |
| source | 18 / 3 | 14 / 3 | 32 / 6 | 13 / 2 | 8 / 0 | 21 / 2 |

Relevant pairs still lost to gates v2:

- `6363bc920f6ecb5d:intel` [test] (financial_results): Intel Expects Double-Digit PC Decline in 2027 as Memory Prices Continue to Climb
- `78b140974ca37a56:byd` [test] (operations_supply): BYD reaffirms Hungary EV factory, but production slips to 2027
- `b019c73f8edd32f8:oracle` [test] (product_business): End of the Road for Oracle VirtualBox
- `c1566fffb15882e9:micron` [test] (product_business): Micron 5X00 SSDs throttle to 1 MB/s after 65,535 hours due to a 16-bit counter bug
- `d25009dd949340d7:tesla` [test] (partnership_customer): Port of Oakland gets a new charging depot – and 300 Tesla Semis to go with it
- `d37a862fc5cf5cf8:microsoft` [test] (product_business): Microsoft extends Classic Outlook support to 2035 and postpones forced upgrade
- `ed5a5f31e58794f2:tesla` [dev] (product_business): Musk promises Tesla HW3 owners a discount, not the self-driving they paid for
- `f8584d4613552151:nvidia` [test] (legal_regulatory): Maxine Waters questions timeline on some Nvidia disclosures in SEC filings [pdf]

## Error analysis

### haiku-4-5

8 false positives, 45 false negatives (1 of them fail-closed: no valid judgment). 1 call(s) without a valid judgment in all, scored as not relevant.

**By gold category**

| key | FP | FN |
|---|---|---|
| consumer_content | 1 | 0 |
| financial_results | 0 | 1 |
| leadership_org | 0 | 4 |
| legal_regulatory | 0 | 8 |
| market_commentary | 1 | 0 |
| operations_supply | 0 | 2 |
| opinion_no_news | 2 | 0 |
| other_not_relevant | 2 | 0 |
| partnership_customer | 0 | 2 |
| passing_mention | 1 | 0 |
| product_business | 0 | 24 |
| stale_rehash | 1 | 0 |
| strategy_ma | 0 | 4 |

**By source**

| key | FP | FN |
|---|---|---|
| hn | 5 | 32 |
| rss | 3 | 13 |

**By has-description**

| key | FP | FN |
|---|---|---|
| no | 5 | 32 |
| yes | 3 | 13 |

**By company**

| key | FP | FN |
|---|---|---|
| amazon | 0 | 4 |
| byd | 0 | 3 |
| cloudflare | 0 | 9 |
| intel | 3 | 1 |
| lucid | 0 | 1 |
| micron | 1 | 1 |
| microsoft | 1 | 6 |
| nvidia | 2 | 9 |
| oracle | 0 | 3 |
| rivian | 0 | 2 |
| tesla | 1 | 6 |

**Worst false negatives**

| company | title | gold | predicted | rationale |
|---|---|---|---|---|
| nvidia | Free vibe coded project brings GPU enhancement and 10x frame generation to movies and videos on PC | product_business | consumer_content | Free utility for video enhancement is consumer product content, not business news affecting NVIDIA. |
| cloudflare | Clef 2 | product_business | other_not_relevant | Title-only, ambiguous; headline alone insufficient to identify specific business event. |
| rivian | Rivian Autonomy and AI Day 2026 | product_business | other_not_relevant | Title-only, ambiguous. No description; headline alone insufficient to establish specific event or business impact. |
| amazon | Amazon CloudFront Helped Deliver Grand Theft Auto VI to Players | partnership_customer | consumer_content | Game delivery is consumer content; no business impact on Amazon disclosed in headline or metadata. |
| oracle | Oracle said it sold Microsoft's abandoned GPUs | partnership_customer | other_not_relevant | Title-only, ambiguous phrasing about GPU transaction lacks sufficient detail on materiality or business impact. |
| nvidia | Jensen Huang Admitted Sex With More Foreign Women, Prompting Concerns | leadership_org | wrong_entity | Headline concerns Jensen Huang's personal conduct unrelated to NVIDIA business operations or governance. |
| nvidia | California cops arrest cargo thieves accused of stealing Nvidia chips worth $200M | operations_supply | passing_mention | Nvidia is named but not the subject; article is about cargo theft and law enforcement action, not a company development. |
| oracle | Ellison blames hospital differences as lawmakers grill Oracle | legal_regulatory | opinion_no_news | Title-only, ambiguous; no description clarifies whether this reports a new company-specific event or speculative criticism. |

**Worst false positives**

| company | title | gold | predicted | rationale |
|---|---|---|---|---|
| microsoft | Microsoft: Users may need to reinstall Windows to fix update failures | consumer_content | operations_supply | Microsoft reports Windows update failures requiring reinstallation, an operational issue affecting users and system stability. |
| intel | Leaked Intel Nova Lake ‘die shot’ shows off massive 144 MB game-boosting L3 cache | opinion_no_news | product_business | Leaked product specification for upcoming Intel Nova Lake CPU with new cache architecture signals roadmap progress. |
| nvidia | Lutnick testifies on Megaspeed delay as senators ask, ‘Who knew what and when?’ | opinion_no_news | legal_regulatory | Commerce Secretary testifies on NVIDIA scandal; Senate questions delay in blacklisting Megaspeed by four agencies. |
| micron | Micron's big Apple memory deal is the latest in a string of wins. Now comes the big test | market_commentary | partnership_customer | Headline explicitly names Apple as a major customer win ("big Apple memory deal"), signaling a named partnership material to the business. |
| intel | Intel Contributes Linear Address Space Separation "Lass" Support to KVM | other_not_relevant | product_business | Intel contributes security feature support to KVM hypervisor, a software product development with business impact. |
| intel | IEDM 2026 Unveils TSMC A14, Intel Germanium Nanoribbon and Quantum Focus | passing_mention | product_business | Intel unveils Germanium Nanoribbon technology, a core semiconductor process development. |
| nvidia | ByteDance, Alibaba, Tencent place $35B worth of Nvidia chip orders [Oct 2026] | stale_rehash | partnership_customer | Major customer win: Chinese firms place $35B worth of Nvidia chip orders, a significant named deal. |
| tesla | Insurers Pricing Tesla Miles by Software Version | other_not_relevant | product_business | Headline indicates insurance pricing based on Tesla software versions; suggests product/software impact on Tesla's business model and risk profile. |

### sonnet-4-6

9 false positives, 26 false negatives (0 of them fail-closed: no valid judgment). 0 call(s) without a valid judgment in all, scored as not relevant.

**By gold category**

| key | FP | FN |
|---|---|---|
| financial_results | 0 | 1 |
| leadership_org | 0 | 3 |
| legal_regulatory | 0 | 3 |
| market_commentary | 1 | 0 |
| operations_supply | 0 | 1 |
| opinion_no_news | 4 | 0 |
| other_not_relevant | 1 | 0 |
| partnership_customer | 0 | 1 |
| passing_mention | 2 | 0 |
| product_business | 0 | 17 |
| stale_rehash | 1 | 0 |

**By source**

| key | FP | FN |
|---|---|---|
| hn | 4 | 16 |
| rss | 5 | 10 |

**By has-description**

| key | FP | FN |
|---|---|---|
| no | 4 | 16 |
| yes | 5 | 10 |

**By company**

| key | FP | FN |
|---|---|---|
| amazon | 0 | 1 |
| byd | 0 | 4 |
| cloudflare | 0 | 6 |
| intel | 1 | 1 |
| lucid | 0 | 1 |
| micron | 1 | 0 |
| microsoft | 0 | 2 |
| nvidia | 3 | 6 |
| oracle | 0 | 1 |
| tesla | 3 | 4 |
| tsmc | 1 | 0 |

**Worst false negatives**

| company | title | gold | predicted | rationale |
|---|---|---|---|---|
| nvidia | Free vibe coded project brings GPU enhancement and 10x frame generation to movies and videos on PC | product_business | consumer_content | Article is a consumer-facing how-to/review of a free third-party utility using NVIDIA's SDK, not a company-specific business event. |
| cloudflare | Clef 2 | product_business | other_not_relevant | Title-only, ambiguous; no describable business event, likely developer docs or tool release with insufficient metadata. |
| amazon | Amazon CloudFront Helped Deliver Grand Theft Auto VI to Players | partnership_customer | consumer_content | Amazon CloudFront is featured delivering a consumer game launch; this is consumer/product content without a clear business deal or contract announcement. |
| nvidia | Jensen Huang Admitted Sex With More Foreign Women, Prompting Concerns | leadership_org | other_not_relevant | Headline appears fabricated/sensational personal content about an individual, not a company-specific business event; no reported corporate development. |
| byd | BYD is overhauling the Dolphin with ‘cutting-edge’ technology | product_business | consumer_content | BYD is the principal subject and the article covers a product update/refresh of the Dolphin model, which is product news aimed at consumers. |
| byd | BYD’s new Qin Plus EV is bigger, offers more range, and still starts at $15,000 | product_business | consumer_content | Article is a consumer-oriented product review/feature of BYD's Qin Plus EV, with no clear business impact signal. |
| nvidia | Chip stocks rally ahead of Lutnick's Nvidia grilling | legal_regulatory | passing_mention | Article is about Lutnick's testimony on chip export controls broadly; Nvidia is not the principal subject, just named in headline. |
| byd | BYD’s new SUV looks like a Defender, but it’s cheaper with more power and EV range | product_business | consumer_content | Article is a consumer-facing product review/comparison of BYD's SUV, not a business-impact event. |

**Worst false positives**

| company | title | gold | predicted | rationale |
|---|---|---|---|---|
| nvidia | Government involvement in picking CEOs meets overwhelming opposition, CNBC survey finds | passing_mention | leadership_org | Description mentions government involvement in Nvidia and Jensen Huang's reinstatement as a named company-specific development under scrutiny. |
| tesla | Elon Musk promised Tesla shareholders an AWS. He built it at SpaceX instead | opinion_no_news | strategy_ma | Tesla shut down Dojo in August 2025, failing to deliver promised AWS-style compute business — a named strategic outcome for Tesla. |
| tesla | Tesla spent 2026 quietly quitting the car business | opinion_no_news | strategy_ma | Headline signals a major strategic shift for Tesla away from the car business, with description supporting company-specific strategy analysis. |
| nvidia | Lutnick testifies on Megaspeed delay as senators ask, ‘Who knew what and when?’ | opinion_no_news | legal_regulatory | Senate inquiry into an "Nvidia scandal" involving Commerce's delay blacklisting Megaspeed directly names Nvidia as a principal subject in a legal/regulatory context. |
| micron | Micron's big Apple memory deal is the latest in a string of wins. Now comes the big test | market_commentary | financial_results | Description references a named Apple memory deal and upcoming earnings as key events for Micron. |
| intel | Intel Contributes Linear Address Space Separation "Lass" Support to KVM | other_not_relevant | product_business | Intel contributing LASS support to KVM is a technical/product development event with Intel as the principal subject. |
| tsmc | IEDM 2026 Unveils TSMC A14, Intel Germanium Nanoribbon and Quantum Focus | passing_mention | product_business | TSMC A14 process node is unveiled at IEDM 2026, a new named technology development directly about TSMC. |
| nvidia | ByteDance, Alibaba, Tencent place $35B worth of Nvidia chip orders [Oct 2026] | stale_rehash | partnership_customer | ByteDance, Alibaba, and Tencent placing $35B in chip orders directly names Nvidia as principal subject of a major customer deal. |

### mbert-base

25 false positives, 16 false negatives (0 of them fail-closed: no valid judgment). 0 call(s) without a valid judgment in all, scored as not relevant.

**By gold category**

| key | FP | FN |
|---|---|---|
| consumer_content | 5 | 0 |
| leadership_org | 0 | 1 |
| legal_regulatory | 0 | 1 |
| market_commentary | 1 | 0 |
| opinion_no_news | 6 | 0 |
| other_not_relevant | 2 | 0 |
| partnership_customer | 0 | 1 |
| passing_mention | 10 | 0 |
| product_business | 0 | 12 |
| stale_rehash | 1 | 0 |
| strategy_ma | 0 | 1 |

**By source**

| key | FP | FN |
|---|---|---|
| hn | 10 | 14 |
| rss | 15 | 2 |

**By has-description**

| key | FP | FN |
|---|---|---|
| no | 10 | 14 |
| yes | 15 | 2 |

**By company**

| key | FP | FN |
|---|---|---|
| amazon | 1 | 1 |
| amd | 1 | 0 |
| byd | 3 | 0 |
| cloudflare | 3 | 4 |
| intel | 1 | 0 |
| lucid | 0 | 1 |
| micron | 1 | 0 |
| microsoft | 2 | 3 |
| nvidia | 7 | 2 |
| oracle | 1 | 2 |
| rivian | 0 | 1 |
| tesla | 3 | 2 |
| tsmc | 2 | 0 |

**Worst false negatives**

| company | title | gold | predicted | rationale |
|---|---|---|---|---|
| nvidia | Free vibe coded project brings GPU enhancement and 10x frame generation to movies and videos on PC | product_business | passing_mention | p_relevant=0.07 (student) |
| rivian | Rivian Autonomy and AI Day 2026 | product_business | consumer_content | p_relevant=0.03 (student) |
| amazon | Amazon CloudFront Helped Deliver Grand Theft Auto VI to Players | partnership_customer | consumer_content | p_relevant=0.09 (student) |
| nvidia | Jensen Huang Admitted Sex With More Foreign Women, Prompting Concerns | leadership_org | other_not_relevant | p_relevant=0.18 (student) |
| microsoft | Customer guidance for the out-of-band IIS security update CVE-2026-105519 | product_business | other_not_relevant | p_relevant=0.02 (student) |
| microsoft | Microsoft's new MAI Code 2.1 matches GPT-6.2 Astra's performance | product_business | consumer_content | p_relevant=0.04 (student) |
| microsoft | OpenType moves to Unicode Consortium - how Microsoft, Adobe, and Apple shaped it | product_business | opinion_no_news | p_relevant=0.06 (student) |
| oracle | Oracle24Shell by Xint | product_business | other_not_relevant | p_relevant=0.00 (student) |

**Worst false positives**

| company | title | gold | predicted | rationale |
|---|---|---|---|---|
| nvidia | Open-IOV Broke Nvidia's Enterprise VGPU Paywall with Stock Drivers | passing_mention | legal_regulatory | p_relevant=0.39 (student) |
| tesla | Tesla caught running janky Cybercab test with dolls on milk crates | opinion_no_news | legal_regulatory | p_relevant=0.42 (student) |
| microsoft | The state of CXL in 2026: What’s in production, and what isn’t | passing_mention | product_business | p_relevant=0.63 (student) |
| nvidia | China says Donald Trump and Xi Jinping agreed to "cooperate" on chips | passing_mention | legal_regulatory | p_relevant=0.99 (student) |
| byd | BYD takes Nürburgring production EV record back from Porsche in 6:50 | consumer_content | product_business | p_relevant=0.64 (student) |
| oracle | It looks like Oracle VirtualBox is dead and abandoned | opinion_no_news | product_business | p_relevant=0.52 (student) |
| nvidia | Government involvement in picking CEOs meets overwhelming opposition, CNBC survey finds | passing_mention | legal_regulatory | p_relevant=0.44 (student) |
| tsmc | SMIC says China trails TSMC by 5 to 6 years due to equipment export controls | passing_mention | operations_supply | p_relevant=0.75 (student) |

### mbert-large

19 false positives, 19 false negatives (0 of them fail-closed: no valid judgment). 0 call(s) without a valid judgment in all, scored as not relevant.

**By gold category**

| key | FP | FN |
|---|---|---|
| consumer_content | 3 | 0 |
| leadership_org | 0 | 1 |
| legal_regulatory | 0 | 4 |
| market_commentary | 1 | 0 |
| operations_supply | 0 | 2 |
| opinion_no_news | 7 | 0 |
| other_not_relevant | 3 | 0 |
| partnership_customer | 0 | 1 |
| passing_mention | 3 | 0 |
| product_business | 0 | 10 |
| stale_rehash | 2 | 0 |
| strategy_ma | 0 | 1 |

**By source**

| key | FP | FN |
|---|---|---|
| hn | 10 | 16 |
| rss | 9 | 3 |

**By has-description**

| key | FP | FN |
|---|---|---|
| no | 10 | 16 |
| yes | 9 | 3 |

**By company**

| key | FP | FN |
|---|---|---|
| amazon | 0 | 1 |
| amd | 1 | 0 |
| byd | 1 | 0 |
| cloudflare | 3 | 4 |
| intel | 2 | 0 |
| lucid | 0 | 1 |
| micron | 1 | 0 |
| microsoft | 1 | 4 |
| nvidia | 5 | 5 |
| oracle | 1 | 1 |
| tesla | 3 | 3 |
| tsmc | 1 | 0 |

**Worst false negatives**

| company | title | gold | predicted | rationale |
|---|---|---|---|---|
| nvidia | Free vibe coded project brings GPU enhancement and 10x frame generation to movies and videos on PC | product_business | passing_mention | p_relevant=0.00 (student) |
| amazon | Amazon CloudFront Helped Deliver Grand Theft Auto VI to Players | partnership_customer | consumer_content | p_relevant=0.07 (student) |
| nvidia | Jensen Huang Admitted Sex With More Foreign Women, Prompting Concerns | leadership_org | other_not_relevant | p_relevant=0.10 (student) |
| microsoft | Customer guidance for the out-of-band IIS security update CVE-2026-105519 | product_business | other_not_relevant | p_relevant=0.00 (student) |
| microsoft | OpenType moves to Unicode Consortium - how Microsoft, Adobe, and Apple shaped it | product_business | stale_rehash | p_relevant=0.01 (student) |
| nvidia | Jensen Huang's plan to stop Nvidia chip diversion | legal_regulatory | opinion_no_news | p_relevant=0.15 (student) |
| cloudflare | Cloudflare says the world doesn't have enough CPUs to run agents, so it wants to | product_business | opinion_no_news | p_relevant=0.07 (student) |
| microsoft | Windows 11 dropping Legacy BIOS boot code, ending unsupported PC bypasses | product_business | consumer_content | p_relevant=0.00 (student) |

**Worst false positives**

| company | title | gold | predicted | rationale |
|---|---|---|---|---|
| tesla | Tesla caught running janky Cybercab test with dolls on milk crates | opinion_no_news | legal_regulatory | p_relevant=0.41 (student) |
| cloudflare | A year in milliseconds: 2026 Radar Year in Review | stale_rehash | product_business | p_relevant=0.31 (student) |
| microsoft | Microsoft rewrote Xbox app in Rust, 60% faster startup and 70% less memory | consumer_content | product_business | p_relevant=0.59 (student) |
| nvidia | All you need for AI robot controller is Nvidia Jetson | passing_mention | product_business | p_relevant=0.55 (student) |
| nvidia | China says Donald Trump and Xi Jinping agreed to "cooperate" on chips | passing_mention | partnership_customer | p_relevant=0.87 (student) |
| byd | BYD takes Nürburgring production EV record back from Porsche in 6:50 | consumer_content | operations_supply | p_relevant=0.32 (student) |
| oracle | It looks like Oracle VirtualBox is dead and abandoned | opinion_no_news | product_business | p_relevant=0.32 (student) |
| tsmc | SMIC says China trails TSMC by 5 to 6 years due to equipment export controls | passing_mention | operations_supply | p_relevant=0.21 (student) |

### qwen-lora

13 false positives, 24 false negatives (0 of them fail-closed: no valid judgment). 0 call(s) without a valid judgment in all, scored as not relevant.

**By gold category**

| key | FP | FN |
|---|---|---|
| consumer_content | 1 | 0 |
| leadership_org | 0 | 1 |
| legal_regulatory | 0 | 3 |
| market_commentary | 2 | 0 |
| operations_supply | 0 | 2 |
| opinion_no_news | 6 | 0 |
| other_not_relevant | 1 | 0 |
| passing_mention | 2 | 0 |
| product_business | 0 | 18 |
| stale_rehash | 1 | 0 |

**By source**

| key | FP | FN |
|---|---|---|
| hn | 4 | 21 |
| rss | 9 | 3 |

**By has-description**

| key | FP | FN |
|---|---|---|
| no | 4 | 21 |
| yes | 9 | 3 |

**By company**

| key | FP | FN |
|---|---|---|
| amd | 1 | 0 |
| byd | 1 | 0 |
| cloudflare | 0 | 6 |
| intel | 1 | 0 |
| lucid | 0 | 1 |
| micron | 1 | 1 |
| microsoft | 0 | 7 |
| nvidia | 6 | 4 |
| oracle | 1 | 4 |
| tesla | 2 | 1 |

**Worst false negatives**

| company | title | gold | predicted | rationale |
|---|---|---|---|---|
| nvidia | Free vibe coded project brings GPU enhancement and 10x frame generation to movies and videos on PC | product_business | passing_mention | p_relevant=0.01 (student) |
| nvidia | Jensen Huang Admitted Sex With More Foreign Women, Prompting Concerns | leadership_org | other_not_relevant | p_relevant=0.02 (student) |
| microsoft | Customer guidance for the out-of-band IIS security update CVE-2026-105519 | product_business | other_not_relevant | p_relevant=0.10 (student) |
| oracle | 24-year-old Oracle24Shell database flaw lets remote hackers run commands | product_business | other_not_relevant | p_relevant=0.11 (student) |
| microsoft | Microsoft's new MAI Code 2.1 matches GPT-6.2 Astra's performance | product_business | opinion_no_news | p_relevant=0.46 (student) |
| microsoft | Microsoft 'NemesIIS' Vulnerability Exploited Within Hours of Disclosure | operations_supply | other_not_relevant | p_relevant=0.58 (student) |
| microsoft | OpenType moves to Unicode Consortium - how Microsoft, Adobe, and Apple shaped it | product_business | stale_rehash | p_relevant=0.04 (student) |
| oracle | Oracle24Shell by Xint | product_business | other_not_relevant | p_relevant=0.15 (student) |

**Worst false positives**

| company | title | gold | predicted | rationale |
|---|---|---|---|---|
| tesla | Tesla caught running janky Cybercab test with dolls on milk crates | opinion_no_news | legal_regulatory | p_relevant=0.73 (student) |
| nvidia | China says Donald Trump and Xi Jinping agreed to "cooperate" on chips | passing_mention | legal_regulatory | p_relevant=0.80 (student) |
| byd | BYD takes Nürburgring production EV record back from Porsche in 6:50 | consumer_content | product_business | p_relevant=0.73 (student) |
| oracle | It looks like Oracle VirtualBox is dead and abandoned | opinion_no_news | product_business | p_relevant=0.70 (student) |
| nvidia | Government involvement in picking CEOs meets overwhelming opposition, CNBC survey finds | passing_mention | legal_regulatory | p_relevant=0.71 (student) |
| tesla | Tesla spent 2026 quietly quitting the car business | opinion_no_news | product_business | p_relevant=0.76 (student) |
| nvidia | Nvidia may not be restarting RTX 3070 Ti production after all | opinion_no_news | operations_supply | p_relevant=0.98 (student) |
| intel | Leaked Intel Nova Lake ‘die shot’ shows off massive 144 MB game-boosting L3 cache | opinion_no_news | product_business | p_relevant=0.78 (student) |

### qwen-zeroshot

99 false positives, 28 false negatives (0 of them fail-closed: no valid judgment). 0 call(s) without a valid judgment in all, scored as not relevant.

**By gold category**

| key | FP | FN |
|---|---|---|
| consumer_content | 14 | 0 |
| leadership_org | 0 | 4 |
| legal_regulatory | 0 | 10 |
| market_commentary | 5 | 0 |
| operations_supply | 0 | 2 |
| opinion_no_news | 11 | 0 |
| other_not_relevant | 32 | 0 |
| passing_mention | 23 | 0 |
| product_business | 0 | 11 |
| stale_rehash | 1 | 0 |
| strategy_ma | 0 | 1 |
| wrong_entity | 13 | 0 |

**By source**

| key | FP | FN |
|---|---|---|
| hn | 62 | 23 |
| rss | 37 | 5 |

**By has-description**

| key | FP | FN |
|---|---|---|
| no | 62 | 23 |
| yes | 37 | 5 |

**By company**

| key | FP | FN |
|---|---|---|
| amazon | 6 | 3 |
| amd | 13 | 0 |
| arm | 8 | 0 |
| asml | 3 | 0 |
| byd | 7 | 0 |
| cloudflare | 1 | 6 |
| intel | 18 | 0 |
| lucid | 1 | 1 |
| micron | 10 | 0 |
| microsoft | 7 | 5 |
| nvidia | 10 | 4 |
| oracle | 0 | 4 |
| rivian | 1 | 0 |
| snowflake | 3 | 0 |
| tesla | 5 | 5 |
| tsmc | 6 | 0 |

**Worst false negatives**

| company | title | gold | predicted | rationale |
|---|---|---|---|---|
| tesla | Tesla loses California robotaxi secrecy fight, but the rules don’t even apply to it yet | legal_regulatory | market_commentary | p_relevant=0.74 (student) |
| cloudflare | Clef 2 | product_business | market_commentary | p_relevant=0.11 (student) |
| nvidia | Jensen Huang Admitted Sex With More Foreign Women, Prompting Concerns | leadership_org | market_commentary | p_relevant=0.11 (student) |
| microsoft | Yup, it's DNS. Azure DNS experiencing issues | operations_supply | market_commentary | p_relevant=0.47 (student) |
| oracle | Ellison blames hospital differences as lawmakers grill Oracle | legal_regulatory | market_commentary | p_relevant=0.43 (student) |
| oracle | 24-year-old Oracle24Shell database flaw lets remote hackers run commands | product_business | market_commentary | p_relevant=0.71 (student) |
| nvidia | New York’s Attorney General Opens Investigation Into Nvidia | legal_regulatory | market_commentary | p_relevant=0.62 (student) |
| amazon | NYC Is Poised to Pass a Major Win for Amazon Workers | legal_regulatory | market_commentary | p_relevant=0.75 (student) |

**Worst false positives**

| company | title | gold | predicted | rationale |
|---|---|---|---|---|
| microsoft | Show HN: Lightweight glTF Exports of Microsoft's Rocketbox Avatars for Three.js | passing_mention | financial_results | p_relevant=0.91 (student) |
| intel | Qwen 4 lowers the barrier for local AI by offloading 20B params to SSD or RAM | other_not_relevant | financial_results | p_relevant=0.94 (student) |
| micron | The Microverdi Is Europe’s Tiny (And Cheap) Answer To The Slate Truck | market_commentary | financial_results | p_relevant=0.96 (student) |
| micron | Using ESP32 and MicroPython for low-cost industrial sensor prototyping | wrong_entity | financial_results | p_relevant=0.92 (student) |
| nvidia | Open-IOV Broke Nvidia's Enterprise VGPU Paywall with Stock Drivers | passing_mention | financial_results | p_relevant=0.95 (student) |
| microsoft | Owning the learning loop: Continuous improvement down to the weights | opinion_no_news | financial_results | p_relevant=0.85 (student) |
| amazon | New DeepSeek Flash beats Sonnet 5.5 and GPT-6 Astra on our coding benchmark | other_not_relevant | financial_results | p_relevant=0.81 (student) |
| intel | Artificial Intelligence in Editing (2025) | other_not_relevant | financial_results | p_relevant=0.82 (student) |

### tfidf-lr

25 false positives, 20 false negatives (0 of them fail-closed: no valid judgment). 0 call(s) without a valid judgment in all, scored as not relevant.

**By gold category**

| key | FP | FN |
|---|---|---|
| consumer_content | 9 | 0 |
| legal_regulatory | 0 | 5 |
| market_commentary | 2 | 0 |
| operations_supply | 0 | 1 |
| opinion_no_news | 9 | 0 |
| other_not_relevant | 1 | 0 |
| passing_mention | 2 | 0 |
| product_business | 0 | 13 |
| stale_rehash | 2 | 0 |
| strategy_ma | 0 | 1 |

**By source**

| key | FP | FN |
|---|---|---|
| hn | 13 | 17 |
| rss | 12 | 3 |

**By has-description**

| key | FP | FN |
|---|---|---|
| no | 13 | 17 |
| yes | 12 | 3 |

**By company**

| key | FP | FN |
|---|---|---|
| amazon | 0 | 3 |
| byd | 3 | 0 |
| cloudflare | 5 | 2 |
| intel | 1 | 0 |
| micron | 1 | 1 |
| microsoft | 4 | 5 |
| nvidia | 5 | 2 |
| oracle | 0 | 4 |
| rivian | 1 | 0 |
| tesla | 5 | 3 |

**Worst false negatives**

| company | title | gold | predicted | rationale |
|---|---|---|---|---|
| nvidia | Free vibe coded project brings GPU enhancement and 10x frame generation to movies and videos on PC | product_business | passing_mention | p_relevant=0.18 (student) |
| tesla | Introducing Powercore \| Tesla Megapack | product_business | consumer_content | p_relevant=0.20 (student) |
| microsoft | Customer guidance for the out-of-band IIS security update CVE-2026-105519 | product_business | other_not_relevant | p_relevant=0.01 (student) |
| oracle | 24-year-old Oracle24Shell database flaw lets remote hackers run commands | product_business | other_not_relevant | p_relevant=0.05 (student) |
| microsoft | Classic Outlook just won: Microsoft extends support by 6 years | product_business | passing_mention | p_relevant=0.11 (student) |
| amazon | NYC Is Poised to Pass a Major Win for Amazon Workers | legal_regulatory | passing_mention | p_relevant=0.26 (student) |
| microsoft | OpenType moves to Unicode Consortium - how Microsoft, Adobe, and Apple shaped it | product_business | opinion_no_news | p_relevant=0.21 (student) |
| oracle | Oracle24Shell by Xint | product_business | other_not_relevant | p_relevant=0.00 (student) |

**Worst false positives**

| company | title | gold | predicted | rationale |
|---|---|---|---|---|
| tesla | Tesla caught running janky Cybercab test with dolls on milk crates | opinion_no_news | product_business | p_relevant=0.77 (student) |
| cloudflare | A year in milliseconds: 2026 Radar Year in Review | stale_rehash | product_business | p_relevant=0.53 (student) |
| microsoft | Microsoft rewrote Xbox app in Rust, 60% faster startup and 70% less memory | consumer_content | product_business | p_relevant=0.44 (student) |
| byd | BYD takes Nürburgring production EV record back from Porsche in 6:50 | consumer_content | operations_supply | p_relevant=0.52 (student) |
| nvidia | Nvidia Shield 2 running Android 16 with 4GB of RAM leaked in open-source YouTube code | consumer_content | product_business | p_relevant=0.77 (student) |
| tesla | Tesla spent 2026 quietly quitting the car business | opinion_no_news | product_business | p_relevant=0.66 (student) |
| nvidia | Nvidia may not be restarting RTX 3070 Ti production after all | opinion_no_news | product_business | p_relevant=0.80 (student) |
| microsoft | Microsoft: Users may need to reinstall Windows to fix update failures | consumer_content | operations_supply | p_relevant=0.46 (student) |

### teacher-opus

3 false positives, 10 false negatives (0 of them fail-closed: no valid judgment). 0 call(s) without a valid judgment in all, scored as not relevant.

**By gold category**

| key | FP | FN |
|---|---|---|
| legal_regulatory | 0 | 1 |
| opinion_no_news | 2 | 0 |
| other_not_relevant | 1 | 0 |
| product_business | 0 | 9 |

**By source**

| key | FP | FN |
|---|---|---|
| hn | 1 | 6 |
| rss | 2 | 4 |

**By has-description**

| key | FP | FN |
|---|---|---|
| no | 1 | 6 |
| yes | 2 | 4 |

**By company**

| key | FP | FN |
|---|---|---|
| cloudflare | 1 | 3 |
| lucid | 0 | 1 |
| microsoft | 0 | 2 |
| nvidia | 1 | 2 |
| rivian | 0 | 1 |
| tesla | 1 | 1 |

**Worst false negatives**

| company | title | gold | predicted | rationale |
|---|---|---|---|---|
| nvidia | Free vibe coded project brings GPU enhancement and 10x frame generation to movies and videos on PC | product_business | passing_mention | Subject is a third-party video utility; Nvidia SDK mentioned only as a component, not the principal subject. |
| cloudflare | Clef 2 | product_business | other_not_relevant | Title-only, ambiguous: 'Clef 2' developer doc gives no identifiable Cloudflare development. |
| microsoft | Customer guidance for the out-of-band IIS security update CVE-2026-105519 | product_business | other_not_relevant | Routine Microsoft IIS security patch guidance; no business-moving development, fails event test. |
| nvidia | Chip stocks rally ahead of Lutnick's Nvidia grilling | legal_regulatory | market_commentary | Chip stock rally ahead of hearing; no new Nvidia event yet, stock move only. |
| rivian | Rivian’s Point-to-Point autonomy is shockingly close to Tesla FSD | product_business | consumer_content | Hands-on review of Rivian's Point-to-Point driver assist versus Tesla FSD; consumer software review per edge rule. |
| microsoft | OpenType moves to Unicode Consortium - how Microsoft, Adobe, and Apple shaped it | product_business | passing_mention | OpenType governance move and history; Microsoft is one of three companies listed, not the principal subject. |
| cloudflare | Open-sourcing Infire: Lessons from building an inference engine in Rust | product_business | opinion_no_news | Engineering blog sharing lessons building inference engine; explainer without business-moving fact. |
| lucid | First Drive: Lucid’s 1070hp Gravity GT-S is a gorgeous supercar family hauler | product_business | consumer_content | First-drive review of a consumer vehicle is consumer_content, no business event signaled. |

**Worst false positives**

| company | title | gold | predicted | rationale |
|---|---|---|---|---|
| tesla | Tesla caught running janky Cybercab test with dolls on milk crates | opinion_no_news | product_business | New reported fact on Tesla Cybercab testing practices; product development of robotaxi, title ambiguous. |
| nvidia | Lutnick testifies on Megaspeed delay as senators ask, ‘Who knew what and when?’ | opinion_no_news | legal_regulatory | Senate hearing on the Nvidia scandal and Megaspeed blacklisting delay; regulatory scrutiny tied to Nvidia. |
| cloudflare | Cloudflare Clef 2 | other_not_relevant | product_business | Title-only, ambiguous: likely Cloudflare model release on Hugging Face; product launch. |
