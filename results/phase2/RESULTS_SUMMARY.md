# ContextCheck — Phase 2 Results Summary

Generated automatically from measured results. No value in this file was typed by hand.

## Provenance
- Repository `g-luo/news-clippings`, pinned revision `a2bbe9a8125f47a5c26338125c71e05be0266cf7`.
- All six embedding files matched the pinned size and SHA-256: **True**.
- The pinned hashes were supplied from an earlier verification against official artifact metadata; this session did not re-fetch metadata or re-download files.

## Data
- train: 71,072 rows, 35,536 caption pairs, 35,536 mismatch (falsified=True), 35,536 original.
- val: 7,024 rows, 3,512 caption pairs, 3,512 mismatch (falsified=True), 3,512 original.
- test: 7,264 rows, 3,632 caption pairs, 3,632 mismatch (falsified=True), 3,632 original.

## Models
- Seed: 761.
- Features: [512, 512, 1] = 1025 dimensions (`|u-v|`, `u*v`, cosine) from L2-normalized embeddings. No IDs, similarity_score or source_dataset.
- Logistic regression: selected C = 0.01, lbfgs, L2, converged = True (26 / 1000 iterations).
- Platt recalibration adopted: **True** (adopted only if validation Brier and ECE both improve).

### Prespecified C grid (pair-grouped CV on training data)
| C | OOF log-loss | OOF Brier | OOF accuracy @0.5 | All folds converged |
|---|---|---|---|---|
| 0.01 | 0.59710 | 0.20595 | 0.6730 | True |
| 0.1 | 0.59733 | 0.20604 | 0.6724 | True |
| 1.0 | 0.59735 | 0.20605 | 0.6724 | True |
| 10.0 | 0.59736 | 0.20605 | 0.6724 | True |

## Frozen thresholds
Selected on validation data only and frozen before the test split was loaded (frozen-config SHA-256 `d8d2760bc5c6098aed0e2d5efc818909ef867c6fdf0a918ee6ca49161aeef631`).

- CLIP cosine baseline: forced threshold 0.347208 (maximize validation balanced accuracy; predict mismatch when score >= threshold).
- Logistic regression: forced threshold 0.437721 (maximize validation balanced accuracy; predict mismatch when score >= threshold).

## Validation results (used for selection)

### Forced classification
| Method | Threshold | Accuracy | Precision | Recall | F1 | Specificity | ROC-AUC | Avg. precision | TN | FP | FN | TP |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| CLIP cosine baseline | 0.3472 | 0.6485 | 0.6216 | 0.7591 | 0.6835 | 0.5379 | 0.7128 | 0.7070 | 1889 | 1623 | 846 | 2666 |
| Logistic regression | 0.4377 | 0.6748 | 0.6543 | 0.7415 | 0.6951 | 0.6082 | 0.7445 | 0.7480 | 2136 | 1376 | 908 | 2604 |

### Selective prediction at prespecified targets
| Method | Target | Feasible on validation | Lower | Upper | ACCEPT | FLAG | ABSTAIN | Coverage | Selective risk | Abstention rate | Human-review workload | Accepted-case error | False accepts | False flags |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| CLIP cosine baseline | 5.00% | yes | 0.3028 | 0.4155 | 31 | 40 | 6953 | 1.01% | 4.23% | 98.99% | 99.56% | 3.23% | 1 | 2 |
| CLIP cosine baseline | 10.00% | yes | 0.3164 | 0.4031 | 162 | 171 | 6691 | 4.74% | 9.91% | 95.26% | 97.69% | 9.26% | 15 | 18 |
| Logistic regression | 5.00% | yes | 0.0980 | 0.8774 | 34 | 295 | 6695 | 4.68% | 4.86% | 95.32% | 99.52% | 2.94% | 1 | 15 |
| Logistic regression | 10.00% | yes | 0.1971 | 0.8195 | 404 | 616 | 6004 | 14.52% | 10.00% | 85.48% | 94.25% | 11.39% | 46 | 56 |

## Test results (single evaluation with frozen settings)

### Forced classification
| Method | Threshold | Accuracy | Precision | Recall | F1 | Specificity | ROC-AUC | Avg. precision | TN | FP | FN | TP |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| CLIP cosine baseline | 0.3472 | 0.6523 | 0.6240 | 0.7660 | 0.6878 | 0.5385 | 0.7197 | 0.7143 | 1956 | 1676 | 850 | 2782 |
| Logistic regression | 0.4377 | 0.6801 | 0.6584 | 0.7486 | 0.7006 | 0.6115 | 0.7528 | 0.7551 | 2221 | 1411 | 913 | 2719 |

### Selective prediction at prespecified targets
The 5% and 10% risks are validation constraints, not guaranteed test-set risk levels.
| Method | Target | Feasible on validation | Lower | Upper | ACCEPT | FLAG | ABSTAIN | Coverage | Selective risk | Abstention rate | Human-review workload | Accepted-case error | False accepts | False flags |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| CLIP cosine baseline | 5.00% | yes | 0.3028 | 0.4155 | 34 | 62 | 7168 | 1.32% | 9.38% | 98.68% | 99.53% | 8.82% | 3 | 6 |
| CLIP cosine baseline | 10.00% | yes | 0.3164 | 0.4031 | 186 | 183 | 6895 | 5.08% | 7.59% | 94.92% | 97.44% | 8.06% | 15 | 13 |
| Logistic regression | 5.00% | yes | 0.0980 | 0.8774 | 39 | 314 | 6911 | 4.86% | 5.95% | 95.14% | 99.46% | 5.13% | 2 | 19 |
| Logistic regression | 10.00% | yes | 0.1971 | 0.8195 | 429 | 635 | 6200 | 14.65% | 9.21% | 85.35% | 94.09% | 9.09% | 39 | 59 |

### Confidence-ranked risk-coverage diagnostic (separate from asymmetric operating points)
| Method | Split | AURC | Error at full coverage |
|---|---|---|---|
| CLIP cosine baseline | validation | 0.25692 | 35.15% |
| Logistic regression | validation | 0.22143 | 32.52% |
| CLIP cosine baseline | test | 0.25000 | 34.77% |
| Logistic regression | test | 0.21416 | 31.99% |

### Logistic-regression probability quality
| Split | Variant | Brier | ECE (15 equal-width bins) |
|---|---|---|---|
| validation | raw | 0.20442 | 0.02063 |
| validation | Platt candidate | 0.20438 | 0.01968 |
| test | raw | 0.20147 | 0.02205 |
| test | Platt candidate | 0.20157 | 0.02176 |
Probabilities used for decisions: **platt_candidate**. Brier and ECE are reported as evidence; they do not by themselves prove calibration. The cosine baseline score is a ranking score, not a probability.

### Test subgroups by `source_dataset` (diagnostic only; global frozen thresholds)
| source_dataset | n | mismatch | original | Method | ROC-AUC | Accuracy | F1 | 5% target coverage | 5% target risk |
|---|---|---|---|---|---|---|---|---|---|
| 0 (semantics_clip_text_image) | 1816 | 908 | 908 | CLIP cosine baseline | 0.4763 | 0.5171 | 0.5652 | 0.06% | 100.00% |
| 0 (semantics_clip_text_image) | 1816 | 908 | 908 | Logistic regression | 0.5557 | 0.5529 | 0.5801 | 0.44% | 62.50% |
| 1 (semantics_clip_text_text) | 1816 | 908 | 908 | CLIP cosine baseline | 0.9029 | 0.8221 | 0.8355 | 0.44% | 12.50% |
| 1 (semantics_clip_text_text) | 1816 | 908 | 908 | Logistic regression | 0.9118 | 0.8260 | 0.8381 | 6.00% | 2.75% |
| 2 (scene_resnet_place) | 1816 | 908 | 908 | CLIP cosine baseline | 0.7624 | 0.6459 | 0.7118 | 1.43% | 11.54% |
| 2 (scene_resnet_place) | 1816 | 908 | 908 | Logistic regression | 0.7838 | 0.6916 | 0.7146 | 7.16% | 5.38% |
| 3 (person_sbert_text_text) | 1816 | 908 | 908 | CLIP cosine baseline | 0.6870 | 0.6239 | 0.6365 | 3.36% | 6.56% |
| 3 (person_sbert_text_text) | 1816 | 908 | 908 | Logistic regression | 0.7043 | 0.6498 | 0.6677 | 5.84% | 5.66% |

### Pair-grouped bootstrap on test (1000 resamples, seed 761; 95% percentile intervals)
| Metric | Cosine baseline | Logistic regression | LR − baseline |
|---|---|---|---|
| roc_auc | [0.7086, 0.7308] | [0.7421, 0.7634] | [0.0271, 0.0388] |
| average_precision | [0.7019, 0.7272] | [0.7422, 0.7669] | [0.0342, 0.0477] |
| accuracy | [0.6421, 0.6623] | [0.6700, 0.6905] | [0.0180, 0.0366] |
| f1 | [0.6786, 0.6977] | [0.6907, 0.7106] | [0.0036, 0.0212] |

## Runtime
- Logistic regression training incl. grouped CV: 85.8 s.
- Test evaluation incl. bootstrap: 50.9 s.
- Total pipeline: 223.7 s.

## Notes and limitations
- Historical assignment notebooks reported test cosine AUC. The current implementation uses no test result for tuning: all models, thresholds and the calibration decision were fixed on train/validation data first.
- Infeasible risk targets are reported as such (all cases abstain); no operating point is manufactured.
- Dataset-derived artifacts (predictions, models) are for local use and must not be redistributed without confirmed permission.
