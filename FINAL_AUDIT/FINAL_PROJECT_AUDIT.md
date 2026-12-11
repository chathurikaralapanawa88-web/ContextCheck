# Final Scientific and Technical Audit

Project: **ContextCheck — Evidence-Aware Image-Caption Mismatch Triage**  
Author: Chathurika Ralapanawa  
Course: CSC-761-DT1 — Advanced Artificial Intelligence  
Audit checkpoint: 2026-12-06

## Executive decision

**Submission readiness: NOT READY FOR SUBMISSION.**

No critical scientific or technical defect was found. The measured experiment,
saved predictions, frozen model, validation-only threshold selection and
recalculated metrics are internally consistent. The gate is blocked by missing
Assignment 4 deliverables:

1. no final single PDF report;
2. no final presentation deck or recorded 10–12 minute presentation;
3. no architecture/pipeline diagram in the report draft; and
4. no clean submission repository package.

Minor issues found during the audit were corrected without changing scientific
settings or outputs: one recall narrative typo and three figure-layout defects.

## 1. Audit scope and restrictions

The audit reused the existing environment, local data, frozen model, saved
predictions and Phase 2 artifacts. It did not install dependencies, redownload
data, retrain any model or rerun the end-to-end experiment. Direct validations
were performed from annotations, restricted embedding loads, saved scores,
canonical JSON, the saved frozen model and figure source data.

Actual key command:

```powershell
.\.venv\Scripts\python.exe -m pytest -q -W ignore
```

Result: **63 passed in 20.24 s**.

Independent Python audit commands were run from the project root with the
existing `.venv` interpreter. Their outputs are preserved in
`FINAL_AUDIT/_independent_metrics.json`,
`_independent_data.json`, `_score_reproduction.json`,
`_threshold_bootstrap_check.json`, `_calibration_reproduction.json` and
`_reproducibility_check.json`.

## 2. Requirements and professor feedback

The Assignment 4 marking split is 50 marks written report, 30 marks code
repository and 20 marks presentation. The complete trace is in
`REQUIREMENTS_TRACEABILITY.md`.

The prior “limited comparison” feedback is adequately addressed at the research
level:

- a no-abstention forced classifier is compared directly with selective
  prediction;
- validation 5% and 10% risk operating points, risk–coverage curves, AURC and
  human-review workload are reported;
- Geifman & El-Yaniv (2017), SelectiveNet (2019) and Traub et al. (2024) are
  discussed in the literature review.

**SelectiveNet was not implemented.** The implementation is an independently
specified post-hoc asymmetric-threshold system. Any final report statement must
retain this distinction.

## 3. Dataset and provenance findings

Direct JSON inspection independently confirmed:

| Split | Rows | Pair groups | Original | Mismatch |
|---|---:|---:|---:|---:|
| Train | 71,072 | 35,536 | 35,536 | 35,536 |
| Validation | 7,024 | 3,512 | 3,512 | 3,512 |
| Test | 7,264 | 3,632 | 3,632 | 3,632 |
| Total | 85,360 | 42,680 | 42,680 | 42,680 |

Other data checks:

- duplicate annotation rows: 0 in every split;
- malformed original/mismatch pair groups: 0;
- cross-split caption-ID overlap: 0;
- cross-split image-ID overlap: 0;
- missing text/image joins: 0;
- every one of the six embedding files contains 512-D float32 vectors;
- invalid key/value, non-finite and zero-vector counts: 0;
- all six SHA-256 values match the pinned metadata values.

Image reuse within splits is not absent. The number of extra rows beyond unique
image IDs is 11,196 in train, 1,081 in validation and 1,117 in test. Pair
grouping preserves the original/mismatch pair and prevents rows within a
caption ID from separating, but the bootstrap does not cluster distinct
caption IDs that share an image. Its intervals are caption-pair-aware but may
understate dependence if shared images induce correlated errors. This must be
stated as a limitation.

`similarity_score` is a direct label proxy: all 42,680 original scores are 1;
all 42,680 mismatch scores are below 1 (maximum 0.8999908). It is excluded from
model inputs, as are identifiers, labels and `source_dataset`.

## 4. Source code and algorithm findings

The production modules implement the documented mathematics correctly:

- cosine and L2 normalization are correct;
- mismatch score is \((1-\cos)/2\), higher for mismatch;
- interaction features are `[|u-v|, u*v, cosine]` with 1025 dimensions;
- StandardScaler is in the fitted pipeline, so CV folds and final training use
  train/fold-only scaling;
- GroupKFold groups caption pair IDs;
- \(C\) selection minimizes pooled OOF log loss and ties favor smaller \(C\);
- Platt regression is fitted only to OOF training logits;
- Platt is adopted only when validation Brier and ECE both improve;
- forced thresholds maximize validation balanced accuracy;
- asymmetric threshold search respects score ties and maximizes validation
  coverage under risk constraints;
- ACCEPT uses `< lower`, FLAG uses `> upper`, and both boundary equalities
  abstain;
- zero coverage returns undefined ratios as `None`;
- test loading occurs after the frozen config exists and its hash is recorded.

Saved validation/test scores were independently reproduced from the frozen
model and embeddings with maximum absolute differences:

- cosine: \(5.55\times10^{-17}\);
- logistic regression: \(2.22\times10^{-16}\).

No hardcoded published result, indexing defect, positive-class inversion or
confirmed train/validation/test contamination was found.

## 5. Independent result verification

`RESULTS_VERIFICATION.csv` contains 314 comparisons. **All 314 pass** at an
absolute tolerance of \(10^{-10}\), with zero coverage handled as a verified
undefined ratio rather than a numerical failure.

### Authoritative test results

| Method | Accuracy | Precision | Recall | F1 | Specificity | ROC-AUC | AP |
|---|---:|---:|---:|---:|---:|---:|---:|
| Cosine | 0.6522577093 | 0.6240466577 | 0.7659691630 | 0.6877626700 | 0.5385462555 | 0.7196802256 | 0.7142629743 |
| Logistic | 0.6800660793 | 0.6583535109 | **0.7486233480** | 0.7005926308 | 0.6115088106 | 0.7528027300 | 0.7550926031 |

Test confusion matrices are:

- cosine: TN=1956, FP=1676, FN=850, TP=2782;
- logistic: TN=2221, FP=1411, FN=913, TP=2719.

The recall discrepancy is resolved: the authoritative value is
**0.7486233480176211**, exactly \(2719/(2719+913)\). The earlier narrative
0.748568 was a documentation error and has been corrected in
`REPORT_EVIDENCE.md`.

### Selective prediction

| Method/target | Test coverage | Test risk | Workload | ACCEPT/FLAG/ABSTAIN |
|---|---:|---:|---:|---|
| Cosine 5% | 1.32% | 9.38% | 99.53% | 34/62/7168 |
| Logistic 5% | 4.86% | 5.95% | 99.46% | 39/314/6911 |
| Cosine 10% | 5.08% | 7.59% | 97.44% | 186/183/6895 |
| Logistic 10% | 14.65% | 9.21% | 94.09% | 429/635/6200 |

Thus:

- both 5% validation-risk operating points exceed 5% on test;
- both 10% operating points meet 10% on test;
- test 10% risks are observations, not guarantees;
- LR coverage is 2.88347 times cosine coverage, but not at equal observed risk;
- LR 10% automatic acceptance is only 5.90584%;
- flagged cases still require review, so coverage and workload are distinct.

The exhaustive validation search independently confirmed the actual forced
thresholds and all four 5%/10% threshold pairs maximize validation coverage
subject to their targets.

### Calibration

| Split | Raw Brier / ECE | Platt Brier / ECE |
|---|---|---|
| Validation | 0.2044167651 / 0.0206292893 | 0.2043751554 / 0.0196763535 |
| Test | 0.2014711003 / 0.0220547822 | 0.2015686024 / 0.0217619193 |

Platt was correctly adopted from validation. Test ECE improved, but test Brier
worsened slightly. The documentation must not call this a uniformly better
calibration result.

### Bootstrap

The independent 1000-resample bootstrap, grouped by caption ID and using the
same seed 761, matched the canonical means and percentile intervals with a
maximum difference of \(1.11\times10^{-16}\). The paired LR-minus-baseline
ROC-AUC interval is [0.027115, 0.038820]; AUC, AP, accuracy and F1 improvements
are supported. The paired 10% selective-risk interval crosses zero, so LR must
not be described as definitively lower-risk at that point.

## 6. Reproducibility and experiment integrity

- Seed: 761.
- Python 3.12.16.
- scikit-learn 1.5.2, NumPy 2.1.3, pandas 2.2.3, SciPy 1.14.1,
  Matplotlib 3.9.2, joblib 1.6.0, pytest 8.3.3.
- Selected \(C=0.01\); final fit converged in 26 iterations.
- Training including CV: 85.7608 s.
- Test evaluation including bootstrap: 50.9011 s.
- Complete canonical pipeline: 223.7009 s.
- Recorded frozen-config hash matches the file:
  `d8d2760bc5c6098aed0e2d5efc818909ef867c6fdf0a918ee6ca49161aeef631`.

The event log proves `settings_frozen` preceded `test_loaded_after_freeze`.
The archived and canonical runs have identical scientific frozen settings and
test metrics after removing `frozen_at`. The second run changed figure layout
and verified reproducibility; only the timestamp/run hash changed.

Historical assignment notebooks had already accessed and reported the test
cosine AUC. Therefore the report must not say the test set was completely
unseen. The Phase 2 implementation nevertheless used no current or historical
test result to tune its model or thresholds.

## 7. Figure audit

Figures 1, 2, 4, 6, 7 and 9 were visually and numerically consistent. Confirmed
layout defects existed in:

- Figure 3: clipped confusion-matrix subtitles;
- Figure 5: overlapping low-coverage target labels; and
- Figure 8: overcrowded subgroup labels.

`contextcheck/figures.py` was corrected, and all nine figures were regenerated
from saved predictions/metrics only. Pre-correction versions of Figures 3, 5
and 8 are preserved in `FINAL_AUDIT/figure_backups/`. No model or scientific
value changed.

## 8. Final documents and references

The Markdown report draft, evidence package and README are numerically aligned
after the recall correction. `ContextCheck_Final_Report.pdf`,
`ContextCheck_Final_Report.docx` and
`ContextCheck_Presentation_Redesigned.pptx` do not exist in the workspace and
were not inspected.

Authoritative reference checks succeeded for:

- Luo et al. (ACL/EMNLP);
- Radford et al. (PMLR);
- Geifman & El-Yaniv (2017, NeurIPS);
- Geifman & El-Yaniv (2019, PMLR);
- Guo et al. (PMLR);
- Saito & Rehmsmeier (PLOS ONE);
- Traub et al. (NeurIPS 37/DOI).

Gneiting & Raftery (2007) DOI metadata is consistent with the draft, but direct
publisher access returned HTTP 403. Mark this reference **PARTIAL external
verification**, not fabricated.

## 9. Defect classification

### Critical: 0

No invalid model result, leakage or train/test contamination was found.

### Major

1. Final single-PDF report is missing.
2. Final presentation slides and recording are missing.
3. Mandatory pipeline/architecture diagram is missing from the report draft.
4. Clean submission repository/package has not yet been assembled.

### Minor — corrected

1. REPORT_EVIDENCE narrative recall 0.748568 corrected to 0.748623.
2. Confusion-matrix title clipping corrected.
3. Workload-label overlap corrected.
4. Subgroup-label crowding corrected.

### Scientific limitations requiring explicit disclosure

- within-split reused-image dependence is not included in bootstrap grouping;
- 5% test risk constraints fail for both models;
- LR improves most metrics but reduces recall;
- Platt improves test ECE while worsening Brier;
- low coverage creates unstable subgroup operating-point risk.

## 10. Submission gate and next checkpoint

**Decision: NOT READY FOR SUBMISSION.**

Next checkpoint: clean repository packaging. Before that checkpoint:

1. insert a pipeline/architecture diagram in the report;
2. export and verify the final single PDF report;
3. create/locate the presentation deck;
4. record and time the 10–12 minute presentation;
5. resolve final formatting/page requirements;
6. exclude unconfirmed restricted data/model/prediction artifacts from public
   submission;
7. create the final submission repository and, only after approval, package it.
