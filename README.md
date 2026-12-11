# ContextCheck — Evidence-Aware Image-Caption Mismatch Triage

**Course:** CSC-761-DT1 — Advanced Artificial Intelligence  
**Author:** Chathurika Ralapanawa  
**Submission component:** Assignment 4 final-project code repository

ContextCheck is an evidence-aware triage system for NewsCLIPpings image-caption
pairs. It compares a CLIP cosine baseline with logistic regression over
1025-dimensional CLIP interaction features and supports ACCEPT, FLAG and
ABSTAIN decisions. The positive class is `falsified=True`; the system estimates
image-caption correspondence and does not independently verify factual truth.

## Verified implementation status

The final scientific and technical audit completed successfully:

- 314/314 independent result comparisons passed.
- 63/63 software tests passed.
- No critical scientific or technical defects were found.
- Saved model outputs, thresholds, calibration and confidence intervals were
  independently reproduced from frozen artifacts.
- The final report, presentation and recorded video are separate submission
  deliverables and are not included in or verified by this code repository.

See `FINAL_AUDIT/FINAL_PROJECT_AUDIT.md` and
`FINAL_AUDIT/AUDIT_SUMMARY.json`.

## Architecture and methodology

```text
Pinned checksum gate
        ↓
Restricted NumPy pickle loading + annotation joins
        ↓
L2 normalization → [|u-v|, u*v, cosine] = 1025 features
        ↓
CLIP cosine baseline       Logistic regression + StandardScaler
        └──────── validation-only thresholds and freeze ────────┘
                                  ↓
                     frozen official test evaluation
                                  ↓
        classification, calibration, selective prediction, subgroups,
        confidence intervals, figures and audit summaries
```

Core modules:

| Path | Purpose |
|---|---|
| `contextcheck/provenance.py` | Pinned embedding size/SHA-256 verification |
| `contextcheck/embeddings.py` | Restricted NumPy pickle deserialization |
| `contextcheck/data.py` | Memory-efficient image/text/annotation joins |
| `contextcheck/features.py` | Normalization, cosine and 1025-D interactions |
| `contextcheck/models.py` | Baseline, grouped-CV logistic regression and Platt scaling |
| `contextcheck/selective.py` | Asymmetric ACCEPT/FLAG/ABSTAIN thresholds |
| `contextcheck/evaluation.py` | Frozen evaluation, subgroups and paired bootstrap |
| `contextcheck/experiment.py` | Freeze-before-test orchestration |
| `contextcheck/figures.py` | Nine report-ready PNG/PDF figures |

## Repository structure

```text
.
├── artifacts/                 Pinned embedding checksum manifest
├── contextcheck/              Complete Python package
├── docs/                      Dataset preparation and reproduction notes
├── FINAL_AUDIT/               Scientific/technical audit evidence
├── reports/                   Phase 1 aggregate data-validation report
├── results/phase2/            Aggregate metrics, frozen config and figures
├── scripts/                   Provenance, validation and experiment entry points
├── tests/                     Existing unit and pipeline tests
├── pyproject.toml
├── requirements.txt
└── requirements.lock.txt
```

Raw datasets, downloaded embedding binaries, the trained joblib model and
per-example predictions are intentionally excluded from this redistribution
copy. They can be acquired or reproduced as described below.

## Python and dependencies

Use Python 3.12 (`>=3.12,<3.13`). The audited run used Python 3.12.16 with:

- NumPy 2.1.3
- pandas 2.2.3
- SciPy 1.14.1
- scikit-learn 1.5.2
- Matplotlib 3.9.2
- pytest 8.3.3
- joblib 1.6.0

Direct dependencies are in `requirements.txt`; the fully resolved environment
is in `requirements.lock.txt`.

## Installation

From the repository root in Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install --upgrade pip
.\.venv\Scripts\python -m pip install -r requirements.lock.txt
```

Do not install packages into a system Python environment.

## Dataset and embedding acquisition

This package does not redistribute NewsCLIPpings data, VisualNews media or
CLIP embedding pickles. Obtain NewsCLIPpings annotations and precomputed
embeddings under the source terms:

- Dataset: https://huggingface.co/datasets/g-luo/news-clippings
- Upstream implementation: https://github.com/g-luo/news_clippings

Place files exactly as follows:

```text
Assignment3_Data\merged_balanced\
  train.json
  val.json
  test.json

news_clippings\embeddings\
  clip_image_embeddings\clip_image_embeddings_train.pkl
  clip_image_embeddings\clip_image_embeddings_val.pkl
  clip_image_embeddings\clip_image_embeddings_test.pkl
  clip_text_embeddings\clip_text_embeddings_train.pkl
  clip_text_embeddings\clip_text_embeddings_val.pkl
  clip_text_embeddings\clip_text_embeddings_test.pkl
```

The required embedding source is `g-luo/news-clippings`, revision
`a2bbe9a8125f47a5c26338125c71e05be0266cf7`. See
`docs/DATASET_PREPARATION.md` before loading data.

## Checksum and data verification

First verify the six embedding files without deserializing them:

```powershell
.\.venv\Scripts\python -m scripts.verify_provenance
```

Then verify annotations, joins, dimensions and vector validity:

```powershell
.\.venv\Scripts\python -m scripts.validate_data
```

The scripts refuse to deserialize embeddings if provenance verification fails.
Never replace the restricted loader with ordinary `pickle.load`.

## Model training and full reproduction

After acquiring the three annotation files and six embedding pickles:

```powershell
.\.venv\Scripts\python -m scripts.run_experiment
```

The default output directory is `results\phase2`. An existing nonempty
`results\phase2` is archived before a new run. The pipeline:

1. verifies provenance;
2. loads train and validation only;
3. fits pair-grouped three-fold CV and selects \(C\);
4. fits StandardScaler and logistic regression;
5. fits Platt scaling on out-of-fold training logits;
6. uses validation to decide calibration and select forced/asymmetric
   thresholds;
7. writes and hashes the frozen configuration;
8. loads and evaluates test exactly once with frozen settings;
9. saves model/predictions locally and writes aggregate metrics and figures.

Model and prediction outputs created by a local run must not be redistributed
without confirmed permission. For full reproduction details, see
`docs/MODEL_REPRODUCTION.md`.

## Unit tests

```powershell
.\.venv\Scripts\python -m pytest -q
```

The audited package result is **63 passed**.

## Verified measured results

Test forced-classification results:

| Model | Accuracy | Precision | Recall | F1 | Specificity | ROC-AUC | AP |
|---|---:|---:|---:|---:|---:|---:|---:|
| CLIP cosine | 0.6523 | 0.6240 | 0.7660 | 0.6878 | 0.5385 | 0.7197 | 0.7143 |
| Logistic regression | 0.6801 | 0.6584 | 0.7486 | 0.7006 | 0.6115 | 0.7528 | 0.7551 |

Logistic regression improves most classification metrics but lowers recall.

At the validation-selected 10% risk target:

| Model | Test coverage | Test selective risk | Human-review workload |
|---|---:|---:|---:|
| Cosine | 5.08% | 7.59% | 97.44% |
| Logistic | 14.65% | 9.21% | 94.09% |

The coverage increase is not an equal-observed-risk comparison. Both 5%
validation-risk operating points exceed 5% on test. Logistic regression
automatically ACCEPTS only 5.91% at its 10% target; FLAGGED cases still require
human review. Validation-selected targets are not guaranteed test risk bounds.

The included aggregate artifacts are under `results\phase2\`; all nine
PNG/PDF figures are under `results\phase2\figures\`.

## Scientific limitations

- The benchmark is balanced by construction and does not represent real-world
  mismatch prevalence.
- `falsified` describes synthetic pair construction, not factual ground truth.
- Image IDs are reused within each official split; caption-pair grouping
  controls one dependence structure but not every shared-image effect.
- Logistic regression reduces recall despite improving most other metrics.
- Both 5% selective targets miss their target on test.
- Human-review workload remains above 94% at the 10% operating points.
- Platt scaling improved test ECE but slightly worsened test Brier score.
- The source-0, CLIP-constructed subgroup is much harder than other groups.
- Historical exploratory notebooks had already observed test cosine AUC; the
  frozen experiment did not use historical or current test results for tuning.

## Licensing and redistribution

The code and included aggregate summaries are provided for the course
submission. Dataset, embeddings and VisualNews rights remain governed by their
upstream licenses and access conditions. Permission to redistribute the trained
model and per-example predictions is unconfirmed, so they are excluded.

Do not publish or resubmit raw datasets, embedding pickles, models or
per-example predictions without explicit authorization.
