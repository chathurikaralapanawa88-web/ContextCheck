# Assignment 4 Requirements Traceability Matrix

Audit date: 2026-12-06  
Status vocabulary: **PASS** = independently verified; **FAIL** = confirmed
defect; **PARTIAL** = evidence or deliverable is incomplete; **NOT VERIFIED** =
required evidence is unavailable.

## 1. Assignment 4 deliverables

| ID | Original requirement | Source document | Implementation location | Supporting evidence | Verification result | Remaining gap |
|---|---|---|---|---|---|---|
| A4-01 | Final written report is worth 50 marks. | Assignment 4 requirements supplied in audit brief | `documentation/FINAL_REPORT_DRAFT.md` | Sections 1–23 contain the requested scientific narrative | PARTIAL | No `ContextCheck_Final_Report.pdf` or `.docx`; final single-PDF conversion remains outstanding. |
| A4-02 | Report must be one PDF containing title and author. | Assignment 4 requirements supplied in audit brief | Report draft title block | Author and course appear at the top of the draft | PARTIAL | Required single PDF is unavailable. |
| A4-03 | Report must include background, problem, motivation and literature review. | Assignment 4 requirements supplied in audit brief | Draft §§1–4 | Content and verified references present | PASS for content; NOT SUBMITTED | Format/export remains. |
| A4-04 | Report must include dataset, preparation and provenance. | Assignment 4 requirements supplied in audit brief | Draft §§5–7 | Counts, joins, checksums, pickle safety, leakage | PASS | None identified. |
| A4-05 | Report must include methodology, algorithms, models, pipeline and architecture. | Assignment 4 requirements supplied in audit brief | Draft §§8–10 | Mathematical methodology and textual architecture are present | PARTIAL | A visual pipeline/architecture diagram is missing. |
| A4-06 | Report must include evaluation metrics and experimental results with tables and graphs. | Assignment 4 requirements supplied in audit brief | Draft §§9, 11–17, 23; `results/phase2/figures/` | Nine PNG/PDF pairs and metric tables | PASS for evidence | Figures must be inserted into final PDF at required layout. |
| A4-07 | Report must include discussion, limitations, future work and references. | Assignment 4 requirements supplied in audit brief | Draft §§18–22 and References | Measured caveats and verified citations | PASS for content | Final formatting remains. |
| A4-08 | Code repository is worth 30 marks. | Assignment 4 requirements supplied in audit brief | `contextcheck/`, `scripts/`, `tests/`, README, requirements files | Modular code; 63 tests pass | PARTIAL | Clean submission repository has not been packaged; workspace also contains unrelated/previous files. |
| A4-09 | Repository must contain clean modular code. | Assignment 4 requirements supplied in audit brief | `contextcheck/` (14 modules), `scripts/`, `tests/` | Source audit; diagnostics clean; tests pass | PASS at implementation level | Submission curation is a packaging task. |
| A4-10 | Repository must include README, installation, environment and dependencies. | Assignment 4 requirements supplied in audit brief | `README.md`, `pyproject.toml`, `requirements*.txt` | Windows/macOS setup, Python 3.12 and pinned dependencies | PASS | Distribution permission must still limit included artifacts. |
| A4-11 | Repository must include execution instructions. | Assignment 4 requirements supplied in audit brief | README “Run and test”; scripts under `scripts/` | Provenance, validation, tests and experiment commands | PASS | Do not rerun experiment merely for packaging. |
| A4-12 | Repository must separate source, model, data and results directories. | Assignment 4 requirements supplied in audit brief | `contextcheck/`, `Assignment3_Data/`, `results/phase2/models/`, `results/phase2/` | Distinct areas exist | PASS structurally; PARTIAL packaging | Decide exactly which restricted files can be submitted. |
| A4-13 | Presentation is worth 20 marks. | Assignment 4 requirements supplied in audit brief | Expected `ContextCheck_Presentation_Redesigned.pptx` and recording | Neither was found | NOT VERIFIED / MISSING | Create or locate slides and a recorded 10–12 minute presentation. |
| A4-14 | Presentation must cover problem, methodology, experiments, findings and limitations. | Assignment 4 requirements supplied in audit brief | No presentation file available | Report draft supplies source content only | PARTIAL | Build slides and recording from audited report content. |

## 2. Professor feedback

The preserved Assignment 1 feedback praised the uncertainty-aware review
workflow and the distinction between similarity and factual correctness, but
deducted 3 points for limited comparison with existing uncertainty-aware or
selective-prediction methods.

| ID | Original requirement/feedback | Source document | Implementation location | Supporting evidence | Verification result | Remaining gap |
|---|---|---|---|---|---|---|
| PF-01 | Compare uncertainty-aware workflow with a classifier without abstention. | `task.md`, `Assignment3_Report.md` | `forced_metrics` and selective evaluation in `contextcheck/metrics.py`, `selective.py`, `evaluation.py` | Validation/test forced and 5%/10% selective tables; Figures 3–6 and 9 | PASS | None. |
| PF-02 | Measure whether abstention reduces errors at useful coverage levels. | Same | `select_asymmetric_thresholds`; saved `validation_metrics.json` and `test_metrics.json` | Coverage, selective risk, abstention and workload independently recalculated; Figure 4 | PASS | 5% points have low coverage; this is a result, not a defect. |
| PF-03 | Compare with existing selective-prediction methods/research. | Same | Draft §4; evidence package §17; checklist | Geifman & El-Yaniv (2017), SelectiveNet (2019), Traub et al. (2024) discussed | PASS with caveat | SelectiveNet is discussed, not implemented. The draft must not imply otherwise. |
| PF-04 | Preserve distinction between similarity and factual correctness. | Same | Draft §§1, 2, 19; README limitations | Cosine score called a ranking score; no truth-verification claim | PASS | None. |

## 3. Dataset and leakage requirements

| ID | Requirement | Source | Implementation / evidence | Result | Gap |
|---|---|---|---|---|---|
| DS-01 | Verify 71,072 / 7,024 / 7,264 rows, 85,360 total. | Audit brief; Phase 1 report | Direct JSON audit; `reports/phase1_data_validation.json` | PASS: 71,072 / 7,024 / 7,264 | None. |
| DS-02 | Verify 42,680 caption-pair groups and 50/50 classes. | Audit brief | Direct annotation grouping | PASS | None. |
| DS-03 | Verify subgroup balance. | Assignment 3; audit brief | Direct source counts | PASS: each source has 17,768 train, 1,756 val, 1,816 test rows | None. |
| DS-04 | Verify duplicates and original/mismatch integrity. | Assignment 3; audit brief | Direct pandas audit | PASS: zero duplicate rows, zero malformed groups | None. |
| DS-05 | Verify split disjointness and image-overlap implications. | Audit brief | Direct ID-set intersections | PASS: zero cross-split caption or image overlap. Within-split reused-image row excess: 11,196 train, 1,081 val, 1,117 test. | Bootstrap is caption-pair grouped but does not cluster by shared image; document this limitation. |
| DS-06 | Verify embedding joins, shape, finite and nonzero values. | Audit brief | Restricted loading of all six files | PASS: all 512-D float32; missing/invalid/nonfinite/zero counts = 0 | None. |
| DS-07 | Verify pinned provenance. | Audit brief | Six direct hash results; provenance JSON | PASS | Official values originated from earlier metadata verification and were not refetched by this audit. |
| DS-08 | Exclude `similarity_score`, IDs, `source_dataset`, labels and derived metadata. | Professor/Assignment 3/audit brief | `features.py`, `leakage.py`, loader | PASS | `similarity_score` is direct label leakage and is never a feature. |
| DS-09 | Verify restricted pickle loading. | Phase 1 security requirement | `RestrictedNumpyUnpickler`; direct embedding audit | PASS | Never load joblib/pickle from untrusted sources. |

## 4. Algorithm and reproducibility requirements

| ID | Requirement | Implementation | Verification | Result | Gap |
|---|---|---|---|---|---|
| AL-01 | Correct cosine/L2/interaction feature math. | `features.py` | Saved scores reproduced from embeddings to ≤2.22e−16 | PASS | None. |
| AL-02 | 1,025-D representation. | `build_interaction_features` | Val and test shapes independently verified as n×1025 | PASS | None. |
| AL-03 | Train-only StandardScaler and LR fitting. | Pipeline in `models.py`; experiment order | Source inspection and frozen event log | PASS | CV values were not retrained during audit. |
| AL-04 | GroupKFold, C selection and convergence. | `models.py`; frozen summary | Code inspection; C=0.01; 26/1000 iterations; all folds converged | PASS from artifacts; CV not retrained | Independent CV rerun intentionally not performed. |
| AL-05 | OOF Platt scaling without test use. | `models.py`, `experiment.py` | OOF logits → Platt; direct raw/Platt Brier/ECE reproduction | PASS | Test Brier worsens slightly; report this. |
| AL-06 | Forced threshold validation-only optimization. | `select_forced_threshold` | Exhaustive independent check of balanced accuracy | PASS | None. |
| AL-07 | Selective threshold optimization and tie handling. | `selective.py` | Exhaustive independent cut search for 5%/10% targets | PASS | None. |
| AL-08 | ACCEPT/FLAG/ABSTAIN boundaries. | `selective.py` tests | Source and saved decisions independently checked | PASS | Equality belongs to ABSTAIN. |
| AL-09 | Freeze before test and test isolation. | `experiment.py`, event log | `settings_frozen` precedes `test_loaded_after_freeze`; hash unchanged | PASS | Historical test exploration means “completely unseen” is not a truthful phrase. |
| AL-10 | Pair-grouped bootstrap. | `evaluation.py` | Independent 1000-resample recomputation, max difference 1.11e−16 | PASS | Shared images are not separate bootstrap clusters. |
| AL-11 | Reproducibility across runs. | Frozen/archive/results | Scientific config and test metrics identical after removing timestamp | PASS | Timestamp changes the frozen JSON hash; this is expected and documented. |

## 5. Requirements conclusion

Scientific and implementation evidence is compliant. The project is **not
ready for submission** because the required final PDF, architecture diagram,
presentation slides and 10–12 minute recording are unavailable, and a clean
submission repository has not yet been packaged.
