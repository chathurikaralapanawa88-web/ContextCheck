"""Human-readable results summary generated from measured results only."""

from typing import Any

from contextcheck.config import ExperimentConfig

METHOD_NAMES = {"cosine_baseline": "CLIP cosine baseline", "logreg": "Logistic regression"}


def _f(value: Any, digits: int = 4) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _pct(value: Any) -> str:
    return "n/a" if value is None else f"{100 * value:.2f}%"


def _ci(interval: dict[str, Any] | None) -> str:
    if not interval or interval.get("ci95_low") is None:
        return "n/a"
    return f"[{interval['ci95_low']:.4f}, {interval['ci95_high']:.4f}]"


def _forced_table(metrics: dict[str, Any]) -> list[str]:
    rows = [
        "| Method | Threshold | Accuracy | Precision | Recall | F1 | Specificity | ROC-AUC | Avg. precision | TN | FP | FN | TP |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for method, name in METHOD_NAMES.items():
        forced = metrics[method]["forced"]
        cm = forced["confusion_matrix"]
        rows.append(
            f"| {name} | {forced['threshold']:.4f} | {_f(forced['accuracy'])} | {_f(forced['precision'])} | "
            f"{_f(forced['recall'])} | {_f(forced['f1'])} | {_f(forced['specificity'])} | {_f(forced['roc_auc'])} | "
            f"{_f(forced['average_precision'])} | {cm['tn']} | {cm['fp']} | {cm['fn']} | {cm['tp']} |"
        )
    return rows


def _selective_table(metrics: dict[str, Any]) -> list[str]:
    rows = [
        "| Method | Target | Feasible on validation | Lower | Upper | ACCEPT | FLAG | ABSTAIN | Coverage | Selective risk | Abstention rate | Human-review workload | Accepted-case error | False accepts | False flags |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for method, name in METHOD_NAMES.items():
        for item in metrics[method]["selective"].values():
            thresholds = item["thresholds"]
            lower = "n/a" if thresholds is None else f"{thresholds['lower']:.4f}"
            upper = "n/a" if thresholds is None else f"{thresholds['upper']:.4f}"
            rows.append(
                f"| {name} | {_pct(item['target_risk'])} | {'yes' if item['target_feasible_on_validation'] else 'NO'} | "
                f"{lower} | {upper} | {item['accept_count']} | {item['flag_count']} | {item['abstain_count']} | "
                f"{_pct(item['coverage'])} | {_pct(item['selective_risk'])} | {_pct(item['abstention_rate'])} | "
                f"{_pct(item['human_review_workload'])} | {_pct(item['accepted_error_rate'])} | "
                f"{item['false_accept_count']} | {item['false_flag_count']} |"
            )
    return rows


def render_markdown(summary: dict[str, Any], config: ExperimentConfig) -> str:
    validation, test = summary["validation_metrics"], summary["test_metrics"]
    logistic = summary["logistic_regression"]
    quality = test["logreg"]["probability_quality"]
    val_quality = validation["logreg"]["probability_quality"]
    runtime = summary["runtime_seconds"]
    lines: list[str] = [
        "# ContextCheck — Phase 2 Results Summary",
        "",
        "Generated automatically from measured results. No value in this file was typed by hand.",
        "",
        "## Provenance",
        f"- Repository `{summary['provenance']['repository']}`, pinned revision `{summary['provenance']['revision']}`.",
        f"- All six embedding files matched the pinned size and SHA-256: **{summary['provenance']['all_verified']}**.",
        "- The pinned hashes were supplied from an earlier verification against official artifact metadata; "
        "this session did not re-fetch metadata or re-download files.",
        "",
        "## Data",
    ]
    for split, info in summary["dataset_integrity"].items():
        lines.append(
            f"- {split}: {info['rows']:,} rows, {info['pairs']:,} caption pairs, "
            f"{info['mismatch_rows']:,} mismatch (falsified=True), {info['original_rows']:,} original."
        )
    lines += [
        "",
        "## Models",
        f"- Seed: {summary['seed']}.",
        f"- Features: {summary['feature_layout']['dimensions']} = {summary['feature_layout']['total']} dimensions "
        "(`|u-v|`, `u*v`, cosine) from L2-normalized embeddings. No IDs, similarity_score or source_dataset.",
        f"- Logistic regression: selected C = {logistic['selected_C']}, lbfgs, L2, "
        f"converged = {logistic['final_fit']['converged']} ({logistic['final_fit']['n_iter']} / {logistic['final_fit']['max_iter']} iterations).",
        f"- Platt recalibration adopted: **{summary['calibration_decision']['adopt_platt']}** (adopted only if validation Brier and ECE both improve).",
        "",
        "### Prespecified C grid (pair-grouped CV on training data)",
        "| C | OOF log-loss | OOF Brier | OOF accuracy @0.5 | All folds converged |",
        "|---|---|---|---|---|",
    ]
    for row in logistic["cv_results"]:
        lines.append(
            f"| {row['C']} | {row['oof_log_loss']:.5f} | {row['oof_brier']:.5f} | "
            f"{row['oof_accuracy_at_0.5']:.4f} | {row['all_folds_converged']} |"
        )
    lines += [
        "",
        "## Frozen thresholds",
        "Selected on validation data only and frozen before the test split was loaded "
        f"(frozen-config SHA-256 `{summary['frozen_config_sha256']}`).",
        "",
    ]
    for method, name in METHOD_NAMES.items():
        forced = summary["frozen_thresholds"][method]["forced"]
        lines.append(f"- {name}: forced threshold {forced['threshold']:.6f} ({forced['criterion']}).")
    lines += ["", "## Validation results (used for selection)", "", "### Forced classification"]
    lines += _forced_table(validation)
    lines += ["", "### Selective prediction at prespecified targets"] + _selective_table(validation)
    lines += ["", "## Test results (single evaluation with frozen settings)", "", "### Forced classification"]
    lines += _forced_table(test)
    lines += [
        "",
        "### Selective prediction at prespecified targets",
        "The 5% and 10% risks are validation constraints, not guaranteed test-set risk levels.",
    ]
    lines += _selective_table(test)
    lines += [
        "",
        "### Confidence-ranked risk-coverage diagnostic (separate from asymmetric operating points)",
        "| Method | Split | AURC | Error at full coverage |",
        "|---|---|---|---|",
    ]
    for split_name, metrics in (("validation", validation), ("test", test)):
        for method, name in METHOD_NAMES.items():
            lines.append(
                f"| {name} | {split_name} | {_f(metrics[method]['aurc'], 5)} | {_pct(metrics[method]['risk_at_full_coverage'])} |"
            )
    lines += [
        "",
        "### Logistic-regression probability quality",
        "| Split | Variant | Brier | ECE (15 equal-width bins) |",
        "|---|---|---|---|",
    ]
    for split_name, q in (("validation", val_quality), ("test", quality)):
        lines.append(f"| {split_name} | raw | {_f(q['raw']['brier_score'], 5)} | {_f(q['raw']['ece'], 5)} |")
        lines.append(
            f"| {split_name} | Platt candidate | {_f(q['platt_candidate']['brier_score'], 5)} | {_f(q['platt_candidate']['ece'], 5)} |"
        )
    lines.append(
        f"Probabilities used for decisions: **{quality['used_for_decisions']}**. "
        "Brier and ECE are reported as evidence; they do not by themselves prove calibration. "
        "The cosine baseline score is a ranking score, not a probability."
    )
    lines += [
        "",
        "### Test subgroups by `source_dataset` (diagnostic only; global frozen thresholds)",
        "| source_dataset | n | mismatch | original | Method | ROC-AUC | Accuracy | F1 | 5% target coverage | 5% target risk |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for key, group in sorted(test["cosine_baseline"]["subgroups"].items(), key=lambda item: int(item[0])):
        for method, name in METHOD_NAMES.items():
            entry = test[method]["subgroups"][key]
            five = entry["selective"]["risk_5pct"]
            lines.append(
                f"| {key} ({group['source_name']}) | {group['n']} | {group['n_mismatch']} | {group['n_original']} | {name} | "
                f"{_f(entry['forced']['roc_auc'])} | {_f(entry['forced']['accuracy'])} | {_f(entry['forced']['f1'])} | "
                f"{_pct(five['coverage'])} | {_pct(five['selective_risk'])} |"
            )
    boot = summary["bootstrap"]
    lines += [
        "",
        f"### Pair-grouped bootstrap on test ({boot['resamples_requested']} resamples, seed {boot['seed']}; 95% percentile intervals)",
        "| Metric | Cosine baseline | Logistic regression | LR − baseline |",
        "|---|---|---|---|",
    ]
    for metric in ("roc_auc", "average_precision", "accuracy", "f1"):
        lines.append(
            f"| {metric} | {_ci(boot['methods']['cosine_baseline'].get(metric))} | "
            f"{_ci(boot['methods']['logreg'].get(metric))} | "
            f"{_ci(boot['paired_difference'].get(f'logreg_minus_cosine_baseline:{metric}'))} |"
        )
    lines += [
        "",
        "## Runtime",
        f"- Logistic regression training incl. grouped CV: {runtime['logistic_regression_training_including_cv']:.1f} s.",
        f"- Test evaluation incl. bootstrap: {runtime['test_evaluation_including_bootstrap']:.1f} s.",
        f"- Total pipeline: {runtime['total_pipeline']:.1f} s.",
        "",
        "## Notes and limitations",
        "- Historical assignment notebooks reported test cosine AUC. The current implementation uses no test result "
        "for tuning: all models, thresholds and the calibration decision were fixed on train/validation data first.",
        "- Infeasible risk targets are reported as such (all cases abstain); no operating point is manufactured.",
        "- Dataset-derived artifacts (predictions, models) are for local use and must not be redistributed without confirmed permission.",
        "",
    ]
    return "\n".join(lines)
