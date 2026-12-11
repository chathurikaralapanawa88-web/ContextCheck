"""Report-ready figures (PNG at 300 dpi and vector PDF) from measured results only."""

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402

METHOD_LABELS = {"cosine_baseline": "CLIP cosine baseline", "logreg": "Logistic regression"}
METHOD_COLORS = {"cosine_baseline": "#0072B2", "logreg": "#D55E00"}
DECISION_COLORS = {"ACCEPT": "#009E73", "FLAG": "#D55E00", "ABSTAIN": "#999999"}
SPLIT_LABELS = {"val": "Validation", "test": "Test"}


def _style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "figure.constrained_layout.use": True,
        }
    )


def _save(fig: plt.Figure, directory: Path, name: str, dpi: int) -> list[str]:
    paths = []
    for suffix in ("png", "pdf"):
        path = directory / f"{name}.{suffix}"
        fig.savefig(path, dpi=dpi)
        paths.append(str(path))
    plt.close(fig)
    return paths


def _method_title(method: str) -> str:
    return METHOD_LABELS.get(method, method)


def make_all_figures(context: dict[str, Any], directory: Path, dpi: int = 300) -> dict[str, list[str]]:
    _style()
    directory.mkdir(parents=True, exist_ok=True)
    methods = list(context["frozen"].keys())
    splits = [s for s in ("val", "test") if s in context["splits"]]
    out: dict[str, list[str]] = {}

    # 1. ROC
    fig, axes = plt.subplots(1, len(splits), figsize=(5.2 * len(splits), 4.6), squeeze=False)
    for ax, split in zip(axes[0], splits):
        data = context["splits"][split]
        for method in methods:
            fpr, tpr, _ = roc_curve(data["labels"], data["scores"][method])
            auc = context["metrics"][split][method]["forced"]["roc_auc"]
            ax.plot(fpr, tpr, color=METHOD_COLORS[method], label=f"{_method_title(method)} (AUC = {auc:.3f})")
        ax.plot([0, 1], [0, 1], "k--", linewidth=0.8, label="Chance")
        ax.set(title=f"ROC curve — {SPLIT_LABELS[split]} split", xlabel="False positive rate (fraction)", ylabel="True positive rate (fraction)")
        ax.legend(loc="lower right")
    out["01_roc_curves"] = _save(fig, directory, "01_roc_curves", dpi)

    # 2. Precision-recall
    fig, axes = plt.subplots(1, len(splits), figsize=(5.2 * len(splits), 4.6), squeeze=False)
    for ax, split in zip(axes[0], splits):
        data = context["splits"][split]
        for method in methods:
            precision, recall, _ = precision_recall_curve(data["labels"], data["scores"][method])
            ap = context["metrics"][split][method]["forced"]["average_precision"]
            ax.plot(recall, precision, color=METHOD_COLORS[method], label=f"{_method_title(method)} (AP = {ap:.3f})")
        ax.axhline(float(np.mean(data["labels"])), color="k", linestyle="--", linewidth=0.8, label="Prevalence")
        ax.set(title=f"Precision–recall curve — {SPLIT_LABELS[split]} split (positive = mismatch)", xlabel="Recall (fraction)", ylabel="Precision (fraction)", ylim=(0, 1.02))
        ax.legend(loc="lower left")
    out["02_precision_recall_curves"] = _save(fig, directory, "02_precision_recall_curves", dpi)

    # 3. Confusion matrices
    fig, axes = plt.subplots(len(methods), len(splits), figsize=(4.4 * len(splits), 4.0 * len(methods)), squeeze=False)
    for row, method in enumerate(methods):
        for col, split in enumerate(splits):
            cm = context["metrics"][split][method]["forced"]["confusion_matrix"]
            matrix = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
            ax = axes[row][col]
            ax.grid(False)
            ax.imshow(matrix, cmap="Blues")
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, f"{matrix[i, j]:,}", ha="center", va="center", color="white" if matrix[i, j] > matrix.max() / 2 else "black")
            ax.set_xticks([0, 1], ["Predicted original", "Predicted mismatch"])
            ax.set_yticks([0, 1], ["Actual original", "Actual mismatch"])
            ax.set_title(
                f"{_method_title(method)} — {SPLIT_LABELS[split]}\n"
                "forced threshold (pair counts)"
            )
    out["03_confusion_matrices"] = _save(fig, directory, "03_confusion_matrices", dpi)

    # 4. Risk-coverage
    fig, axes = plt.subplots(1, len(splits), figsize=(5.6 * len(splits), 4.8), squeeze=False)
    markers = {"risk_5pct": "o", "risk_10pct": "s"}
    for ax, split in zip(axes[0], splits):
        for method in methods:
            curve = context["rc_curves"][split][method]
            ax.plot(curve["coverage"], curve["risk"], color=METHOD_COLORS[method], label=f"{_method_title(method)} curve (AURC = {curve['aurc']:.4f})")
            for key, marker in markers.items():
                point = context["metrics"][split][method]["selective"].get(key)
                if point and point["selective_risk"] is not None:
                    ax.scatter([point["coverage"]], [point["selective_risk"]], color=METHOD_COLORS[method], marker=marker, s=60, edgecolor="black", zorder=5, label=f"{_method_title(method)} asymmetric {int(round(point['target_risk'] * 100))}% operating point")
        ax.set(title=f"Risk–coverage — {SPLIT_LABELS[split]} split\n(lines: confidence-ranked diagnostic;\nmarkers: asymmetric thresholds)", xlabel="Coverage (fraction of cases not abstained)", ylabel="Selective risk (error rate among covered cases)")
        ax.legend(loc="upper left", fontsize=7)
    out["04_risk_coverage_curves"] = _save(fig, directory, "04_risk_coverage_curves", dpi)

    # 5. Coverage versus human-review workload over the prespecified target grid
    fig, axes = plt.subplots(1, len(splits), figsize=(5.4 * len(splits), 4.6), squeeze=False)
    for ax, split in zip(axes[0], splits):
        for method in methods:
            grid = context["metrics"][split][method]["grid"]
            points = [(m["coverage"], m["human_review_workload"], m["target_risk"]) for m in grid.values() if not m["zero_coverage"]]
            if points:
                points.sort()
                xs, ys, targets = zip(*points)
                ax.plot(xs, ys, marker="o", color=METHOD_COLORS[method], label=_method_title(method))
                for x, y, target in points:
                    if target in (0.05, 0.10, 0.20):
                        ax.annotate(
                            f"{target * 100:g}%",
                            (x, y),
                            textcoords="offset points",
                            xytext=(4, -10),
                            fontsize=7,
                        )
        ax.set(title=f"Coverage vs human-review workload — {SPLIT_LABELS[split]}\n(labels: validation risk target)", xlabel="Coverage = (accepted + flagged) / total", ylabel="Human-review workload = (flagged + abstained) / total")
        ax.legend(loc="best")
    out["05_coverage_vs_workload"] = _save(fig, directory, "05_coverage_vs_workload", dpi)

    # 6. Decision distributions
    fig, axes = plt.subplots(1, len(splits), figsize=(6.0 * len(splits), 4.6), squeeze=False)
    for ax, split in zip(axes[0], splits):
        labels_x, bottoms = [], None
        columns = [(m, k) for m in methods for k in ("risk_5pct", "risk_10pct")]
        total = len(columns)
        bottoms = np.zeros(total)
        for decision, field in (("ACCEPT", "accept_count"), ("FLAG", "flag_count"), ("ABSTAIN", "abstain_count")):
            heights = np.array([context["metrics"][split][m]["selective"][k][field] / context["metrics"][split][m]["selective"][k]["total"] for m, k in columns])
            ax.bar(range(total), heights, bottom=bottoms, color=DECISION_COLORS[decision], label=decision)
            bottoms += heights
        ax.set_xticks(range(total), [f"{_method_title(m).replace(' baseline', '')}\n{int(round(context['metrics'][split][m]['selective'][k]['target_risk'] * 100))}% target" for m, k in columns], fontsize=8)
        ax.set(title=f"ACCEPT / FLAG / ABSTAIN distribution — {SPLIT_LABELS[split]}", ylabel="Share of all cases (fraction)", ylim=(0, 1))
        ax.legend(loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.18))
    out["06_decision_distributions"] = _save(fig, directory, "06_decision_distributions", dpi)

    # 7. Reliability diagram (logistic regression probabilities)
    reliability = context.get("reliability", {})
    fig, axes = plt.subplots(1, len(splits), figsize=(5.2 * len(splits), 4.8), squeeze=False)
    for ax, split in zip(axes[0], splits):
        ax.plot([0, 1], [0, 1], "k--", linewidth=0.8, label="Perfect calibration")
        for variant, color, marker in (("raw", "#D55E00", "o"), ("platt", "#0072B2", "^")):
            info = reliability.get(split, {}).get(variant)
            if not info:
                continue
            bins = [b for b in info["bins"] if b["count"]]
            ax.plot([b["mean_predicted"] for b in bins], [b["observed_rate"] for b in bins], marker=marker, color=color, label=f"{info['label']} (Brier {info['brier_score']:.3f}, ECE {info['ece']:.3f})")
        ax.set(title=f"Reliability diagram — logistic regression, {SPLIT_LABELS[split]}", xlabel="Mean predicted probability of mismatch", ylabel="Observed mismatch rate (fraction)", xlim=(0, 1), ylim=(0, 1))
        ax.legend(loc="upper left", fontsize=7.5)
    out["07_reliability_diagram"] = _save(fig, directory, "07_reliability_diagram", dpi)

    # 8. Subgroup performance (test)
    subgroups = context["metrics"]["test"][methods[0]].get("subgroups") if "test" in context["metrics"] else None
    if subgroups:
        keys = sorted(subgroups.keys(), key=int)
        short_names = {
            "0": "0: CLIP\ntext-image",
            "1": "1: CLIP\ntext-text",
            "2": "2: Scene/\nplace",
            "3": "3: Person/\ntext",
        }
        names = []
        for key in keys:
            label = short_names.get(key, f"{key}: {subgroups[key]['source_name']}")
            names.append(f"{label}\n(n={subgroups[key]['n']:,})")
        fig, axes = plt.subplots(2, 2, figsize=(11, 8))
        panels = [
            ("ROC-AUC", lambda g: g["forced"]["roc_auc"]),
            ("Forced accuracy (fraction)", lambda g: g["forced"]["accuracy"]),
            ("Coverage at 5% validation risk target", lambda g: g["selective"]["risk_5pct"]["coverage"]),
            ("Selective risk at 5% validation risk target", lambda g: g["selective"]["risk_5pct"]["selective_risk"]),
        ]
        width = 0.38
        for ax, (title, getter) in zip(axes.ravel(), panels):
            for offset, method in zip((-width / 2, width / 2), methods):
                values = [getter(context["metrics"]["test"][method]["subgroups"][k]) for k in keys]
                heights = [0.0 if v is None else v for v in values]
                ax.bar(np.arange(len(keys)) + offset, heights, width, color=METHOD_COLORS[method], label=_method_title(method))
                for index, value in enumerate(values):
                    ax.text(index + offset, heights[index], "n/a" if value is None else f"{value:.2f}", ha="center", va="bottom", fontsize=7)
            ax.set_xticks(range(len(keys)), names, fontsize=7)
            ax.set(title=f"{title} — test, by source_dataset", ylabel=title)
            ax.legend(fontsize=7)
        fig.suptitle("Subgroup diagnostics (source_dataset used only for evaluation; global frozen thresholds)")
        out["08_subgroup_performance"] = _save(fig, directory, "08_subgroup_performance", dpi)

    # 9. Baseline versus logistic regression (test)
    bootstrap = context.get("bootstrap", {}).get("methods", {})
    metric_names = [("accuracy", "Accuracy"), ("f1", "F1"), ("roc_auc", "ROC-AUC"), ("average_precision", "Average precision"), ("risk_5pct_coverage", "Coverage @5% target"), ("risk_10pct_coverage", "Coverage @10% target")]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    width = 0.38
    for offset, method in zip((-width / 2, width / 2), methods):
        test_metrics = context["metrics"]["test"][method]
        values, errors = [], [[], []]
        for key, _ in metric_names:
            if key.startswith("risk_"):
                sel_key, _, _ = key.rpartition("_")
                value = test_metrics["selective"][sel_key]["coverage"]
            else:
                value = test_metrics["forced"][key]
            values.append(value)
            interval = bootstrap.get(method, {}).get(key)
            if interval and interval["ci95_low"] is not None:
                errors[0].append(max(0.0, value - interval["ci95_low"]))
                errors[1].append(max(0.0, interval["ci95_high"] - value))
            else:
                errors[0].append(0.0)
                errors[1].append(0.0)
        ax.bar(np.arange(len(values)) + offset, values, width, yerr=errors, capsize=3, color=METHOD_COLORS[method], label=_method_title(method))
    ax.set_xticks(range(len(metric_names)), [label for _, label in metric_names])
    ax.set(title="Baseline vs logistic regression — test split (error bars: 95% pair-bootstrap interval)", ylabel="Metric value (fraction)", ylim=(0, 1.05))
    ax.legend(loc="lower right")
    out["09_baseline_vs_logreg"] = _save(fig, directory, "09_baseline_vs_logreg", dpi)
    return out
