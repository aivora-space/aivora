"""Reproducible scientific tables and vector figures."""

import csv
import hashlib
import json
import math
from pathlib import Path
from xml.sax.saxutils import escape


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(
            value,
            stream,
            indent=2,
            allow_nan=False,
            sort_keys=True,
        )

        stream.write("\n")


def write_csv(path, rows, fields):
    with Path(path).open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=fields,
            extrasaction="ignore",
        )

        writer.writeheader()
        writer.writerows(rows)


def quality_svg(path, models, synthetic):
    width = 760
    height = 110 + 42 * len(models)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#F8F8FA"/>',
        '<g font-family="Arial,sans-serif" fill="#111111">',
        '<text x="24" y="30" font-size="20" font-weight="bold">Predictive quality</text>',
    ]

    subtitle = (
        "SYNTHETIC FIXTURE - NOT EXPERIMENTAL EVIDENCE"
        if synthetic
        else "Primary validation - descriptive comparison"
    )

    parts.append(
        f'<text x="24" y="51" font-size="12">{subtitle}</text>'
    )

    for index, (model, result) in enumerate(sorted(models.items())):
        y = 76 + index * 42

        parts.append(
            f'<text x="24" y="{y+15}" font-size="14">{escape(model)}</text>'
        )

        for metric, color, offset in (
            ("ap", "#FE0A62", 0),
            ("f1", "#7A1C54", 16),
        ):
            value = result["metrics"][metric]

            if value is None:
                continue

            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError("Invalid metric")

            bar = value * 490
            position = y + offset

            parts.append(
                f'<rect x="90" y="{position}" width="{bar:.6f}" height="12" rx="2" fill="{color}"/>'
            )

            parts.append(
                f'<text x="595" y="{position+10}" font-size="11">{metric.upper()} {value:.5f}</text>'
            )

    parts.append("</g></svg>")

    with Path(path).open("x", encoding="utf-8") as stream:
        stream.write("\n".join(parts))


def report_bundle(output, analysis, candidates, selection, synthetic):
    if type(synthetic) is not bool:
        raise ValueError("Missing evidence origin")

    if analysis["split"] != "primary_validation":
        raise ValueError("Invalid reporting partition")

    if analysis["test_used"] is not False:
        raise ValueError("Test access forbidden")

    if selection["selection_frozen"] is not False:
        raise ValueError("Unexpected frozen selection")

    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)

    origin = (
        "synthetic_fixture"
        if synthetic
        else "validation_analysis_unapproved"
    )

    analysis = dict(analysis, evidence_origin=origin)
    selection = dict(selection, evidence_origin=origin)

    write_json(output / "analysis.json", analysis)

    write_json(
        output / "selection_draft.json",
        selection,
    )

    metrics = []
    segments = []

    for model, result in sorted(analysis["models"].items()):
        metrics.append({
            "experiment_id": model,
            "evidence_origin": origin,
            **result["metrics"],
        })

        for dimension, categories in result["segments"].items():
            for category, values in categories.items():
                segments.append({
                    "experiment_id": model,
                    "evidence_origin": origin,
                    "dimension": dimension,
                    "category": category,
                    **values,
                })

    fields = [
        "requested", "successful", "failed", "coverage",
        "ap", "roc_auc", "precision", "recall", "specificity",
        "f1", "accuracy", "balanced_accuracy",
        "brier", "log_loss", "tp", "tn", "fp", "fn",
    ]

    write_csv(
        output / "metrics.csv",
        metrics,
        ["experiment_id", "evidence_origin"] + fields,
    )

    write_csv(
        output / "segments.csv",
        segments,
        [
            "experiment_id", "evidence_origin",
            "dimension", "category",
            "population", "positive_pairs", "negative_pairs",
        ] + fields,
    )

    individual = []
    differences = []

    bootstrap = analysis.get("bootstrap")

    if bootstrap is not None:
        for model, values in bootstrap["individual"].items():
            for metric, interval in values.items():
                individual.append({
                    "experiment_id": model,
                    "metric": metric,
                    "evidence_origin": origin,
                    **interval,
                })

        for pair, values in bootstrap["paired_differences"].items():
            for metric, interval in values.items():
                differences.append({
                    "comparison": pair,
                    "metric": metric,
                    "evidence_origin": origin,
                    **interval,
                })

    write_csv(
        output / "bootstrap_intervals.csv",
        individual,
        [
            "experiment_id", "metric", "evidence_origin",
            "lower", "upper", "valid",
        ],
    )

    write_csv(
        output / "paired_differences.csv",
        differences,
        [
            "comparison", "metric", "evidence_origin",
            "lower", "upper", "valid",
        ],
    )

    pareto = []

    for candidate in sorted(
        candidates,
        key=lambda value: value["experiment_id"],
    ):
        model = candidate["experiment_id"]

        pareto.append({
            **candidate,
            "evidence_origin": origin,
            "all_front": model in selection["all_pareto_front"],
            "feasible_front": model in selection["feasible_pareto_front"],
            "exclusions": ";".join(selection["exclusions"][model]),
            "provisional_winner": model == selection["winner"],
        })

    write_csv(
        output / "pareto_validation.csv",
        pareto,
        [
            "experiment_id", "evidence_origin",
            "ap", "f1", "recall", "coverage",
            "model_package_bytes", "distribution_bytes",
            "p95_ns", "peak_rss_bytes",
            "all_front", "feasible_front",
            "exclusions", "provisional_winner",
        ],
    )

    quality_svg(
        output / "quality.svg",
        analysis["models"],
        synthetic,
    )

    with (output / "artifacts.sha256").open("x") as stream:
        for path in sorted(output.iterdir()):
            if path.name == "artifacts.sha256":
                continue

            digest = hashlib.sha256(path.read_bytes()).hexdigest()

            stream.write(f"{digest}  {path.name}\n")

    return output
