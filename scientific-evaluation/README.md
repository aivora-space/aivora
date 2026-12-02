# Aivora Scientific Evaluation

## Scope

Independent scientific evaluation infrastructure for the ten
frozen Aivora canonical v2 model candidates.

This package does not train models or implement native inference.

## Completed technical prerequisites

- Canonical v2 Python-Rust validation parity.
- Source-level representation parity and pair symmetry.
- Trained-model decision boundary validation.
- Historical G4 provenance reconciliation.

## Statistical framework

- Coverage-aware binary classification metrics.
- Average precision and ROC AUC.
- Explicit undefined-metric semantics.
- Paired group bootstrap using multiplicity-product weights.
- Percentile confidence intervals.
- Pairwise AP and F1 differences.
- Latency and RSS descriptive statistics.
- Five-objective Pareto front construction.
- Provisional validation-only feasibility and model ranking.

## Experimental orchestration

The current orchestration layer accepts synthetic fixtures only.

It implements deterministic campaign ordering, provisional
NDJSON request and response validation, identity checks,
failure preservation and typed Parquet persistence.

Synthetic results must never be reported as operational
measurements.

## Pending integration

- Joint approval of benchmark and selection policies.
- Final native NDJSON contract and CLI arguments.
- Model-specific release executable verification.
- Bounded native subprocess transport and watchdog enforcement.
- Warmup, startup and isolated peak RSS collection.
- Repeated-prediction reconciliation.
- Frozen validation cohort integration.
- Scientific segmentation, reporting and figure generation.
- Official validation campaign.
- Joint model selection freeze.

## Reproduction

From the repository root:

    PYTHONPATH=scientific-evaluation/src python -m pytest -q scientific-evaluation/tests

## Restrictions

No test partition access is authorized.

No retraining, learned-parameter modification or threshold
optimization is permitted during operational evaluation.

A provisional ranking is not a frozen model selection.

Official benchmarking must use the complete native
source-to-prediction path, not the parity adapter.

The benchmark policy remains provisional until joint approval.
