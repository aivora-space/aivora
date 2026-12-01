# G4 to G5 — Native Engine Integration Handover

## Scope

G4 delivers ten trained and validated native model artifacts.

G5 is responsible for integrating these models into the
operational engine, CLI and benchmark infrastructure.

## Deployment artifacts

Directory:

    model-training/deployment/

Contents:

- E01.bin through E10.bin.
- vocabulary.json.
- model_manifest.json.
- artifacts.sha256.

All artifact identities must be verified before use.

Do not substitute checkpoints, retrain models or alter thresholds.

## Native crate

Workspace location:

    feature-extraction/aivora-sovereign-engine/creates/aivora-inference/

Public types:

- Model
- ModelId
- Prediction
- InferenceError

Model loading:

    Model::load_verified(path, &expected_sha256)

Typed inference methods:

- predict_lexical
- predict_structural
- predict_hybrid
- predict_encoded_pair

Numerical models consume canonical G2 representations.

E10 requires a canonical encoded pair and the verified vocabulary.

## Model routing

| Models | Representation | Cargo feature |
|--------|----------------|---------------|
| E01-E03 | Lexical | lexical |
| E04-E06 | Structural | structural |
| E07-E09 | Hybrid | hybrid |
| E10 | Sequential | sequence |

Individual representation feature compilation has been validated.

Actual linked binary size and dependency elimination must be
measured during G5.

## Prediction contract

Prediction contains:

- score
- threshold
- is_similar

Classification rule:

    score >= threshold

A model score represents the learned similarity decision signal.
It must not be presented as a calibrated probability of plagiarism
without an independent calibration analysis.

## Benchmark requirements

- Benchmark the complete source-to-prediction pipeline.
- Load the model outside the steady-state timed region.
- Measure initialization separately.
- Exclude unrelated disk I/O and console output from inference timing.
- Disable cross-pair feature caching for the canonical comparison.
- Use equivalent input populations across experiments.
- Record coverage and failures independently.
- Preserve all ten models for comparative analysis.
- Record model bytes, distribution bytes, latency and peak RSS.
- Preserve deterministic benchmark order and random seeds.
- Record compiler, hardware and operating-system metadata.

The aivora-parity executable is an experimental validation adapter.
Its timing results must not be reported as end-to-end engine latency.

## Experimental restrictions

Do not access the reserved test partition during G5 development
or operational model selection.

Do not modify trained weights or classification thresholds.

Do not silently omit failed predictions from reported coverage.

Do not select the final model using test performance.

## Relevant documentation

- docs/G4_FINAL_MODEL_TRAINING.md
- docs/contracts/G4_NATIVE_MODEL_FORMAT.md
- docs/evidence/g4/final/
- model-training/deployment/model_manifest.json

## Remaining work

G5:

- Native engine orchestration.
- Model-specific operational builds.
- CLI integration.
- Operational benchmarking.
- Coverage and failure analysis.
- Reproducible operational evidence.

G6:

- Multiobjective comparison.
- Feasibility assessment.
- Validation-based model selection.
- Sealed test evaluation.
- Statistical uncertainty analysis.
- Final scientific conclusions.
