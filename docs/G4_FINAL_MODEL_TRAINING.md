# G4 — Model Training and Native Inference

## Status

Technical validation completed. Publication and integration
remain subject to repository acceptance.

## Experimental objective

Train, optimize, serialize and validate ten experimental models
using the frozen G3 dataset and canonical G2 representations.

All deployed inference algorithms are implemented natively in Rust.

## Dataset

| Partition | Pairs | Purpose |
|---|---:|---|
| Primary train | 92253 | Parameter estimation |
| Primary validation | 9579 | Model selection and parity |
| Primary test | 9497 | Reserved for G6 |

No test predictions or test-based model selection were performed in G4.

## Experimental protocol

- Exploration seed: 42.
- Confirmation seeds: 42, 43 and 44.
- Logistic regression uses one seed.
- Exploratory fits: 64.
- Additional confirmation fits: 28.
- Total completed fits: 92.
- Maximum concurrent training jobs: one.
- Selection metric: validation average precision.
- Representative seed: closest to median validation AP.
- Threshold objective: maximum positive-class F1.
- No architecture search.
- No external compute.

## Selected configurations

| Model | Configuration | Seed | Mean AP | AP SD |
|---|---|---:|---:|---:|
| E01 | lr04 | 42 | 0.927025829 | N/A |
| E02 | gb06 | 42 | 0.931440378 | 0.000000000 |
| E03 | baseline | 44 | 0.929718556 | 0.000500800 |
| E04 | lr04 | 42 | 0.927439845 | N/A |
| E05 | gb06 | 42 | 0.937819754 | 0.000000000 |
| E06 | baseline | 43 | 0.933115752 | 0.000664332 |
| E07 | baseline | 42 | 0.938952721 | N/A |
| E08 | gb06 | 42 | 0.947095964 | 0.000000000 |
| E09 | mlp04 | 43 | 0.944366366 | 0.001318469 |
| E10 | cnn05 | 44 | 0.959691490 | 0.002434563 |

## Representative-model validation results

| Model | Architecture | AP | Precision | Recall | F1 | Accuracy | Threshold | Bytes |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| E01 | Lexical Logistic Regression | 0.92702583 | 0.83306156 | 0.85057232 | 0.84172588 | 0.83954484 | 0.512585221884453 | 152 |
| E02 | Lexical Gradient Boosting | 0.93144038 | 0.82482759 | 0.87117586 | 0.84736842 | 0.84257229 | 0.448746954346466 | 91098 |
| E03 | Lexical MLP | 0.92992461 | 0.81346451 | 0.87762747 | 0.84432876 | 0.83766573 | 0.419029176235199 | 1404 |
| E04 | Structural Logistic Regression | 0.92743985 | 0.85122732 | 0.82996878 | 0.84046365 | 0.84194592 | 0.504782728248901 | 152 |
| E05 | Structural Gradient Boosting | 0.93781975 | 0.83055174 | 0.88033299 | 0.85471812 | 0.84987995 | 0.405569166289331 | 89418 |
| E06 | Structural MLP | 0.93292871 | 0.83403998 | 0.85972945 | 0.84668990 | 0.84382503 | 0.406588107347488 | 1404 |
| E07 | Hybrid Logistic Regression | 0.93895272 | 0.84863876 | 0.86930281 | 0.85884651 | 0.85666562 | 0.478221832352516 | 240 |
| E08 | Hybrid Gradient Boosting | 0.94709596 | 0.86054076 | 0.88095734 | 0.87062937 | 0.86867105 | 0.472505680069282 | 92250 |
| E09 | Hybrid MLP | 0.94479940 | 0.86245353 | 0.86909469 | 0.86576138 | 0.86480844 | 0.458985298871994 | 2108 |
| E10 | Sequential Siamese CNN | 0.95952682 | 0.87776201 | 0.90114464 | 0.88929965 | 0.88746216 | 0.481513777591270 | 14652 |

## Native prediction parity

| Model | Rows | Max absolute error | Tolerance | Classification mismatches |
|---|---:|---:|---:|---:|
| E01 | 9579 | 6.661338147751e-16 | 1.0e-08 | 0 |
| E02 | 9579 | 1.110223024625e-16 | 1.0e-08 | 0 |
| E03 | 9579 | 2.582735807444e-07 | 1.0e-05 | 0 |
| E04 | 9579 | 5.551115123126e-16 | 1.0e-08 | 0 |
| E05 | 9579 | 1.110223024625e-16 | 1.0e-08 | 0 |
| E06 | 9579 | 2.415043753312e-07 | 1.0e-05 | 0 |
| E07 | 9579 | 5.551115123126e-16 | 1.0e-08 | 0 |
| E08 | 9579 | 1.110223024625e-16 | 1.0e-08 | 0 |
| E09 | 9579 | 3.328684618498e-07 | 1.0e-05 | 0 |
| E10 | 9579 | 5.878067250165e-07 | 1.0e-05 | 0 |

Total predictions: 95790.

All numerical comparisons satisfied their predefined tolerances.
Final classification agreement was 100 percent on primary validation.

## Decision boundary stabilization amendment

The initial native parity evaluation detected one classification
disagreement in E10 despite all numerical errors satisfying tolerance.

The affected Python score was exactly equal to the original
classification threshold. The native score was marginally smaller.

An equivalent decision interval was derived using the original
Python decisions and the scores of both runtimes. Its midpoint
was selected as the stabilized threshold.

Original threshold: 0.48193219304084778.

Stabilized threshold: 0.48151377759127001.

The amendment preserved all original Python validation decisions,
all learned parameters and all threshold-dependent validation metrics.

The initial failed parity report and original E10 artifact are
retained as historical evidence.

The amendment was introduced after observing a validation parity
failure. It is not part of the original threshold-search protocol.
No test data were used.

## Computational accounting

- Training ledger: 2723.279736 seconds.
- Finalization ledger: 14.042278 seconds.
- Total charged duration: 2737.322014 seconds.
- Maximum authorized compute budget: 28800 seconds.
- Charged budget utilization: 9.5046 percent.

These durations represent charged elapsed execution time, not
aggregate CPU-core seconds or GPU device utilization.

## Native inference implementation

The aivora-inference crate provides:

- SHA-256 verified model loading.
- Versioned binary model serialization.
- Native logistic regression.
- Native gradient boosting tree traversal.
- Native multilayer perceptron evaluation.
- Native Siamese convolutional inference.
- Typed lexical, structural, hybrid and sequence adapters.
- Vocabulary compatibility verification.
- Finite-value and artifact-structure validation.

## Verification

- Python training, export and selection tests: 71 passed.
- Rust inference integration tests: 20 passed in debug and release.
- Full workspace regression: passed in debug and release.
- Inference crate Clippy validation: passed.
- Individual representation feature compilation: passed.
- Frozen training protocol SHA-256 verification: passed.

## Methodological limitations and deviations

- Four baseline runs preceded the complete HPO grid freeze.
- The reduced 92-fit protocol supersedes the original larger experiment plan.
- Gradient boosting tie-breaking uses a maximum-node complexity proxy,
  rather than measured serialized artifact size.
- Logistic regression is not evaluated for between-seed variability.
- Three seeds provide limited evidence of neural-model stability.
- Per-family compute allocations were not enforced independently.
- The initial 60-second setup charge is an estimate.
- Auxiliary compilation and engineering-test costs are not exhaustively
  represented in the compute ledger.
- Sampled host RSS is not a continuous hard memory measurement.
- PyTorch allocated VRAM does not represent total device memory usage.
- The proposed device-memory ceiling was not independently enforced.
- The final E10 threshold was stabilized using validation predictions.
- Validation parity does not establish parity for every unseen input.
- Validation metrics are subject to model-selection optimism.
- Prediction scores are not necessarily calibrated probabilities.
- Statistical superiority has not been established.
- Operational latency, memory and distribution size require G5.

## G5 handover

All ten experimental models must remain available for benchmarking.
No model is declared the final operational winner in G4.

The three selected gradient boosting artifacts exceed the proposed
64 KiB model-artifact feasibility criterion. This is an operational
observation, not a reason to remove them from comparative evaluation.

The model-artifact feasibility criterion must be distinguished from
the 256 KiB serialization safety limit.

G5 must measure the complete source-to-prediction pipeline.
The parity adapter is not a substitute for operational benchmarking.

The reserved test partition must remain sealed until G6.
