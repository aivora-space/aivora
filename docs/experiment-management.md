# Experimental Execution and Artifact Management

## Purpose

This document establishes the procedures for managing experimental
executions, preserving research artifacts, handling failures,
and maintaining reproducibility throughout the project.

## Execution Status

Every experimental execution must be classified as one of:

- Pending
- Running
- Completed
- Failed
- Invalidated

An execution must not be considered completed solely because
its output directory exists.

Completion requires the expected artifacts, successful validation,
and a corresponding experimental manifest.

## Failure Handling

If an execution fails:

1. Stop the affected experimental stage.
2. Preserve the terminal output and error information.
3. Preserve partially generated artifacts for diagnosis.
4. Identify the source of the failure.
5. Document the corrective action.
6. Execute the corrected stage in an isolated output directory.
7. Verify the resulting artifacts before continuing.

Partially generated outputs must not be incorporated into
subsequent experimental stages.

Technical execution failures must not be silently interpreted
as invalid source code, negative labels, or model predictions.

## Artifact Preservation

Original experimental artifacts must not be overwritten
without retaining the corresponding evidence.

The following information should accompany each experimental run:

- Git commit identifier.
- Dataset revision.
- Input artifact fingerprints.
- Dependency versions.
- Random seeds.
- Execution configuration.
- Output artifact fingerprints.
- Execution status.
- Error information when applicable.

## Reproduction Policy

Independent reproduction should be performed in a separate
working directory or Git worktree.

The original experimental evidence must remain available
for comparison.

Differences in execution time, timestamps, and binary fingerprints
must be distinguished from differences in logical outputs.

Unexpected differences in dataset membership, labels, group
assignments, or feature values must be investigated.

## Dataset Modification Policy

Dataset changes must be documented and justified.

No experimental partition may be modified silently.

Validation and test observations must not be used to optimize
model parameters or representation design.

Unsupported inputs must be reported separately from predictive
classification errors.

## Phase 4 Evidence

The Phase 4 integrity verification initially reported four failures
caused by duplicated directory prefixes in baseline file paths.

The verification script was corrected without modifying the baseline
or dataset artifacts.

The subsequent execution completed with 89 successful checks
and zero failures.

This incident demonstrates the distinction between verification
implementation errors and actual artifact integrity failures.

## Future Implementation

Automated execution manifests, atomic output publication,
isolated run directories, and checkpoint recovery should be
implemented where appropriate in subsequent experimental phases.

This document defines the management procedure; it does not
claim that all recovery mechanisms have been automated.
