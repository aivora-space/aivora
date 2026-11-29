# Implementation and evidence audit

Reviewed source archive: Git commit `b0122f66f1deccbdb413e22b641b5588bb581714`. Scope: static inspection of tracked source and JSON/JSONL evidence; no dataset or model execution in the audit environment.

## Verified checks

- All four V1 checksum entries match the archived files (run from repository root).
- V2 `lib.rs` differs from the archived V1 library only by the appended `syntax` and `lexical_audit` module declarations.
- Raw audit, candidate sampling and exact-cleaning script digests match their recorded manifests.
- The three exact-cleaning report artifacts (`rejection_log.jsonl`, `historical_manifest.json`, `leakage_report.json`) match their recorded hashes.
- All five reports referenced by the phase-4 checkpoint match their recorded hashes.
- Exact-cleaned Parquet digests recorded by stage 04 match stage 05's recorded input digests. Cargo.lock matches the stage 05 digest. These are manifest-to-manifest comparisons, not verification of absent Parquet or executable bytes.
- The reported counts reconcile across primary and sensitivity cohorts. No model-level experimental evidence exists for V2; `src/model.rs` is inherited logistic-model code, not a new training result.

## Open technical findings

| Priority | Finding | Recommended action |
|---|---|---|
| Before final freeze | Stage 05 verifies snippet hashes but does not compare input file digests to stage 04's trusted artifact manifest before processing; stage 10 records current hashes without independently enforcing all parent-child relationships. | Add fail-closed manifest chain validation, including source rows, labels and group provenance. |
| Before final freeze | Stage 05/07/09 create output directories with `exist_ok=False`; failed runs may leave partial outputs. Stage 04 also refuses existing tracked report directory. | Document fresh-run procedure and improve atomic staging/resume behavior without overwriting evidence. |
| Before final freeze | Parser resource protection includes address-space and exchange timeout, but no canonical AST depth/node constraints. | Define limits and audit coverage before training; treat technical failures separately. |
| Before paper | Operational coverage on unfiltered candidates is not directly measured by stage 05; candidate retention includes historical and leakage exclusions. | Run separate non-training diagnostic on original candidates with frozen representation and record per-class/length outcomes. |
| Before paper | Human review sample exists, but no completed ratings, rubric or agreement calculation. | Conduct review or declare unavailable. |
| Before distribution | Dataset terms, historical archive access and redistribution rights are not verified. | Establish permissions; do not publish source snippets without authorization. |
| Reproducibility | Python/Rust parity tests and runtime environment for every stage are not fully evidenced; standalone pilot/robustness logs and Rust binary absent from archive. | Capture command outputs, package versions, hardware and exact source commit for each run. |
| Documentation | Some inherited source comments/messages are Spanish, and `.idea` files are already tracked despite ignore rules. | Keep scientific prose in English; handle any source localization and tracked IDE cleanup in separate commits. |

The audit does not modify source, reports or dataset. A successful static check is not proof of complete methodological correctness. The original phase-4 report must remain provisional until the gates in `research-validity.md` are satisfied.

## Phase 4 Audit Follow-up

The following actions were completed after the initial static audit.

| Finding | Status | Evidence |
|---|---|---|
| Artifact integrity verification | Completed for the implemented checks | integrity_report.json |
| Operational lexical and syntactic coverage | Completed | operational_coverage_report.json |
| Scientific documentation | Completed for Phase 4 | Repository documentation |
| Dataset identity and revision | Verified | dataset_source.json |
| Dataset licensing and usage permissions | Unresolved | dataset-provenance.md |
| Execution failure management | Procedure documented | experiment-management.md |
| Automated failure recovery | Pending | Future implementation |
| AST depth and node limits | Pending | Phase 5 |
| Structural extraction coverage | Pending | Phase 5 |
| Numerical representation parity | Pending | Feature engineering |
| Human label review | Pending | label_audit_manifest.json |
| Final experimental cohort freeze | Pending | dataset_checkpoint.json |

### Verified Outcomes

- Integrity checks passed: 89 out of 89.
- Operational coverage: 118,856 out of 130,000 candidate pairs.
- Operational coverage rate: 91.43%.
- Provisional primary cohort: 111,329 pairs.
- Provisional sensitivity cohort: 111,236 pairs.

These findings do not establish predictive performance or
end-to-end inference coverage.

No V2 machine learning models had been trained at this checkpoint.

The dataset remains provisional until structural representation
coverage and the remaining experimental requirements are resolved.
