# G3.1 — Dataset Integrity and Baseline Validation

## 1. Purpose

This checkpoint establishes a verified experimental input baseline
for G3 of the Aivora Sovereign Engine V2 project.

Its purpose is to preserve the previously acquired and cleaned
dataset while preparing the migration to the canonical LEX-01
and AST-01 representations.

## 2. Repository baseline

Development branch: 7-dataset-extraction

Integrated baseline commit:

768b614a1d896b951a5437810bddb66457e81041

The baseline integrates the historical dataset preparation workflow
with the validated G0 lexical and G1 structural extraction libraries.

No canonical extraction algorithm was modified during this checkpoint.

## 3. Dataset provenance

Dataset: PoolC/1-fold-clone-detection-600k-5fold

Pinned upstream revision:

c90e5302f9a4d306bacf278c08c043d5d7fa3e81

The original acquisition contains nine upstream training Parquet
shards. The upstream validation partition remains outside the
experimental sampling workflow.

No new acquisition or candidate sampling was performed during G3.1.

## 4. Local data preservation

The historical data directory was copied into an independent
Git worktree.

A recursive directory comparison returned exit status zero,
confirming that the copied files matched their historical originals.

The data directory remains excluded from Git.

Historical data and evidence are retained independently of the
new canonical extraction workflow.

## 5. Dataset inventory

| Dataset | Train | Validation | Test | Total |
| --- | ---: | ---: | ---: | ---: |
| Candidates | 100000 | 15000 | 15000 | 130000 |
| Exact-clean | 99991 | 10686 | 10870 | 121547 |
| Provisional primary | 92253 | 9579 | 9497 | 111329 |
| Provisional sensitivity | 92253 | 9516 | 9467 | 111236 |

All observed Parquet row counts match the historical manifests.

The candidate dataset contains nine columns.

The exact-clean dataset contains fourteen columns.

The provisional primary and sensitivity datasets contain eighteen
columns each.

## 6. Historical integrity verification

The historical integrity verifier was executed against the
recovered data and committed manifests.

Results:

- Total checks: 89.
- Passed checks: 89.
- Failed checks: 0.
- Process exit status: 0.

The checks include artifact fingerprints, Parquet row counts,
manifest consistency, historical cohort consistency and baseline
implementation fingerprints.

The historical integrity report was preserved before verification.

The regenerated report was byte-for-byte identical to the
historical report.

## 7. Historical auditor integrity

The original Rust dataset auditor binary was located and its
SHA-256 fingerprint was calculated independently.

The observed fingerprint matches the fingerprint recorded in
the historical validation manifest.

The historical auditor remains a reference implementation.
It is not the canonical G3 extraction implementation.

## 8. Environment verification

The verified environment consists of:

- Linux x86_64 under WSL2.
- Python 3.12.3.
- Rust 1.100.1.
- Cargo 1.100.1.
- NumPy 2.5.5.
- PyArrow 26.0.1.
- huggingface_hub 2.5.0.

The installed Python dependency inventory matches the historical
requirements lockfile.

No additional Python dependencies were installed.

## 9. Canonical migration policy

The 130000 original candidates will serve as the operational
coverage measurement population.

The 121547 exact-clean pairs will serve as the input population
for canonical experimental cohort construction.

The provisional primary and sensitivity cohorts will not be
treated as final experimental cohorts.

All token-dependent compatibility results, normalized fingerprints,
token statistics and normalized leakage measurements must be
regenerated using LEX-01.

Structural compatibility must be evaluated using AST-01.

New outputs must remain separate from the historical evidence.

## 10. Coordination with G2

G3 baseline verification does not depend on G2.

Canonical auditing, operational coverage evaluation and initial
numerical extraction can proceed using the validated G0 and G1
libraries.

Final sequence encoding requires the vocabulary and sequence
representation interfaces delivered by G2.

The final vocabulary must be derived exclusively from the eligible
training partition under the agreed vocabulary contract.

G3 cannot be considered fully completed until the G2 integration
and final common cohort validation have been performed.

## 11. Evidence

Supporting evidence is stored under:

docs/evidence/g3/baseline/

The historical integrity report remains under:

data-cleaning/reports/validation_v2/integrity_report.json

Local execution logs are retained separately from the repository.

## 12. Limitations

Artifact integrity does not establish label correctness,
semantic equivalence or predictive performance.

The historical lexer-dependent results remain provisional.

Operational parser resource isolation is pending.

Human label review and dataset permission verification remain
unresolved.

No final experimental cohort has been frozen.

No experimental model training has started.

## 13. Conclusion

The historical dataset baseline has been successfully recovered
and revalidated without repeating acquisition or exact cleaning.

The project is ready to proceed to G3.2, Canonical Auditor
Migration, subject to the documented data-use restrictions.
