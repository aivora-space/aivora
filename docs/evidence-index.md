# Scientific Evidence Index

## Purpose

This document maps research claims to their supporting experimental
artifacts and methodological documentation.

## Dataset and Preprocessing Evidence

| Research Topic | Supporting Artifact |
|---|---|
| Dataset acquisition | data-cleaning/reports/dataset_manifest.json |
| Raw dataset characterization | data-cleaning/reports/raw_audit.json |
| Group assignment | data-cleaning/config/group_assignment.json |
| Candidate sampling | data-cleaning/reports/candidate_manifest.json |
| Exact cleaning | data-cleaning/reports/cleaning_v1/cleaning_manifest.json |
| Historical exclusions | data-cleaning/reports/cleaning_v1/historical_manifest.json |
| Lexical and syntactic validation | data-cleaning/reports/validation_v2/validation_manifest.json |
| Leakage prevention | data-cleaning/reports/validation_v2/leakage_report.json |
| Sensitivity cohort | data-cleaning/reports/validation_v2/sensitivity_report.json |
| Dataset statistics | data-cleaning/reports/validation_v2/dataset_statistics.json |
| Human review preparation | data-cleaning/reports/validation_v2/label_audit_manifest.json |
| Dataset checkpoint | data-cleaning/reports/validation_v2/dataset_checkpoint.json |
| Artifact integrity | data-cleaning/reports/validation_v2/integrity_report.json |
| Operational coverage | data-cleaning/reports/validation_v2/operational_coverage_report.json |

## Verified Quantitative Results

| Metric | Observed Value |
|---|---:|
| Acquired source pairs | 5,388,622 |
| Sampled candidate pairs | 130,000 |
| Exact-cleaned pairs | 121,547 |
| Provisionally validated pairs | 111,329 |
| Sensitivity cohort pairs | 111,236 |
| Unique exact fragments in primary cohort | 32,692 |
| Groups in primary cohort | 240 |
| Primary cross-partition exact intersections | 0 |
| Primary cross-partition group intersections | 0 |
| Sensitivity cross-partition normalized intersections | 0 |
| Successful integrity checks | 89 |
| Failed integrity checks after correction | 0 |
| Operationally supported candidate pairs | 118,856 |
| Lexical and syntactic operational coverage | 91.43% |

## Paper Section Mapping

| Paper Section | Supporting Documentation |
|---|---|
| Introduction | README.md |
| Dataset | docs/dataset-provenance.md |
| Methodology | docs/data-methodology.md |
| Dataset Characterization | docs/dataset-results.md |
| Experimental Validity | docs/research-validity.md |
| Threats to Validity | docs/research-validity.md |
| Reproducibility | REPRODUCIBILITY.md |
| Artifact Management | docs/experiment-management.md |
| Technical Supplementary Material | docs/implementation-audit.md |
| References | docs/references.bib |

## Evidence Restrictions

Only observed and verified results may be presented as empirical
findings.

Planned experiments, unresolved licensing conditions, incomplete
human reviews, and unimplemented features must remain explicitly
identified as pending.

This index represents the provisional Phase 4 research checkpoint.
