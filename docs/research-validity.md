# Research decisions and threats to validity

## Decisions implemented or planned

| Decision | Rationale | Status |
|---|---|---|
| Fixed upstream revision and deterministic group allocation | Traceable data source and group separation | Implemented |
| Balanced reservoir quotas, no refill | Reproducible candidate selection without post-cleaning replacement | Implemented |
| Exact historical exclusion from evaluation only | Reduce known prior exposure while retaining training examples | Implemented |
| Preserve V1 lexer | Maintain reference representation for comparison | Implemented in Rust source; full Python/Rust numerical parity not established here |
| Parseable common cohort | Compare lexical, AST and hybrid models on comparable inputs | Provisional; AST coverage pending |
| Report normalized overlap and use secondary subset | Quantify sensitivity without changing primary analysis | Dataset subset built; model evaluation pending |
| CNN length 1024 | Predefined protocol cap | Descriptive counts available; encoding pending |
| Human label inspection | Assess uncertainty in inherited labels | Sample prepared, zero reviewers completed |

## Threats to validity

Construct validity: PoolC labels are operational similarity labels; they are neither semantic equivalence nor evidence of misconduct. Verify the upstream labeling definition and cite the upstream source before publication. Human review cannot establish universal semantic equivalence.

Internal validity: zero exact/group intersections do not rule out near-duplicates, structural or semantic overlap, or prior exposure beyond the supplied historical archive. Normalized hashes intentionally discard lexical information and can match unrelated code. The original lexer is approximate. Parser acceptance is grammar-specific. The test set has already been inspected descriptively for cohort quality; do not use these results to tune architectures, thresholds or resource budgets. Record any amendment transparently.

Selection and external validity: the group-constrained, class-balanced sample is not representative of natural clone prevalence or all Python programs. Cross-split filtering removes only negatives in the recorded raw sample; historical filtering disproportionately reduces evaluation splits. Parser rejection also differs by split and length. The final predictive estimates will be conditional on an eligible common cohort; operational coverage must be reported separately on unfiltered candidates. Repeated snippets and pair/group dependencies make ordinary independent-row confidence intervals questionable; the planned group-aware uncertainty method must be specified and implemented. Group disjointness does not establish statistical independence within splits.

Reproducibility: the committed hashes and environment metadata are useful, but datasets and historical bytes are absent from the source archive. The Python lock was captured at acquisition, not independently verified against every later run. Binary hashes can vary with build environment; distinguish byte-identical reproduction from logically identical records. Timings are single-run, cache-dependent observations. Data licensing and redistribution rights are not established in the repository.

## Gates before training

1. Implement canonical AST and F12–F22, document resource bounds and validate coverage over the common cohort. No silent zero-fill or technical-error-as-negative labels.
2. Define and version the acceptable operational coverage criterion before model training; measure coverage on all candidates independently of exact/historical selection and record failures by class and length.
3. Verify integrity of final input/output hashes, label balance, exact/group separation, and normalized sensitivity after any cohort change. No refill. Version any deviations.
4. Verify permissions and provenance, complete human review or explicitly report unavailability, and preserve review rubric and agreement evidence if conducted.
5. Freeze final cohorts and feature order, vocabulary fitted on train only, preprocessing, seeds and experimental configuration. Do not select hyperparameters or thresholds on test.

## Paper mapping

Use `data-methodology.md` for Dataset and Methods, `dataset-results.md` for descriptive characterization and preprocessing attrition, `implementation-audit.md` for supplementary verification, and this document for Threats to Validity. Predictive results, efficiency comparisons and Pareto claims remain unsupported until experiments are run. Cite the upstream dataset revision and parser version; the handbook is an internal protocol, not a peer-reviewed reference.
