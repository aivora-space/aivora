# Aivora Sovereign Engine V2

Research implementation for supervised Python source-code similarity classification. The target is agreement with PoolC binary labels, not proof of plagiarism or semantic equivalence.

## Research status

This documentation describes source checkpoint `b0122f66f1deccbdb413e22b641b5588bb581714` on `4-validate-candidate-dataset`. Dataset acquisition, sampling, exact cleaning, lexical/parser validation, and normalized-overlap sensitivity construction have been implemented. The common experimental cohort remains provisional: 111,329 primary pairs and 111,236 sensitivity pairs. No V2 model has been trained or evaluated.

## Documentation

- [Data methodology](docs/data-methodology.md): provenance, sampling, cleaning and validation.
- [Dataset results](docs/dataset-results.md): descriptive results and denominators.
- [Research decisions and validity](docs/research-validity.md): rationale, limitations, open issues and release gates.
- [Implementation audit](docs/implementation-audit.md): source and evidence checks, reproducibility gaps.
- [Reproducibility](REPRODUCIBILITY.md): commands and artifacts.

The JSON reports under `data-cleaning/reports/` are the recorded experimental evidence. The local Parquet files and historical archive are not distributed in this repository. The protocol anticipates nine tabular models (three representations by three classifier families) and one Siamese CNN; this is planned work, not an experimental result.
