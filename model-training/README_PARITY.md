# Canonical validation parity integration

Copy the contents of this archive into `model-training/`. It replaces
`src/dataset.py`, `src/select_models.py` and `src/verify_parity.py`, and adds
transport, reference, comparison and test modules. Existing native exporter,
migration code, model definitions, training data and deployment files stay intact.
The inventory pins the original G4 reference files and canonical migrated models.

Run from model-training:

    PYTHONPATH=src .venv-macos/bin/python -m pytest -q tests/test_parity_protocol.py tests/test_parity_comparison.py
    PYTHONPATH=src .venv-macos/bin/python src/verify_parity.py --binary ../feature-extraction/aivora-sovereign-engine/target/release/aivora-parity

Requires original committed freeze manifest at docs/evidence/g3/final/dataset_freeze.json,
validation-only imported data, runs, deployment-canonical and the release executable.
Report is parity_report_canonical.json; use --output for a fresh filename on retries.
No retraining, threshold optimization or test split access. Do not execute the old
stabilize_threshold.py against canonical artifacts. A failure must be investigated,
not hidden by relaxing tolerances. CPU/CUDA and scikit-learn version differences
can cause failures; preserve and report them. This script compares frozen inputs,
not end-to-end source feature extraction or additional symmetry fixtures.
