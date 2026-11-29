# Reproducing the phase-4 checkpoint

This is a reproduction recipe for the recorded implementation, not a claim that a fresh run was executed during documentation review.

## Environment and inputs

Use Linux/WSL2 x86-64, Python 3.12.3, Rust and Cargo 1.100.1 (pinned by `rust/representation/rust-toolchain.toml`). The acquisition lock is `data-cleaning/requirements.lock` (NumPy 2.5.5, PyArrow 26.0.1, huggingface_hub 2.5.0). Record actual versions when reproducing. Obtain the pinned PoolC revision and the verified historical prepared ZIP described in `docs/data-methodology.md`. The source archive does not include the latter or the Parquet files. Confirm data permissions first.

Use a fresh clone/worktree, not the current working dataset. The commands below remove an existing report directory **from the reproduction worktree only by moving it to a separate evidence directory**, because stage 04 refuses existing reports. Preserve the original committed evidence for comparison. Never run the recipe in a working directory containing irreplaceable data. Some scripts overwrite report JSONs; do not commit them as replacements for the original run without review.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r data-cleaning/requirements.lock
sha256sum -c baseline/v1/SHA256SUMS.txt
python data-cleaning/scripts/01_acquire.py
python data-cleaning/scripts/02_audit_raw.py
python data-cleaning/scripts/03_partition_candidates.py
```

Set `HISTORICAL_ZIP` to the absolute path to the authorized historical archive. In the fresh reproduction worktree:

```bash
mkdir -p ../aivora-reproduction-original-reports
mv data-cleaning/reports/cleaning_v1 ../aivora-reproduction-original-reports/
python data-cleaning/scripts/04_clean_candidates.py --historical-zip "$HISTORICAL_ZIP"
cd rust/representation
cargo test --locked
cargo build --release --locked --bin dataset-audit
cd ../..
python data-cleaning/scripts/05_validate_candidates.py
python data-cleaning/scripts/06_audit_leakage.py
python data-cleaning/scripts/07_build_sensitivity.py
python data-cleaning/scripts/08_dataset_statistics.py
python data-cleaning/scripts/09_prepare_label_audit.py
cp data-cleaning/data/interim/poolc_syntax_v2/validation_manifest.json data-cleaning/reports/validation_v2/
python data-cleaning/scripts/10_checkpoint_dataset.py
```

The reproduction command assumes the historical path exists and that the evidence destination does not already contain `cleaning_v1`. If an output directory exists or a stage fails, stop and inspect; do not delete partial evidence blindly. Keep stage inputs and outputs separate. The official upstream validation split must remain unused.

## Expected logical outputs

130,000 candidates; 121,547 exact-cleaned; 111,329 primary and 111,236 sensitivity pairs. Zero exact/group/pair intersections in primary and zero normalized intersections in sensitivity. Both classes must remain in each partition. The human review file is local and blinded, with a separate key. Check the output manifests and compare counts and logical row identities to the original reports. Timestamps, runtime measurements and build/output binary hashes may vary; investigate any unexpected difference. The phase-4 checkpoint is not a training-ready final freeze.

## Evidence retention

Preserve raw revision, group assignment, original manifests, rejection logs, script and lock hashes, final feature schema and future experiment configuration. Keep local source data and review files outside Git unless permission has been established. Store logs for each new run with commit and environment identifiers. A full reproduction requires authorized access to both upstream and historical inputs.

## Independent Integrity Verification

After generating the provisional dataset checkpoint, run:

    python data-cleaning/scripts/11_verify_integrity.py

The verifier compares artifact SHA-256 fingerprints and row counts
against the recorded experimental manifests.

The Phase 4 execution completed with 89 successful checks
and zero failures.

Evidence:
`data-cleaning/reports/validation_v2/integrity_report.json`.

## Operational Coverage Measurement

Run:

    python data-cleaning/scripts/12_measure_operational_coverage.py

This procedure evaluates lexical and syntactic compatibility across
all 130,000 original sampled candidates before experimental exclusions.

The original Rust auditor binary is verified against its recorded
SHA-256 fingerprint before processing.

Evidence:
`data-cleaning/reports/validation_v2/operational_coverage_report.json`.

Neither procedure modifies the experimental cohorts.
