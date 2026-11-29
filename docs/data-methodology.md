# Dataset methodology — phases 1–4

Source checkpoint: `b0122f66f1deccbdb413e22b641b5588bb581714`. This document describes the implemented pipeline; it does not certify the final common cohort.

## Source and inventory

PoolC, [1-fold-clone-detection-600k-5fold](https://huggingface.co/datasets/PoolC/1-fold-clone-detection-600k-5fold), revision `c90e5302f9a4d306bacf278c08c043d5d7fa3e81`, is the sole candidate source. Only the official `train` shards were acquired; the official `val` split is reserved and unused. The study's train, validation and test splits are newly constructed subsets of official train. `01_acquire.py` enumerates nine complete, ordered training shards, checks schema and records file sizes, row counts and SHA-256 digests. `02_audit_raw.py` scans batches of 5,000 rows, verifies shard hashes and records labels, nulls, group relations, size flags and counts. The raw inventory contains 5,388,622 rows, equally split between labels 0 and 1, and 240 distinct group IDs. Each of `pair_id` and `question_pair_id` has 2,694,311 nulls; these fields are not treated as universal identifiers. The source file and zero-based source row provide provenance.

## Group partition and candidate sampling

`03_partition_candidates.py` sorts the 240 integer group IDs, permutes them using NumPy PCG64 seeded with 42, and assigns the first 168 to train, the next 36 to validation and the remaining 36 to test. This is a 70/15/15 **group** allocation, not a row allocation. Both groups of a row must belong to the same study split; 1,256,922 cross-split negatives were excluded before sampling. Within each split and binary label, reservoir sampling without replacement uses a single Python `random.Random(42)` instance shared across the six buckets, with fixed shard and row traversal order. The first k eligible rows fill a bucket; at subsequent eligible row n, a uniform integer in [0,n) replaces a reservoir position only if it is below k. Quotas per label are 50,000/7,500/7,500. All quotas were met. Retained candidates are ordered by source file and row before Zstandard Parquet writing. No replacement sampling after cleaning is permitted. See `config/group_assignment.json` and `reports/candidate_manifest.json` (paths in this document below `data-cleaning/` unless otherwise stated).

## Exact cleaning and historical exclusion

`04_clean_candidates.py` checks input manifests and provenance, group assignment, binary labels, string content, strict UTF-8 encoding, nonblank text and a maximum of 65,536 UTF-8 bytes per snippet. Text is not reformatted. For source bytes b, exact fingerprint H(b) = SHA-256(b). The unordered pair fingerprint is SHA-256 of the concatenation of the two sorted 32-byte binary snippet digests. Across all hashable candidate pairs with binary labels, conflicting labels for the same unordered pair trigger exclusion of all such occurrences. Within each split, the first eligible representative in source-file/source-row order is used. Historical and cross-split exclusions follow duplicate detection; precedence is train, validation, test. Only retained earlier-split snippets are used in the cross-split filter.

The historical archive is `proyecto_final_CNN.zip`, with nested `proyecto_final_CNN/poolc_prepared.zip`; the prepared ZIP can also be supplied directly. Its required SHA-256 is `66da6e71710a6eac7e9c92c1f3586500752c4e7c59660cf6e69fb88fe5582c25`. All three historical CSV splits are verified, including their original hashes, counts and labels: 2,100/450/450 rows and 5,532 unique snippets overall. Any exact historical snippet in new validation or test excludes the entire pair; training overlap is allowed. This addresses known exact historical overlap, not all prior exposure or semantic contamination.

## Rust representation validation

The frozen Rust V1 lexer is preserved unchanged in the V2 library (only module declarations were appended). It is byte-oriented and approximate: comments and whitespace are skipped in the flattened token stream, recognized keywords/operators are retained, other identifiers become `IDENT`, quoted strings become `STRING`, and recognized numbers become `NUMBER`. Its handling of Unicode, prefixes, f-strings, numeric grammar and indentation is not equivalent to the Python tokenizer. Indentation remains relevant to separate lexical features. The normalized fingerprint is SHA-256 of the concatenation, for every normalized token t in order, of its byte length encoded as an unsigned 64-bit little-endian integer followed by its bytes. It is not an AST or semantic hash.

`rust/representation/src/syntax.rs` invokes RustPython Parser 0.4.0 via `ast::Suite::parse`; it rejects blank or oversized sources, parse failures and empty modules. The JSONL auditor (`src/bin/dataset-audit.rs`) performs lexical audit first, then parsing. A pair is retained only if both snippets produce nonempty tokens and nonempty parseable suites. No source code is executed. Parse success does not imply successful compilation, runtime correctness or equivalence. Canonical AST projection and structural feature extraction are not yet implemented.

`rust_audit_client.py` starts one persistent Rust subprocess for the three splits, uses nonblocking pipes and JSONL, independently computes exact input hashes, validates response IDs and byte counts, and caches valid and invalid results by exact hash using an LRU capacity of 100,000. The timeout is two seconds per request exchange; Linux `RLIMIT_AS` limits virtual address space to 512 MiB. A process/transport error aborts the run rather than being labeled as invalid syntax. The limit is not an RSS measurement or a complete sandbox. No explicit AST depth/node limit exists yet. `05_validate_candidates.py` processes batches of 2,000, writes 18-column Parquet outputs and per-pair rejection logs, without refilling quotas. The four appended columns contain both token counts and both normalized hashes.

## Leakage and sensitivity

`06_audit_leakage.py` verifies validated Parquet digests against the validation manifest, requires both labels and unique pair hashes within each split, and tests cross-split group, exact snippet and pair hash intersections. Exact intersections must be zero. Normalized collisions are reported rather than removed from the primary cohort. `07_build_sensitivity.py` preserves train, removes validation rows sharing either normalized snippet with train, and removes test rows sharing either normalized snippet with train or retained validation. It verifies zero normalized intersections in the retained secondary cohort. No rows are replenished. This is a dataset-level sensitivity construction, not a completed model-level robustness experiment.

## Human label inspection

`09_prepare_label_audit.py` sorts validated train by pair hash, samples 50 rows from each label with Python Random(42), shuffles and creates a blinded 100-pair review file plus a separate answer key. Two independent reviewers are planned. Assess superficial resemblance, shared objective and ambiguity without execution; define a common rubric and report agreement (Cohen's kappa for appropriate categorical ratings) and discrepancies. Do not alter test labels. Zero reviewers have completed the audit; if unavailable, declare this explicitly rather than claiming validation.

## Evidence map

| Stage | Script | Recorded evidence |
|---|---|---|
| Acquisition | 01_acquire.py | dataset_manifest.json |
| Raw inspection | 02_audit_raw.py | raw_audit.json |
| Sampling | 03_partition_candidates.py | candidate_manifest.json, group_assignment.json |
| Exact cleaning | 04_clean_candidates.py | cleaning_v1/{cleaning_manifest,historical_manifest,leakage_report}.json; rejection_log.jsonl |
| Validation | 05_validate_candidates.py | validation_v2/validation_manifest.json |
| Overlap | 06_audit_leakage.py | validation_v2/leakage_report.json |
| Sensitivity | 07_build_sensitivity.py | validation_v2/sensitivity_report.json |
| Statistics | 08_dataset_statistics.py | validation_v2/dataset_statistics.json |
| Review sample | 09_prepare_label_audit.py | validation_v2/label_audit_manifest.json |
| Checkpoint | 10_checkpoint_dataset.py | validation_v2/dataset_checkpoint.json |
