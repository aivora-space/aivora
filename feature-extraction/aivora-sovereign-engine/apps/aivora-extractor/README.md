# Aivora Extractor

Canonical dataset extraction and auditing application for the
Aivora Sovereign Engine V2.

## Purpose

The extractor provides a versioned JSON Lines interface between
the canonical Rust engine and external dataset processing tools.

Lexical and structural operations are delegated to the validated
canonical libraries.

Submitted source code is never executed.

## Architecture

| Component | Responsibility |
| --- | --- |
| protocol | Typed requests, responses and error classification |
| audit | Canonical lexical and structural compatibility |
| stream | Bounded JSON Lines transport |
| main | Executable entry point |

## Protocol

Protocol identifier: EXTRACTOR-01.

Protocol version: 1.

Transport: UTF-8 JSON Lines.

The complete specification is maintained at the workspace level
in docs/EXTRACTOR-01.md.

## Operation availability

| Operation | Status |
| --- | --- |
| audit | Implemented and validated |
| features | Planned |
| tokens | Planned |

## Build

Run the following command from the workspace root:

```bash
cargo build -p aivora-extractor --release --locked --offline
```

## Example request

```json
{"version":1,"operation":"audit","id":"example","source":"x = 1"}
```

## Audit measurements

The audit operation produces:

- Original UTF-8 source byte count.
- Canonical normalized token count.
- Exact source SHA-256 fingerprint.
- Canonical normalized token SHA-256 fingerprint.
- Canonical structural node count.
- Canonical maximum structural depth.
- Compatibility result.
- Structured error classification.

## Error classification

The protocol distinguishes four failure categories:

- Protocol.
- Compatibility.
- Resource.
- Internal.

Structural rejection preserves completed lexical measurements.

Resource and internal failures must not be interpreted as
ordinary source incompatibilities.

## Python integration

The canonical Python client is maintained in:

`data-cleaning/scripts/canonical_audit_client.py`

The client provides persistent subprocess communication,
response validation, independent exact fingerprint verification,
communication deadlines and bounded research-only caching.

The historical Python auditor remains independently preserved.

## Verification

The G3.2 checkpoint contains 72 Rust tests, validated in both
debug and release configurations, and 18 Python integration tests.

All extractor integration fixtures are synthetic.

## Limitations

The extractor is a research dataset preparation application.

It is not the final production inference executable.

Canonical AST projection limits do not guarantee bounded parser
execution time or memory consumption.

Bulk experimental dataset processing remains prohibited until
G3.3 operational worker isolation has been implemented and
validated.

No experimental models have been trained by this application.
