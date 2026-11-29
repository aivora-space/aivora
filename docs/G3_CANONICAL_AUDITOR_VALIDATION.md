# G3.2 — Canonical Auditor Migration and Validation

## 1. Objective

The objective of G3.2 is to replace the historical dataset
auditing implementation with a canonical extraction interface
based on the validated Sovereign Engine V2 libraries.

The migration establishes a shared representation boundary
between experimental dataset preparation and the canonical
Rust implementation.

This checkpoint does not modify the experimental dataset,
freeze the final cohort or initiate model training.

## 2. Baseline preservation

The historical dataset auditing implementation remains
independently preserved under rust/representation.

The historical Python audit client and dataset processing
scripts remain unchanged.

Existing dataset manifests, configuration files, baseline
artifacts and historical reports remain preserved.

The previously validated G0 and G1 canonical libraries
remain unchanged.

Local dataset files are excluded from Git tracking.

## 3. Canonical implementation

The new application is located at:

    feature-extraction/aivora-sovereign-engine/apps/aivora-extractor

The application delegates lexical compatibility analysis
to aivora-lexer and structural compatibility analysis
to aivora-ast.

No independent lexer, Python parser or structural projection
algorithm was introduced.

The application does not execute submitted source code.

## 4. Extraction protocol

The communication contract is defined by EXTRACTOR-01,
protocol version 1.

The implemented operation is audit.

The protocol reserves features and tokens for subsequent
implementation stages.

Communication uses UTF-8 JSON Lines over standard input
and standard output.

Request correlation identifiers, response measurements and
error classifications are explicitly represented.

The Python client independently validates the response
contract before accepting audit results.

## 5. Canonical lexical auditing

The lexical auditor uses the canonical LEX-01 tokenizer.

The audit produces original source byte count, normalized
token count, exact SHA-256 and normalized SHA-256 fingerprints.

The normalized fingerprint serializes each normalized token
as its unsigned 64-bit little-endian byte length followed
by its token bytes.

Six independently generated synthetic Python fixtures
validate the fingerprint serialization mechanism.

Fixture regeneration produces byte-identical results.

Historical and canonical normalized fingerprints are
not considered interchangeable.

## 6. Canonical structural auditing

Structural compatibility is evaluated using AST-01.

The source must successfully complete Python syntax parsing
and canonical AST projection.

The audit records canonical node count and maximum depth.

The root node is included in the node count and has depth zero.

Structural failures preserve completed lexical measurements.

Successful auditing requires both lexical and structural
compatibility.

Structural compatibility does not establish semantic
equivalence or runtime correctness.

## 7. Error classification

The protocol distinguishes four categories:

- Protocol errors.
- Compatibility errors.
- Resource errors.
- Internal errors.

Unknown library error variants are classified as internal
failures.

Internal and resource failures must not be converted into
ordinary dataset compatibility rejections.

Syntax diagnostics avoid exposing parser-generated source
fragments.

## 8. Transport boundaries

The maximum encoded request size is 524288 bytes.

The maximum encoded response size is 8192 bytes.

The maximum request identifier size is 128 UTF-8 bytes.

The maximum diagnostic detail size is 512 UTF-8 bytes.

Oversized request records are discarded until the next
record delimiter or end of input.

Responses are serialized into a bounded intermediate
buffer before emission.

Recoverable request errors do not terminate the process.

Input and output failures propagate as transport failures.

## 9. Python integration

The canonical Python client is maintained at:

    data-cleaning/scripts/canonical_audit_client.py

The client uses persistent subprocess communication through
non-blocking operating system pipes.

Request identifiers use exact source SHA-256 fingerprints.

The client independently verifies source byte counts,
correlation identifiers and available exact fingerprints.

The default research cache contains at most 4096 entries
and uses least recently used eviction.

Cache identity includes the executable fingerprint,
protocol version and source fingerprint.

The provisional communication timeout is two seconds.

Communication and response validation failures invalidate
the current worker session.

No additional external Python dependencies were introduced.

## 10. Dependency integrity

The canonical workspace previously contained 80 external
packages.

The extractor integration increased this inventory to 85.

All five introduced external packages matched the versions
and checksums present in the historical auditing workspace.

No previously validated external dependency was removed
or replaced during the migration.

The existing canonical libraries remained unchanged.

## 11. Verification results

| Verification | Result |
| --- | --- |
| Workspace debug tests | 1208 passed |
| Workspace release tests | 1208 passed |
| Failed tests | 0 |
| Ignored tests per profile | 2 |
| Test groups per profile | 29 |
| Extractor Rust tests per profile | 72 passed |
| Python integration tests | 18 passed |
| Cross-language constant comparisons | 7 passed |
| Independent lexical fixtures | 6 passed |

The complete workspace regression suite preserves the
1136 previously passing G0 and G1 tests and introduces
72 additional passing extractor tests.

Both existing ignored tests remain unchanged.

The extractor integration suite uses synthetic source code.

No experimental dataset examples are required.

## 12. Cross-language contract parity

The compiled Rust constants are compared with the Python
client configuration.

The validated contract values are:

| Constant | Value |
| --- | --- |
| PROTOCOL_VERSION | 1 |
| MAX_REQUEST_BYTES | 524288 |
| MAX_RESPONSE_BYTES | 8192 |
| MAX_ERROR_DETAIL_BYTES | 512 |
| MAX_SOURCE_BYTES | 65536 |
| MAX_CANONICAL_NODES | 65536 |
| MAX_CANONICAL_DEPTH | 256 |

All seven comparisons passed.

## 13. Executable verification

The release extractor was successfully compiled offline
using the pinned workspace lockfile.

Synthetic executable integration tests verified request
ordering, deterministic measurements, known fingerprints
and recovery following incompatible requests.

The manual Python integration demonstration produced five
audit results using four actual Rust requests and one
research cache hit.

The release executable fingerprint is preserved in the
checkpoint evidence.

The research extractor size is not treated as the final
production inference distribution size.

## 14. Development corrections

The implementation required corrections to non-exhaustive
Rust error matching and cross-language character escaping.

Final regression testing also identified three documentation
examples incorrectly interpreted as Rust doctests.

The examples were assigned their appropriate Markdown
languages without changing extraction algorithms.

The corrected full workspace regression suites completed
with zero failed tests.

Historical failure logs are retained in the local research
evidence directory.

## 15. Reproduction commands

From the canonical Rust workspace:

    cargo fmt --all -- --check
    cargo check --workspace --all-targets --locked --offline
    cargo test --workspace --locked --offline
    cargo test --workspace --release --locked --offline
    cargo clippy --workspace --all-targets --locked --offline -- -D warnings
    RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --locked --offline
    cargo build -p aivora-extractor --release --locked --offline

From the repository root:

    python -m unittest discover -s data-cleaning/tests -p test_canonical_audit_client.py -v
    python data-cleaning/tests/verify_canonical_contract.py

## 16. Limitations

The canonical extractor is not yet approved for bulk
experimental dataset processing.

Canonical projection limits do not guarantee bounded
parser execution time or memory consumption.

Pre-execution worker resource isolation, abnormal termination
handling and controlled recovery remain pending in G3.3.

The Python communication deadline is provisional and does
not constitute a complete operational isolation guarantee.

The research cache is not representative of production
inference performance.

The aivora-lexical dependency remains intentionally declared
for subsequent numerical feature extraction and currently
produces an unused dependency warning.

Numerical feature extraction and sequence encoding are not
implemented by the extractor at this checkpoint.

Dataset licensing, human label review, final cohort
construction and dataset freezing remain unresolved.

## 17. Conclusion

G3.2 establishes a validated canonical auditing interface
between the Sovereign Engine V2 libraries and the Python
dataset preparation pipeline.

The implementation preserves historical experimental evidence
and previously validated canonical components.

The synthetic validation checkpoint supports progression
to G3.3 operational worker isolation.

Bulk dataset processing and model training remain gated
by subsequent validation requirements.
