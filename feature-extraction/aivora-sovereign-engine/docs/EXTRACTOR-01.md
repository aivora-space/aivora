# EXTRACTOR-01 — Canonical Dataset Extraction Protocol

## 1. Purpose

EXTRACTOR-01 defines the versioned communication boundary between
the canonical Rust extraction engine and external dataset
processing tools.

The extractor consumes source code and produces deterministic
compatibility measurements, numerical representations and
normalized token representations.

The extractor does not execute submitted source code.

## 2. Implementation ownership

The extractor belongs to the canonical Sovereign Engine workspace.

Canonical lexical operations are delegated to aivora-lexer and
aivora-lexical.

Canonical structural operations are delegated to aivora-ast.

Mathematical operations remain delegated to aivora-math.

No independent lexer, parser, structural projection or numerical
feature algorithm shall be introduced by the extractor.

## 3. Protocol identity

Protocol identifier: EXTRACTOR-01

Protocol version: 1

Transport: UTF-8 JSON Lines.

Each request occupies exactly one line.

Each successfully consumed request produces exactly one response
unless an unrecoverable transport or process failure occurs.

Responses are flushed after serialization.

Standard output is reserved for protocol responses.

Diagnostic messages must not contaminate standard output.

## 4. Operations

The protocol reserves three operations:

- audit: single-source compatibility and fingerprint measurement.
- features: pairwise numerical feature extraction.
- tokens: canonical normalized token extraction.

The initial implementation supports audit only.

Unsupported operations must not be silently interpreted as audit.

The features and tokens operations require additional
implementation and validation before being advertised as supported.

## 5. Audit request

The audit request contains:

- version: integer protocol version.
- operation: audit.
- id: nonempty request correlation identifier.
- source: UTF-8 source string.

Unknown protocol versions must be rejected.

Malformed requests must produce structured protocol errors
whenever transport recovery is possible.

## 6. Audit response

The audit response contains:

- version: integer protocol version.
- operation: operation identifier.
- id: request correlation identifier or null.
- valid: boolean canonical compatibility result.
- byte_count: original UTF-8 source size in bytes.
- token_count: normalized token count or null.
- exact_sha256: exact source fingerprint or null.
- normalized_sha256: canonical token fingerprint or null.
- ast_node_count: canonical structural node count or null.
- ast_max_depth: canonical maximum structural depth or null.
- error_code: stable error identifier or null.
- error_detail: diagnostic text or null.

The validity field is true only when all required lexical and
structural compatibility checks succeed.

Successful audit responses must contain all required measurements
and fingerprints.

Failed responses may retain measurements from completed stages.

No rejected source shall be interpreted as a successful audit.

## 7. Canonical audit order

The extractor validates the source boundary using aivora-lexer.

The extractor tokenizes the source using LEX-01.

An empty lexical representation is rejected.

The exact source fingerprint is computed from the original
unmodified UTF-8 bytes.

The normalized fingerprint is computed from the canonical
normalized token sequence.

Structural compatibility is evaluated through the AST-01
canonical module projection.

Canonical node count and maximum depth are obtained from the
projected tree.

No independent structural traversal is permitted.

## 8. Exact source fingerprint

Algorithm: SHA-256.

Input: original UTF-8 source bytes without transformations.

Encoding: lowercase hexadecimal, exactly 64 characters.

The source must not be reformatted, normalized or otherwise
modified before exact fingerprint computation.

## 9. Normalized token fingerprint

Algorithm: SHA-256.

Input: ordered LEX-01 normalized token bytes.

For each token, append its byte length as an unsigned 64-bit
little-endian integer, followed by the token bytes.

Concatenate the serialized tokens in their original order.

Do not include token separators, line wrappers or indentation
metadata beyond the normalized token sequence itself.

Encoding: lowercase hexadecimal, exactly 64 characters.

This preserves the historical fingerprint serialization method
while replacing the historical lexer with LEX-01.

Historical and canonical normalized fingerprints must not be
treated as interchangeable.

The lexical specification identifier and engine revision must
accompany persisted audit artifacts and cache metadata.

## 10. Structural compatibility

The canonical parser version is inherited from aivora-ast.

The canonical source size, node count and depth limits are
inherited from the validated libraries.

The extractor must not independently redefine these limits.

Successful syntax parsing alone does not establish structural
compatibility.

The source must successfully complete canonical AST projection.

## 11. Error contract

Errors are represented through stable machine-readable codes.

Source validation, lexical compatibility, structural compatibility
and protocol errors must remain distinguishable.

Diagnostic details are informational and are not stable
classification identifiers.

Allocation failures and internal invariant failures must not be
silently treated as ordinary unsupported source examples.

Transport failure, timeout and worker termination require
separate operational accounting.

Error details must be bounded before emission.

## 12. Resource boundaries

Source limits are inherited from the canonical libraries.

The JSON Lines transport requires an explicit maximum record size.

The encoded request limit must accommodate JSON escaping overhead
for valid bounded source strings.

Oversized records must not cause unbounded allocation.

Response size must also be bounded.

AST projection limits do not independently guarantee bounded
parser execution time or parser memory consumption.

External worker supervision, resource limits, timeout handling
and abnormal termination handling are required before bulk
dataset processing.

These operational guarantees are addressed in G3.3.

## 13. Reproducibility

For a fixed engine revision, specification version and request,
the compatibility result and canonical measurements must be
deterministic.

Protocol output must not include timestamps or machine-specific
paths in successful deterministic responses.

Research-only caching must include the source fingerprint and
canonical implementation identity.

Caching must not be assumed to represent production inference
performance.

## 14. Dataset integration

The original sampled candidates remain the operational coverage
measurement population.

The exact-clean dataset remains the input population for
experimental cohort construction.

Historical validation outputs must remain preserved.

Canonical outputs must be written to separate versioned
artifact directories.

The extractor must not change pair identifiers, labels or
assigned dataset partitions.

Source code and experimental metadata are not model features
unless explicitly permitted by the experimental specification.

## 15. G2 integration boundary

Audit operations do not require G2.

Initial numerical extraction may use existing canonical lexical
and structural feature APIs.

The final numerical representation must be checked against the
G2 representation contract.

Final sequence encoding requires the G2 vocabulary loader,
sequence encoder and masking implementation.

The final vocabulary is constructed exclusively from the
eligible training partition in G3.

## 16. Acceptance criteria

The audit implementation must demonstrate:

- Correct canonical lexical delegation.
- Correct canonical structural delegation.
- Deterministic source and normalized fingerprints.
- Correct handling of empty and oversized sources.
- Correct handling of invalid Python syntax.
- Correct structural limit enforcement.
- Stable structured error responses.
- Request correlation preservation.
- JSON Lines streaming compatibility.
- Bounded transport handling.
- Synthetic integration tests.
- Historical evidence preservation.

Bulk processing remains prohibited until operational worker
supervision has been implemented and validated.

## 17. Protocol version 1 implementation profile

The maximum encoded request record size is 524288 bytes,
excluding the line delimiter.

The maximum encoded audit response record size is 8192 bytes,
excluding the line delimiter.

Request identifiers must contain between 1 and 128 UTF-8 bytes
and must not contain control characters.

Diagnostic details are limited to 512 UTF-8 bytes without
splitting Unicode characters.

The response includes an additional error_category field.

Supported error categories are:

- protocol
- compatibility
- resource
- internal

The error_category field is null when no error is present.

Unrecognized request fields are rejected.

The operation field in a response may be null when the
requested operation cannot be recognized.

Malformed requests do not echo arbitrary source data or
unvalidated correlation identifiers.

A valid request identifier is preserved when rejecting an
unsupported protocol version or operation.

The response version identifies the implemented protocol
version rather than an unsupported requested version.

The request byte limit is checked before JSON deserialization.

The streaming layer must independently enforce record bounds
before allocating complete request records.

The audit response byte limit must be enforced during
response serialization in the streaming layer.

These transport limits are distinct from the canonical source
and structural limits.

## 18. Combined canonical audit semantics

The audit operation evaluates lexical compatibility before
structural compatibility.

A lexical failure prevents subsequent structural processing.

A structural failure preserves successfully completed lexical
measurements and fingerprints.

Structural measurements are populated only after successful
canonical module projection.

The valid field is true only after both canonical stages
complete successfully.

The canonical root node is included in the node count.

Canonical tree depth uses the root-at-zero convention.

Unexpected library error variants are classified as internal
errors rather than source incompatibilities.

Syntax rejection diagnostics use a generic bounded message
without exposing parser-generated source fragments.

The combined audit function accepts a previously validated
request. Protocol decoding and transport validation remain
the responsibility of the protocol and streaming layers.

Successful structural auditing does not constitute evidence
of semantic equivalence or runtime correctness.

## 19. Bounded streaming transport

The transport accepts JSON objects encoded as UTF-8.

JSON arrays are not valid request objects.

Records are separated by LF bytes.

CRLF records are accepted through JSON whitespace handling.
The CR byte counts toward the encoded record size.

A final nonempty record without a trailing LF is accepted
at end of input.

An empty record produces an invalid_request response.

The streaming reader retains at most the configured maximum
request record size.

Oversized records are discarded until the next LF or EOF.

Each discarded oversized record produces one structured
request_too_large response.

The extractor then resumes processing subsequent records.

Responses are serialized into a bounded intermediate buffer
before being written to standard output.

An oversized serialized response is treated as an unrecoverable
transport failure rather than emitting a partial JSON record.

Each complete response is terminated by LF and flushed.

Recoverable request and source failures do not terminate
the streaming process.

Input and output failures terminate the process with a
nonzero exit status.

An external supervisor remains necessary to enforce wall-clock
deadlines and handle abnormal worker termination.

## 20. Synthetic integration verification

The transport verification suite includes direct boundary
tests for bounded response serialization.

Response serialization failures must not emit incomplete
JSON records to the output stream.

Synthetic reader, writer and flush failures verify that
transport errors propagate to the caller.

Executable integration tests launch the compiled application
using operating system pipes.

These tests verify request ordering, deterministic responses,
known fingerprints, invalid UTF-8 rejection and recovery
following incompatible source requests.

All integration fixtures contain synthetic source code.

No experimental dataset records are required by the
integration verification suite.

These tests do not replace external process supervision
or operational resource exhaustion testing.

## 21. Canonical Python client integration

The canonical Python client communicates with the extractor
through persistent non-blocking operating system pipes.

Only one request is outstanding at any given time.

Request identifiers use the exact source SHA-256 fingerprint.

The Python client independently verifies the source byte count,
request correlation identifier and exact source fingerprint.

The response schema, error classification and measurement
boundaries are validated before accepting an audit result.

The research cache uses the extractor binary fingerprint,
protocol version and exact source fingerprint as its key.

The cache is bounded by entry count and uses least recently
used eviction.

Cached response dictionaries are copied before exposure
to callers.

Compatibility rejections may be cached.

Protocol, resource, internal and transport failures are not
cached as compatibility results.

Communication deadlines cover request transmission and
response reception.

A failed exchange invalidates the current worker session.

The client terminates the worker when a communication or
response validation failure occurs.

The client does not yet implement pre-execution process
resource isolation or automatic worker recovery.

Sources that cannot fit within the encoded transport limit
are rejected at the client boundary rather than silently
classified as unsupported source examples.

The client mirrors the canonical source and structural
limits for response validation. These mirrored constants
must remain consistent with the canonical Rust libraries.

The client must not be used for bulk dataset processing
until G3.3 operational isolation has been implemented
and validated.

## 22. Cross-language contract verification

The Python client mirrors selected protocol and representation
constants for response validation.

A dedicated Rust integration test exports the effective compiled
constant values.

An independent Python verification script compares those values
against the client configuration.

The verification covers the protocol version, request and response
transport limits, diagnostic size limit, canonical source size,
canonical structural node count and canonical structural depth.

A mismatch constitutes a failed integration checkpoint.

Mirrored constants must not diverge silently from the canonical
implementation.
