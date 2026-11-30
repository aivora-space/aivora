# ISOLATION-01 — Operational Worker Isolation

## 1. Purpose

The research extractor must operate under explicit process
resource restrictions before bulk dataset processing.

Resource isolation is external to the canonical Rust libraries.

## 2. Execution policy

The supervised worker is launched through Linux prlimit.

Resource limits are applied before execution of the extractor.

The provisional configuration is:

| Parameter | Value |
| --- | --- |
| Address space | 536870912 bytes |
| Stack | 8388608 bytes |
| Core dump | 0 bytes |
| Request deadline | 2 seconds |
| Outstanding requests | 1 |
| Automatic retries | 0 |
| Research cache | 4096 entries |

Address space limits are not equivalent to resident memory limits.

The request deadline covers communication with an active
worker and does not include all supervisor overhead.

The worker lifecycle does not rely on cumulative CPU limits.

## 3. Result classification

Successful canonical audits produce compatible outcomes.

Canonical input rejections produce incompatible outcomes.

Timeouts, abnormal worker termination and recoverable
communication failures produce operational failure outcomes.

Internal implementation and protocol consistency failures
terminate the supervised session.

Operational failures must not be interpreted as confirmed
source incompatibilities.

## 4. Worker recovery

An operationally failed worker is retired.

The failed request is not automatically repeated.

A subsequent request may start a replacement worker.

Caches are scoped to individual worker sessions.

Worker exit status is recorded when observed before
supervisor-initiated termination.

An unavailable return code remains unknown.

A signal alone does not establish memory exhaustion.

## 5. Source preflight

The supervisor independently computes the UTF-8 byte count
and exact source SHA-256 fingerprint.

Sources exceeding the canonical source byte limit are
rejected before JSON serialization.

Such rejections are explicitly attributed to supervisor
preflight rather than extractor execution.

The canonical byte limit remains defined by LEX-01.

## 6. Reproducibility

The supervisor records the extractor binary fingerprint
at session initialization.

Worker replacement verifies that the executable fingerprint
has not changed.

Research statistics distinguish audit calls, actual Rust
requests, cache hits, compatibility rejections, operational
failures and worker lifecycle events.

Operational settings must be recorded alongside future
coverage results.

## 7. Limitations

Resource isolation does not constitute a complete
security sandbox.

The supervisor is designed for sequential requests
within a single controlling thread.

The operational configuration remains provisional
until synthetic resource validation is completed.

Bulk dataset processing remains prohibited until the
G3.3 validation checkpoint is satisfied.
