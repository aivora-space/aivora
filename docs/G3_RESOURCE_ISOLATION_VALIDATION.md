# G3.3 — Operational Resource Isolation

## 1. Objective

This checkpoint establishes operational resource restrictions
for the canonical dataset auditing application.

The implementation preserves the validated LEX-01, AST-01
and EXTRACTOR-01 contracts.

## 2. Architecture

The supervised Python client extends the existing canonical
audit client without modifying the canonical Rust libraries.

Worker processes are launched through Linux prlimit.

Resource limits are applied before execution of the
extractor executable.

## 3. Operational policy

The isolation contract is defined by ISOLATION-01.

| Parameter | Value |
| --- | --- |
| Virtual address space | 512 MiB |
| Stack | 8 MiB |
| Core dump size | 0 bytes |
| Communication deadline | 2 seconds |
| Concurrent requests per worker | 1 |
| Automatic request retries | 0 |
| Research cache capacity | 4096 entries |

The communication deadline excludes supervisor initialization
and subsequent worker cleanup overhead.

Virtual address space is not equivalent to resident memory.

## 4. Outcome classification

The supervisor distinguishes compatible sources,
canonical compatibility rejections and operational failures.

Operational failures include communication timeouts,
abnormal worker termination and allocation failures.

Internal implementation failures and protocol inconsistencies
terminate the supervised session.

Process signals are recorded without assuming an
unverified underlying cause.

## 5. Worker lifecycle

Failed workers are retired and their resources released.

Failed requests are not automatically retried.

A subsequent request may initialize a replacement worker.

Research caches are scoped to individual worker sessions.

Executable fingerprints are checked during worker replacement.

## 6. Source preflight

Sources exceeding the canonical UTF-8 byte limit are
rejected before JSON serialization.

The rejection is explicitly attributed to supervisor
preflight rather than extractor execution.

The canonical source size limit remains unchanged.

## 7. Verification

| Verification | Result |
| --- | --- |
| Existing Python client tests | 18 passed |
| Supervisor integration tests | 29 passed |
| Total Python tests | 47 passed |
| Failed Python tests | 0 |
| Cross-language constant comparisons | 7 passed |
| Real worker resource limit comparisons | 3 passed |

Synthetic workers verify timeout enforcement, memory
allocation rejection, abnormal termination classification,
worker recovery and malformed response handling.

The synthetic memory tests use a 128 MiB address space
limit and attempt a larger allocation.

The synthetic deadline tests use a 500 millisecond deadline.

The actual extractor was verified under the default
512 MiB address space policy.

## 8. Reproducibility

The verification environment uses Linux x86_64 under WSL2,
Python 3.12.3 and util-linux prlimit 2.39.3.

The canonical extractor executable and workspace lockfile
remain unchanged from the G3.2 checkpoint.

Verification evidence is preserved under
docs/evidence/g3/isolation.

The G3.2 artifact manifest remains associated with its
historical commit.

The extended Python client is covered by the G3.3 manifest.

## 9. Limitations

Resource isolation is not a complete security sandbox.

Synthetic failure tests establish supervisor behavior but
do not establish operational coverage over PoolC.

Address space limits do not establish production RSS.

Communication deadlines do not establish production latency.

Worker exit classification may remain uncertain when
termination occurs before an exit status becomes observable.

The supervisor is intended for sequential requests.

Startup failures and uncommon transport failures require
explicit accounting during operational dataset evaluation.

Dataset licensing, human label review, cohort freezing
and model training remain separate requirements.

## 10. Conclusion

The synthetic operational isolation checkpoint establishes
the resource supervision mechanisms required to proceed
to controlled operational coverage evaluation in G3.4.

No experimental dataset records were processed during
the synthetic validation checkpoint.
