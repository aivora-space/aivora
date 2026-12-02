//! Bounded persistent NDJSON transport.
//!
//! This module provides the native standard-stream communication
//! boundary used by the scientific orchestration framework.
//!
//! # Framing
//!
//! Each request and response consists of one UTF-8 JSON object
//! followed by a newline delimiter.
//!
//! Incoming record limits are enforced incrementally while
//! reading, before complete JSON deserialization.
//!
//! The reusable frame buffer never stores more than the maximum
//! permitted encoded record size.
//!
//! # Persistent Execution
//!
//! The worker processes one request at a time.
//!
//! Every successfully decoded request produces one response
//! unless a fatal application failure prevents completion.
//!
//! Every response is written completely and flushed before
//! the next request is processed.
//!
//! # Shutdown
//!
//! EOF at a record boundary is a successful shutdown.
//!
//! EOF inside an incomplete record is a fatal framing error.
//!
//! # Readiness
//!
//! Persistent execution emits readiness only when explicitly
//! requested by the caller.
//!
//! Probe execution emits the same readiness record and
//! performs no request processing.
//!
//! # External Watchdog
//!
//! Blocking standard-stream operations are intentional.
//!
//! Timeout enforcement, worker termination, process recovery,
//! and repeated warmup scheduling belong to the external
//! scientific orchestrator.
//!
//! # Timing Isolation
//!
//! Frame reading, JSON decoding, response serialization,
//! standard-stream writing, and flushing occur outside the
//! native predictive timing interval.

use std::io::{self, BufRead, Write};

use crate::error::{BenchmarkError, BenchmarkResult};
use crate::protocol::{MAX_RECORD_BYTES, Request};
use crate::worker::Worker;

// ================================================================
// Transport Resource Configuration
// ================================================================

/// Initial reusable frame-buffer reservation.
///
/// The buffer may grow when processing larger records, subject
/// to the canonical maximum encoded record size.
const INITIAL_FRAME_CAPACITY: usize = 16 * 1024;

// ================================================================
// Readiness and Initialization Probe
// ================================================================

/// Writes the verified worker readiness record.
///
/// The output contains exactly one complete NDJSON record.
/// The record is flushed before this operation returns.
///
/// This operation does not perform a prediction or read input.
///
/// # Errors
///
/// Returns a fatal application error when readiness metadata
/// cannot be serialized, written, or flushed.
pub fn write_ready<W>(worker: &Worker, output: &mut W) -> BenchmarkResult<()>
where
    W: Write,
{
    let record = worker.ready().encode()?;

    write_encoded(output, &record)
}

/// Writes the initialization-only probe response.
///
/// Probe mode uses exactly the same wire schema as the
/// persistent readiness handshake.
///
/// The caller must terminate successfully after this operation
/// without entering the persistent request loop.
///
/// # Errors
///
/// Returns a fatal application error when readiness metadata
/// cannot be serialized, written, or flushed.
pub fn write_probe<W>(worker: &Worker, output: &mut W) -> BenchmarkResult<()>
where
    W: Write,
{
    write_ready(worker, output)
}

// ================================================================
// Persistent Native Service
// ================================================================

/// Processes a persistent stream of scientific NDJSON requests.
///
/// The worker is initialized before entering this operation.
///
/// Every complete request is decoded, executed, serialized,
/// written, and flushed before processing another request.
///
/// Recoverable request failures are emitted as correlated
/// responses and do not terminate the loop.
///
/// Fatal decoding, framing, execution, serialization, or
/// standard-stream failures terminate the operation.
///
/// Readiness is deliberately excluded from this function.
/// The application entry point emits readiness separately
/// when the command-line configuration requests it.
///
/// # Errors
///
/// Returns a fatal application error if a request cannot be
/// processed safely or if transport operations fail.
pub fn serve<R, W>(
    worker: &Worker,
    input: &mut R,
    output: &mut W,
) -> BenchmarkResult<()>
where
    R: BufRead,
    W: Write,
{
    serve_with(input, output, |request| worker.execute(request)?.encode())
}

// ================================================================
// Internal Persistent Transport Loop
// ================================================================

/// Executes the reusable sequential transport loop.
///
/// The handler abstraction allows deterministic transport
/// regression testing without requiring trained model
/// artifacts or scientific datasets.
///
/// Production execution supplies the verified native worker
/// as the request handler.
///
/// The handler must return one complete encoded response.
/// Responses are generated exclusively through the canonical
/// protocol serializer.
fn serve_with<R, W, F>(
    input: &mut R,
    output: &mut W,
    mut handler: F,
) -> BenchmarkResult<()>
where
    R: BufRead,
    W: Write,
    F: FnMut(&Request) -> BenchmarkResult<Vec<u8>>,
{
    let mut frame = Vec::new();

    frame.try_reserve_exact(INITIAL_FRAME_CAPACITY.min(MAX_RECORD_BYTES))?;

    loop {
        // --------------------------------------------------------
        // Stage 1: bounded frame acquisition
        // --------------------------------------------------------

        if !read_record(input, &mut frame)? {
            // Clean EOF at a record boundary.
            return Ok(());
        }

        // --------------------------------------------------------
        // Stage 2: strict request decoding
        // --------------------------------------------------------

        let request = Request::decode(&frame)?;

        // --------------------------------------------------------
        // Stage 3: native execution and response encoding
        // --------------------------------------------------------

        let response = handler(&request)?;

        // --------------------------------------------------------
        // Stage 4: complete response publication
        // --------------------------------------------------------

        write_encoded(output, &response)?;

        // The request and response are released before the
        // next loop iteration.
        //
        // The frame buffer is reused without accumulating
        // previously processed records.
    }
}

// ================================================================
// Bounded NDJSON Frame Acquisition
// ================================================================

/// Reads exactly one complete newline-delimited record.
///
/// The provided frame buffer is cleared and reused.
///
/// The returned boolean distinguishes a complete record from
/// clean EOF at a record boundary.
///
/// The terminating newline is included in the encoded frame
/// size and in the resulting byte buffer.
///
/// Interrupted reads are retried.
///
/// # Errors
///
/// Returns a fatal application error when:
///
/// - Reading the input stream fails.
/// - The record exceeds the canonical size limit.
/// - EOF occurs before the newline delimiter.
/// - A fallible buffer reservation fails.
///
/// A partial or oversized record is never returned as a
/// successfully decoded request.
fn read_record<R>(input: &mut R, frame: &mut Vec<u8>) -> BenchmarkResult<bool>
where
    R: BufRead,
{
    frame.clear();

    loop {
        let available = match input.fill_buf() {
            Ok(bytes) => bytes,

            Err(error) if error.kind() == io::ErrorKind::Interrupted => {
                continue;
            }

            Err(error) => {
                return Err(BenchmarkError::InputIo(error));
            }
        };

        // --------------------------------------------------------
        // End-of-stream handling
        // --------------------------------------------------------

        if available.is_empty() {
            if frame.is_empty() {
                return Ok(false);
            }

            return Err(BenchmarkError::InvalidFrame(
                "EOF before NDJSON record delimiter",
            ));
        }

        // --------------------------------------------------------
        // Identify the next complete frame segment
        // --------------------------------------------------------

        let delimiter = available.iter().position(|&byte| byte == b'\n');

        let count = match delimiter {
            Some(index) => index + 1,
            None => available.len(),
        };

        // --------------------------------------------------------
        // Enforce the size limit before allocation or copying
        // --------------------------------------------------------

        let remaining = MAX_RECORD_BYTES - frame.len();

        if count > remaining {
            return Err(BenchmarkError::FrameTooLarge {
                maximum_bytes: MAX_RECORD_BYTES,
            });
        }

        let required = frame.len() + count;

        reserve_frame_capacity(frame, required)?;

        frame.extend_from_slice(&available[..count]);

        input.consume(count);

        // --------------------------------------------------------
        // Record completion
        // --------------------------------------------------------

        if delimiter.is_some() {
            return Ok(true);
        }

        // The record has reached the complete permitted size
        // without a delimiter.
        //
        // Any subsequent delimiter would necessarily exceed
        // the canonical encoded-record limit.
        if frame.len() == MAX_RECORD_BYTES {
            return Err(BenchmarkError::FrameTooLarge {
                maximum_bytes: MAX_RECORD_BYTES,
            });
        }
    }
}

// ================================================================
// Reusable Frame Capacity
// ================================================================

/// Reserves sufficient space for the next frame segment.
///
/// Requested capacity grows geometrically to avoid repeatedly
/// reallocating the buffer for large source fragments.
///
/// The requested capacity never exceeds the protocol limit.
///
/// Allocator-specific capacity rounding is not interpreted
/// as serialized input size.
fn reserve_frame_capacity(
    frame: &mut Vec<u8>,
    required: usize,
) -> BenchmarkResult<()> {
    if required > MAX_RECORD_BYTES {
        return Err(BenchmarkError::FrameTooLarge {
            maximum_bytes: MAX_RECORD_BYTES,
        });
    }

    if required <= frame.capacity() {
        return Ok(());
    }

    let target = frame
        .capacity()
        .saturating_mul(2)
        .max(required)
        .min(MAX_RECORD_BYTES);

    frame.try_reserve_exact(target - frame.len())?;

    Ok(())
}

// ================================================================
// Complete Record Publication
// ================================================================

/// Writes and immediately flushes an encoded protocol record.
///
/// Record serialization must have completed before entering
/// this operation.
///
/// Partial writes and interrupted writes are handled through
/// the standard `write_all` contract.
///
/// Interrupted flush operations are retried.
///
/// If a stream fails after a partial write, the worker must
/// terminate. Continuing would corrupt response framing.
///
/// A failed write cannot guarantee that the receiving process
/// observed no partial bytes.
fn write_encoded<W>(output: &mut W, record: &[u8]) -> BenchmarkResult<()>
where
    W: Write,
{
    output.write_all(record).map_err(BenchmarkError::OutputIo)?;

    loop {
        match output.flush() {
            Ok(()) => return Ok(()),

            Err(error) if error.kind() == io::ErrorKind::Interrupted => {
                continue;
            }

            Err(error) => {
                return Err(BenchmarkError::OutputIo(error));
            }
        }
    }
}

// ================================================================
// Regression Tests
// ================================================================

#[cfg(test)]
mod tests {
    use super::*;

    use std::io::{BufReader, Cursor, ErrorKind, Read};

    use aivora_engine::ExperimentId;
    use serde_json::{Value, json};

    use crate::error::RequestError;
    use crate::protocol::{Response, Timings};

    // ============================================================
    // Synthetic Protocol Fixtures
    // ============================================================

    fn request_record(pair_hash: &str, split: &str, run_id: &str) -> Vec<u8> {
        let value = json!({
            "schema_version": 1,
            "pair_hash": pair_hash,
            "split": split,
            "run_id": run_id,
            "code1": "x = 1",
            "code2": "y = 2"
        });

        let mut bytes = serde_json::to_vec(&value).unwrap();

        bytes.push(b'\n');

        bytes
    }

    fn fixture_record() -> Vec<u8> {
        request_record(&"ab".repeat(32), "primary_validation", "r01")
    }

    fn synthetic_response(request: &Request) -> BenchmarkResult<Vec<u8>> {
        // This is a transport fixture, not a real predictive
        // result or a scientific timing observation.
        let error = request
            .validate_policy()
            .err()
            .unwrap_or(RequestError::Inference);

        Response::failure(
            request,
            ExperimentId::E01,
            error,
            Timings::total_only(100),
        )
        .encode()
    }

    fn decode_records(bytes: &[u8]) -> Vec<Value> {
        assert!(bytes.is_empty() || bytes.ends_with(b"\n"),);

        bytes
            .split(|&byte| byte == b'\n')
            .filter(|record| !record.is_empty())
            .map(|record| serde_json::from_slice(record).unwrap())
            .collect()
    }

    // ============================================================
    // Bounded Frame Reading
    // ============================================================

    #[test]
    fn clean_eof_returns_no_record() {
        let mut input = Cursor::new(Vec::<u8>::new());
        let mut frame = Vec::new();

        assert!(!read_record(&mut input, &mut frame).unwrap(),);

        assert!(frame.is_empty());
    }

    #[test]
    fn one_complete_record_is_preserved() {
        let expected = fixture_record();

        let mut input = Cursor::new(&expected);
        let mut frame = Vec::new();

        assert!(read_record(&mut input, &mut frame).unwrap(),);

        assert_eq!(frame, expected);

        assert!(!read_record(&mut input, &mut frame).unwrap(),);
    }

    #[test]
    fn multiple_records_are_read_independently() {
        let mut input = Cursor::new(b"{\"first\":1}\n{\"second\":2}\n");

        let mut frame = Vec::new();

        assert!(read_record(&mut input, &mut frame).unwrap(),);

        assert_eq!(frame, b"{\"first\":1}\n");

        assert!(read_record(&mut input, &mut frame).unwrap(),);

        assert_eq!(frame, b"{\"second\":2}\n");

        assert!(!read_record(&mut input, &mut frame).unwrap(),);
    }

    #[test]
    fn records_can_span_multiple_input_buffers() {
        let original = fixture_record();

        let mut input = BufReader::with_capacity(3, Cursor::new(&original));

        let mut frame = Vec::new();

        assert!(read_record(&mut input, &mut frame).unwrap(),);

        assert_eq!(frame, original);
    }

    #[test]
    fn incomplete_record_at_eof_is_rejected() {
        let mut input = Cursor::new(b"{\"partial\":true}");

        let mut frame = Vec::new();

        assert!(matches!(
            read_record(&mut input, &mut frame),
            Err(BenchmarkError::InvalidFrame(_)),
        ));
    }

    #[test]
    fn exact_record_size_limit_is_accepted() {
        let mut original = vec![b'x'; MAX_RECORD_BYTES];

        original[MAX_RECORD_BYTES - 1] = b'\n';

        let mut input = BufReader::with_capacity(4096, Cursor::new(original));

        let mut frame = Vec::new();

        assert!(read_record(&mut input, &mut frame).unwrap(),);

        assert_eq!(frame.len(), MAX_RECORD_BYTES);
        assert_eq!(frame.last(), Some(&b'\n'));
    }

    #[test]
    fn record_above_size_limit_is_rejected() {
        let mut original = vec![b'x'; MAX_RECORD_BYTES + 1];

        original[MAX_RECORD_BYTES] = b'\n';

        let mut input = BufReader::with_capacity(4096, Cursor::new(original));

        let mut frame = Vec::new();

        assert!(matches!(
            read_record(&mut input, &mut frame),
            Err(BenchmarkError::FrameTooLarge {
                maximum_bytes: MAX_RECORD_BYTES,
            }),
        ));

        assert!(frame.len() <= MAX_RECORD_BYTES);
    }

    #[test]
    fn full_buffer_without_delimiter_is_rejected() {
        let original = vec![b'x'; MAX_RECORD_BYTES];

        let mut input = Cursor::new(original);
        let mut frame = Vec::new();

        assert!(matches!(
            read_record(&mut input, &mut frame),
            Err(BenchmarkError::FrameTooLarge { .. }),
        ));
    }

    #[test]
    fn oversized_segment_is_rejected_before_copying() {
        let mut input = Cursor::new(vec![b'x'; MAX_RECORD_BYTES + 1]);

        let mut frame = Vec::new();

        assert!(matches!(
            read_record(&mut input, &mut frame),
            Err(BenchmarkError::FrameTooLarge { .. }),
        ));

        assert!(frame.is_empty());
    }

    #[test]
    fn frame_storage_is_reused() {
        let mut input = Cursor::new(b"first\nx\n");

        let mut frame = Vec::with_capacity(128);

        let pointer = frame.as_ptr();

        assert!(read_record(&mut input, &mut frame).unwrap(),);

        assert_eq!(frame, b"first\n");

        assert!(read_record(&mut input, &mut frame).unwrap(),);

        assert_eq!(frame, b"x\n");

        assert_eq!(frame.as_ptr(), pointer);
    }

    #[test]
    fn empty_line_is_a_frame_but_not_a_valid_request() {
        let mut input = Cursor::new(b"\n");
        let mut frame = Vec::new();

        assert!(read_record(&mut input, &mut frame).unwrap(),);

        assert_eq!(frame, b"\n");
        assert!(Request::decode(&frame).is_err());
    }

    // ============================================================
    // Interrupted and Failed Input
    // ============================================================

    struct InterruptedReader {
        interrupted: bool,
        inner: Cursor<Vec<u8>>,
    }

    impl Read for InterruptedReader {
        fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
            self.inner.read(buffer)
        }
    }

    impl BufRead for InterruptedReader {
        fn fill_buf(&mut self) -> io::Result<&[u8]> {
            if !self.interrupted {
                self.interrupted = true;

                return Err(io::Error::from(ErrorKind::Interrupted));
            }

            self.inner.fill_buf()
        }

        fn consume(&mut self, amount: usize) {
            self.inner.consume(amount);
        }
    }

    #[test]
    fn interrupted_frame_reads_are_retried() {
        let original = fixture_record();

        let mut input = InterruptedReader {
            interrupted: false,
            inner: Cursor::new(original.clone()),
        };

        let mut frame = Vec::new();

        assert!(read_record(&mut input, &mut frame).unwrap(),);

        assert_eq!(frame, original);
    }

    struct FailingReader;

    impl Read for FailingReader {
        fn read(&mut self, _buffer: &mut [u8]) -> io::Result<usize> {
            Err(io::Error::from(ErrorKind::Other))
        }
    }

    impl BufRead for FailingReader {
        fn fill_buf(&mut self) -> io::Result<&[u8]> {
            Err(io::Error::from(ErrorKind::Other))
        }

        fn consume(&mut self, _amount: usize) {}
    }

    #[test]
    fn input_failure_is_preserved() {
        let mut frame = Vec::new();

        assert!(matches!(
            read_record(&mut FailingReader, &mut frame),
            Err(BenchmarkError::InputIo(_)),
        ));
    }

    // ============================================================
    // Partial Output and Flush Tracking
    // ============================================================

    #[derive(Default)]
    struct TrackingWriter {
        bytes: Vec<u8>,
        flush_offsets: Vec<usize>,
    }

    impl Write for TrackingWriter {
        fn write(&mut self, buffer: &[u8]) -> io::Result<usize> {
            // Intentionally simulate partial writes.
            let count = buffer.len().min(7);

            self.bytes.extend_from_slice(&buffer[..count]);

            Ok(count)
        }

        fn flush(&mut self) -> io::Result<()> {
            self.flush_offsets.push(self.bytes.len());

            Ok(())
        }
    }

    #[test]
    fn partial_writes_preserve_complete_record() {
        let mut output = TrackingWriter::default();

        let record = b"{\"status\":\"fixture\"}\n";

        write_encoded(&mut output, record).unwrap();

        assert_eq!(output.bytes, record);
        assert_eq!(output.flush_offsets, [record.len()]);
    }

    struct InterruptedWriter {
        inner: TrackingWriter,
        write_interrupted: bool,
        flush_interrupted: bool,
    }

    impl Write for InterruptedWriter {
        fn write(&mut self, buffer: &[u8]) -> io::Result<usize> {
            if !self.write_interrupted {
                self.write_interrupted = true;

                return Err(io::Error::from(ErrorKind::Interrupted));
            }

            self.inner.write(buffer)
        }

        fn flush(&mut self) -> io::Result<()> {
            if !self.flush_interrupted {
                self.flush_interrupted = true;

                return Err(io::Error::from(ErrorKind::Interrupted));
            }

            self.inner.flush()
        }
    }

    #[test]
    fn interrupted_writes_and_flushes_are_retried() {
        let mut output = InterruptedWriter {
            inner: TrackingWriter::default(),
            write_interrupted: false,
            flush_interrupted: false,
        };

        let record = b"{}\n";

        write_encoded(&mut output, record).unwrap();

        assert_eq!(output.inner.bytes, record);
        assert_eq!(output.inner.flush_offsets, [3]);
    }

    struct BrokenWriter;

    impl Write for BrokenWriter {
        fn write(&mut self, _buffer: &[u8]) -> io::Result<usize> {
            Err(io::Error::from(ErrorKind::BrokenPipe))
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn broken_output_pipe_is_fatal() {
        let error = write_encoded(&mut BrokenWriter, b"{}\n").unwrap_err();

        match error {
            BenchmarkError::OutputIo(source) => {
                assert_eq!(source.kind(), ErrorKind::BrokenPipe,);
            }

            other => panic!("unexpected error: {other:?}"),
        }
    }

    struct ZeroWriter;

    impl Write for ZeroWriter {
        fn write(&mut self, _buffer: &[u8]) -> io::Result<usize> {
            Ok(0)
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn zero_length_write_cannot_stall_transport() {
        let error = write_encoded(&mut ZeroWriter, b"{}\n").unwrap_err();

        match error {
            BenchmarkError::OutputIo(source) => {
                assert_eq!(source.kind(), ErrorKind::WriteZero,);
            }

            other => panic!("unexpected error: {other:?}"),
        }
    }

    struct FailingFlushWriter {
        bytes: Vec<u8>,
    }

    impl Write for FailingFlushWriter {
        fn write(&mut self, buffer: &[u8]) -> io::Result<usize> {
            self.bytes.extend_from_slice(buffer);

            Ok(buffer.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Err(io::Error::from(ErrorKind::BrokenPipe))
        }
    }

    #[test]
    fn flush_failure_is_not_reported_as_success() {
        let mut output = FailingFlushWriter { bytes: Vec::new() };

        assert!(matches!(
            write_encoded(&mut output, b"{}\n"),
            Err(BenchmarkError::OutputIo(_)),
        ));

        // A failed flush does not imply that no bytes were
        // written. The caller must terminate the worker.
        assert_eq!(output.bytes, b"{}\n");
    }

    // ============================================================
    // Persistent Transport Lifecycle
    // ============================================================

    #[test]
    fn empty_input_does_not_emit_unsolicited_output() {
        let mut input = Cursor::new(Vec::<u8>::new());

        let mut output = TrackingWriter::default();

        serve_with(&mut input, &mut output, |_| {
            panic!("unexpected request execution")
        })
        .unwrap();

        assert!(output.bytes.is_empty());
        assert!(output.flush_offsets.is_empty());
    }

    #[test]
    fn every_request_receives_one_flushed_response() {
        let first_hash = "ab".repeat(32);
        let second_hash = "cd".repeat(32);
        let third_hash = "ef".repeat(32);

        let mut records =
            request_record(&first_hash, "primary_validation", "r01");

        records.extend(request_record(
            &second_hash,
            "primary_validation",
            "r02",
        ));

        records.extend(request_record(
            &third_hash,
            "primary_validation",
            "r03",
        ));

        let mut input = Cursor::new(records);
        let mut output = TrackingWriter::default();

        let mut calls = 0;

        serve_with(&mut input, &mut output, |request| {
            calls += 1;

            synthetic_response(request)
        })
        .unwrap();

        assert_eq!(calls, 3);
        assert_eq!(output.flush_offsets.len(), 3);

        let responses = decode_records(&output.bytes);

        assert_eq!(responses.len(), 3);

        for (index, expected_hash) in [first_hash, second_hash, third_hash]
            .into_iter()
            .enumerate()
        {
            assert_eq!(responses[index]["pair_hash"], expected_hash,);

            assert_eq!(responses[index]["run_id"], format!("r0{}", index + 1),);

            let offset = output.flush_offsets[index];

            assert_eq!(output.bytes[offset - 1], b'\n',);
        }
    }

    #[test]
    fn warmup_and_validation_use_same_transport_loop() {
        let mut records =
            request_record(&"ab".repeat(32), "primary_train", "r00");

        records.extend(request_record(
            &"cd".repeat(32),
            "primary_validation",
            "r01",
        ));

        let mut input = Cursor::new(records);
        let mut output = TrackingWriter::default();

        let mut warmup_flags = Vec::new();

        serve_with(&mut input, &mut output, |request| {
            warmup_flags.push(request.is_warmup());

            synthetic_response(request)
        })
        .unwrap();

        assert_eq!(warmup_flags, [true, false]);
        assert_eq!(decode_records(&output.bytes).len(), 2);
    }

    #[test]
    fn correlated_policy_failure_does_not_stop_worker() {
        let mut records =
            request_record(&"ab".repeat(32), "primary_test", "r01");

        records.extend(fixture_record());

        let mut input = Cursor::new(records);
        let mut output = TrackingWriter::default();

        serve_with(&mut input, &mut output, synthetic_response).unwrap();

        let responses = decode_records(&output.bytes);

        assert_eq!(responses.len(), 2);

        assert_eq!(responses[0]["error_code"], "BENCHMARK_FORBIDDEN_SPLIT",);

        assert_eq!(responses[0]["status"], "error");

        assert_eq!(responses[1]["error_code"], "ENGINE_INFERENCE",);
    }

    #[test]
    fn malformed_record_terminates_without_fake_response() {
        let mut input = Cursor::new(b"{invalid-json}\n");

        let mut output = TrackingWriter::default();

        let error = serve_with(&mut input, &mut output, |_| {
            panic!("invalid request reached handler")
        })
        .unwrap_err();

        assert!(matches!(error, BenchmarkError::JsonDecode(_),));

        assert!(output.bytes.is_empty());
    }

    #[test]
    fn invalid_identity_never_reaches_worker() {
        let mut input =
            Cursor::new(request_record("invalid", "primary_validation", "r01"));

        let mut output = TrackingWriter::default();

        assert!(matches!(
            serve_with(&mut input, &mut output, |_| panic!(
                "invalid identity reached handler"
            ),),
            Err(BenchmarkError::InvalidFrame(_)),
        ));

        assert!(output.bytes.is_empty());
    }

    #[test]
    fn fatal_frame_preserves_previous_complete_responses() {
        let mut records = fixture_record();

        records.extend_from_slice(b"{invalid-json}\n");
        records.extend(fixture_record());

        let mut input = Cursor::new(records);
        let mut output = TrackingWriter::default();

        let mut calls = 0;

        assert!(
            serve_with(&mut input, &mut output, |request| {
                calls += 1;

                synthetic_response(request)
            },)
            .is_err()
        );

        assert_eq!(calls, 1);
        assert_eq!(decode_records(&output.bytes).len(), 1);
        assert_eq!(output.flush_offsets.len(), 1);
    }

    #[test]
    fn fatal_handler_failure_stops_request_processing() {
        let mut records = fixture_record();

        records.extend(fixture_record());

        let mut input = Cursor::new(records);
        let mut output = TrackingWriter::default();

        let mut calls = 0;

        let error = serve_with(&mut input, &mut output, |_| {
            calls += 1;

            Err(BenchmarkError::InvalidTiming("fixture timing failure"))
        })
        .unwrap_err();

        assert!(matches!(error, BenchmarkError::InvalidTiming(_),));

        assert_eq!(calls, 1);
        assert!(output.bytes.is_empty());
    }

    #[test]
    fn output_failure_prevents_next_request_execution() {
        let mut records = fixture_record();

        records.extend(fixture_record());

        let mut input = Cursor::new(records);
        let mut output = BrokenWriter;

        let mut calls = 0;

        assert!(matches!(
            serve_with(&mut input, &mut output, |request| {
                calls += 1;

                synthetic_response(request)
            },),
            Err(BenchmarkError::OutputIo(_)),
        ));

        assert_eq!(calls, 1);
    }
}
