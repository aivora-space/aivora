//! Bounded local source-file ingestion.
//!
//! This module acquires source fragments from regular files
//! without executing, normalizing, or truncating their contents.
//!
//! # Resource Boundary
//!
//! Each source is limited to the canonical engine input size.
//!
//! The reader consumes at most one additional byte to detect
//! inputs exceeding that limit, including files whose size
//! changes after metadata inspection.
//!
//! # Ownership
//!
//! Source buffers are owned by [`SourceFiles`] and borrowed by
//! the native engine through a canonical source-pair view.
//!
//! # Validation Boundary
//!
//! File ingestion preserves original bytes. UTF-8 validation
//! and representation-specific acceptance remain the
//! responsibility of the native engine.
//!
//! # Filesystem Scope
//!
//! Regular-file checks follow symbolic links. The opened file
//! handle is checked again before reading.
//!
//! Portable standard-library operations do not establish an
//! atomic, race-free open of an untrusted filesystem path.
//!
//! This module is not an operating-system sandbox.

use std::fmt;
use std::fs::{self, File, Metadata};
use std::io::{self, Read};
use std::path::Path;

use aivora_engine::{MAX_SOURCE_BYTES, SourcePair, SourceSide};

use crate::error::{CliError, CliResult};

// ================================================================
// Source Ingestion Configuration
// ================================================================

/// Maximum number of bytes requested in one read operation.
const READ_BUFFER_BYTES: usize = 8 * 1024;

// ================================================================
// Owned Source Pair
// ================================================================

/// Owned local source fragments.
///
/// Each buffer contains at most the canonical maximum source
/// size.
///
/// The buffers preserve the exact bytes acquired from their
/// respective files.
///
/// Construction does not establish UTF-8 or syntactic validity.
pub struct SourceFiles {
    first: Vec<u8>,
    second: Vec<u8>,
}

impl SourceFiles {
    /// Acquires two local source files in their original order.
    ///
    /// Both paths must resolve to regular files.
    ///
    /// If the second acquisition fails, the first source buffer
    /// is released normally and no partial pair is returned.
    ///
    /// # Errors
    ///
    /// Returns a typed ingestion error when either source
    /// cannot be read or exceeds the canonical byte limit.
    pub fn load(first: &Path, second: &Path) -> CliResult<Self> {
        let first = read_source(first, SourceSide::First)?;

        let second = read_source(second, SourceSide::Second)?;

        Ok(Self { first, second })
    }

    /// Borrows the original first source bytes.
    #[must_use]
    pub fn first(&self) -> &[u8] {
        &self.first
    }

    /// Borrows the original second source bytes.
    #[must_use]
    pub fn second(&self) -> &[u8] {
        &self.second
    }

    /// Returns the first source size in encoded bytes.
    #[must_use]
    pub fn first_len(&self) -> usize {
        self.first.len()
    }

    /// Returns the second source size in encoded bytes.
    #[must_use]
    pub fn second_len(&self) -> usize {
        self.second.len()
    }

    /// Returns the combined acquired source size.
    #[must_use]
    pub fn total_bytes(&self) -> usize {
        self.first.len() + self.second.len()
    }

    /// Constructs a borrowed native source-pair view.
    ///
    /// No source copies, allocations, or text conversions are
    /// performed by this operation.
    ///
    /// The canonical engine must still validate the pair before
    /// representation extraction and predictive execution.
    #[must_use]
    pub fn as_pair(&self) -> SourcePair<'_> {
        SourcePair::new(self.first(), self.second())
    }

    /// Consumes the source pair and returns its owned buffers.
    #[must_use]
    pub fn into_parts(self) -> (Vec<u8>, Vec<u8>) {
        (self.first, self.second)
    }
}

impl fmt::Debug for SourceFiles {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("SourceFiles")
            .field("first_bytes", &self.first_len())
            .field("second_bytes", &self.second_len())
            .finish()
    }
}

// ================================================================
// Regular Source-File Acquisition
// ================================================================

/// Reads one local source file within the canonical size limit.
///
/// The path is inspected before opening to reject known
/// nonregular filesystem entries.
///
/// The opened handle is inspected independently to detect
/// changes between the initial metadata check and opening.
///
/// The final byte reader enforces the source limit regardless
/// of metadata accuracy.
///
/// # Errors
///
/// Returns a typed source-side failure when the file cannot be
/// opened, is nonregular, cannot be read, or exceeds the limit.
///
/// A fallible buffer reservation may return an allocation error.
pub fn read_source(path: &Path, side: SourceSide) -> CliResult<Vec<u8>> {
    let metadata =
        fs::metadata(path).map_err(|source| source_io(side, source))?;

    validate_metadata(&metadata, side)?;

    let mut file =
        File::open(path).map_err(|source| source_io(side, source))?;

    let metadata = file.metadata().map_err(|source| source_io(side, source))?;

    validate_metadata(&metadata, side)?;

    read_bounded(&mut file, side)
}

// ================================================================
// Metadata Validation
// ================================================================

fn validate_metadata(metadata: &Metadata, side: SourceSide) -> CliResult<()> {
    if !metadata.is_file() {
        return Err(CliError::SourceNotRegular { side });
    }

    if metadata.len() > MAX_SOURCE_BYTES as u64 {
        return Err(source_too_large(side));
    }

    Ok(())
}

// ================================================================
// Bounded Byte Acquisition
// ================================================================

/// Reads at most the permitted source size plus one sentinel byte.
///
/// The sentinel byte distinguishes an exact-limit source from
/// an oversized source without silently truncating either.
///
/// Interrupted reads are retried.
fn read_bounded<R>(reader: &mut R, side: SourceSide) -> CliResult<Vec<u8>>
where
    R: Read,
{
    let mut bytes = Vec::new();

    let mut buffer = [0_u8; READ_BUFFER_BYTES];

    loop {
        // An exact-limit source requires one additional read
        // to establish whether EOF has actually been reached.
        let remaining = MAX_SOURCE_BYTES + 1 - bytes.len();

        let requested = remaining.min(buffer.len());

        let count = match reader.read(&mut buffer[..requested]) {
            Ok(count) => count,

            Err(error) if error.kind() == io::ErrorKind::Interrupted => {
                continue;
            }

            Err(error) => {
                return Err(source_io(side, error));
            }
        };

        if count == 0 {
            return Ok(bytes);
        }

        // A custom reader must not report more bytes than the
        // supplied buffer can contain.
        if count > requested {
            return Err(source_io(
                side,
                io::Error::from(io::ErrorKind::InvalidData),
            ));
        }

        if count > MAX_SOURCE_BYTES - bytes.len() {
            return Err(source_too_large(side));
        }

        bytes.try_reserve(count)?;

        bytes.extend_from_slice(&buffer[..count]);
    }
}

// ================================================================
// Source-Side Error Construction
// ================================================================

fn source_io(side: SourceSide, source: io::Error) -> CliError {
    CliError::SourceIo { side, source }
}

fn source_too_large(side: SourceSide) -> CliError {
    CliError::SourceTooLarge {
        side,
        maximum_bytes: MAX_SOURCE_BYTES,
    }
}

// ================================================================
// Regression Tests
// ================================================================

#[cfg(test)]
mod tests {
    use super::*;

    use std::io::{Cursor, ErrorKind};
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    // ============================================================
    // Independent Temporary Filesystem Fixtures
    // ============================================================

    static NEXT_DIRECTORY: AtomicU64 = AtomicU64::new(0);

    struct FixtureDirectory {
        path: PathBuf,
    }

    impl FixtureDirectory {
        fn new() -> Self {
            loop {
                let id = NEXT_DIRECTORY.fetch_add(1, Ordering::Relaxed);

                let path = std::env::temp_dir().join(format!(
                    "aivora-cli-input-{}-{id}",
                    std::process::id(),
                ));

                match fs::create_dir(&path) {
                    Ok(()) => return Self { path },

                    Err(error) if error.kind() == ErrorKind::AlreadyExists => {
                        continue;
                    }

                    Err(error) => {
                        panic!("cannot create fixture: {error}");
                    }
                }
            }
        }

        fn write(&self, filename: &str, contents: &[u8]) -> PathBuf {
            let path = self.path.join(filename);

            fs::write(&path, contents).unwrap();

            path
        }
    }

    impl Drop for FixtureDirectory {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    // ============================================================
    // Byte Preservation
    // ============================================================

    #[test]
    fn bounded_reader_preserves_original_bytes() {
        let expected = b"x = 1\r\nprint(x)\n";

        let mut reader = Cursor::new(expected);

        let actual = read_bounded(&mut reader, SourceSide::First).unwrap();

        assert_eq!(actual, expected);
    }

    #[test]
    fn unicode_source_bytes_are_preserved() {
        let expected = "café = '日本語'\n".as_bytes();

        let mut reader = Cursor::new(expected);

        assert_eq!(
            read_bounded(&mut reader, SourceSide::First,).unwrap(),
            expected,
        );
    }

    #[test]
    fn empty_files_are_preserved_for_engine_validation() {
        let mut reader = Cursor::new(b"");

        assert!(
            read_bounded(&mut reader, SourceSide::First,)
                .unwrap()
                .is_empty(),
        );
    }

    #[test]
    fn invalid_utf8_is_not_replaced_during_ingestion() {
        let expected = [b'x', 0xff, b'\n'];

        let mut reader = Cursor::new(expected);

        assert_eq!(
            read_bounded(&mut reader, SourceSide::Second,).unwrap(),
            expected,
        );
    }

    // ============================================================
    // Canonical Size Boundary
    // ============================================================

    #[test]
    fn exact_source_limit_is_accepted() {
        let expected = vec![b'x'; MAX_SOURCE_BYTES];

        let mut reader = Cursor::new(&expected);

        let actual = read_bounded(&mut reader, SourceSide::First).unwrap();

        assert_eq!(actual, expected);
    }

    #[test]
    fn one_byte_above_limit_is_rejected() {
        let mut reader = Cursor::new(vec![b'x'; MAX_SOURCE_BYTES + 1]);

        let error = read_bounded(&mut reader, SourceSide::Second).unwrap_err();

        assert!(matches!(
            error,
            CliError::SourceTooLarge {
                side: SourceSide::Second,
                maximum_bytes: MAX_SOURCE_BYTES,
            },
        ));
    }

    #[test]
    fn reader_consumes_at_most_one_sentinel_byte() {
        let mut reader = Cursor::new(vec![b'x'; MAX_SOURCE_BYTES * 4]);

        assert!(read_bounded(&mut reader, SourceSide::First,).is_err());

        assert_eq!(reader.position(), MAX_SOURCE_BYTES as u64 + 1,);
    }

    #[test]
    fn byte_limit_is_independent_of_character_count() {
        let expected = "é".repeat(MAX_SOURCE_BYTES / 2);

        let mut reader = Cursor::new(expected.as_bytes());

        let actual = read_bounded(&mut reader, SourceSide::First).unwrap();

        assert_eq!(actual.len(), MAX_SOURCE_BYTES);
    }

    // ============================================================
    // Partial and Interrupted Reads
    // ============================================================

    struct PartialReader<R> {
        inner: R,
        maximum_chunk: usize,
    }

    impl<R: Read> Read for PartialReader<R> {
        fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
            let length = buffer.len().min(self.maximum_chunk);

            self.inner.read(&mut buffer[..length])
        }
    }

    #[test]
    fn partial_reads_preserve_complete_source() {
        let expected = b"def f(x):\n    return x * x\n";

        let mut reader = PartialReader {
            inner: Cursor::new(expected),
            maximum_chunk: 3,
        };

        let actual = read_bounded(&mut reader, SourceSide::First).unwrap();

        assert_eq!(actual, expected);
    }

    struct InterruptedReader {
        interrupted: bool,
        inner: Cursor<Vec<u8>>,
    }

    impl Read for InterruptedReader {
        fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
            if !self.interrupted {
                self.interrupted = true;

                return Err(io::Error::from(ErrorKind::Interrupted));
            }

            self.inner.read(buffer)
        }
    }

    #[test]
    fn interrupted_reads_are_retried() {
        let mut reader = InterruptedReader {
            interrupted: false,
            inner: Cursor::new(b"x = 1".to_vec()),
        };

        assert_eq!(
            read_bounded(&mut reader, SourceSide::First,).unwrap(),
            b"x = 1",
        );
    }

    struct FailingReader;

    impl Read for FailingReader {
        fn read(&mut self, _buffer: &mut [u8]) -> io::Result<usize> {
            Err(io::Error::from(ErrorKind::PermissionDenied))
        }
    }

    #[test]
    fn read_failure_preserves_source_identity() {
        let error =
            read_bounded(&mut FailingReader, SourceSide::Second).unwrap_err();

        assert!(matches!(
            error,
            CliError::SourceIo {
                side: SourceSide::Second,
                source,
            } if source.kind() == ErrorKind::PermissionDenied
        ));
    }

    struct InvalidCountReader;

    impl Read for InvalidCountReader {
        fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
            Ok(buffer.len() + 1)
        }
    }

    #[test]
    fn invalid_reader_count_is_rejected() {
        assert!(matches!(
            read_bounded(
                &mut InvalidCountReader,
                SourceSide::First,
            ),
            Err(CliError::SourceIo {
                source,
                ..
            }) if source.kind() == ErrorKind::InvalidData
        ));
    }

    // ============================================================
    // Actual Filesystem Ingestion
    // ============================================================

    #[test]
    fn regular_source_file_is_read() {
        let directory = FixtureDirectory::new();

        let path = directory.write("first.py", b"x = 1\n");

        assert_eq!(read_source(&path, SourceSide::First).unwrap(), b"x = 1\n",);
    }

    #[test]
    fn directory_is_rejected_as_nonregular_source() {
        let directory = FixtureDirectory::new();

        assert!(matches!(
            read_source(&directory.path, SourceSide::First,),
            Err(CliError::SourceNotRegular {
                side: SourceSide::First,
            }),
        ));
    }

    #[test]
    fn missing_file_preserves_source_identity() {
        let directory = FixtureDirectory::new();

        let path = directory.path.join("missing.py");

        assert!(matches!(
            read_source(&path, SourceSide::Second),
            Err(CliError::SourceIo {
                side: SourceSide::Second,
                source,
            }) if source.kind() == ErrorKind::NotFound
        ));
    }

    #[test]
    fn oversized_file_is_rejected_by_metadata() {
        let directory = FixtureDirectory::new();

        let path =
            directory.write("large.py", &vec![b'x'; MAX_SOURCE_BYTES + 1]);

        assert!(matches!(
            read_source(&path, SourceSide::First),
            Err(CliError::SourceTooLarge { .. }),
        ));
    }

    #[test]
    fn source_pair_preserves_file_order_and_contents() {
        let directory = FixtureDirectory::new();

        let first = directory.write("first.py", b"x = 1");

        let second = directory.write("second.py", b"y = 2");

        let sources = SourceFiles::load(&first, &second).unwrap();

        assert_eq!(sources.first(), b"x = 1");
        assert_eq!(sources.second(), b"y = 2");
        assert_eq!(sources.first_len(), 5);
        assert_eq!(sources.second_len(), 5);
        assert_eq!(sources.total_bytes(), 10);
    }

    #[test]
    fn missing_second_file_preserves_second_source_identity() {
        let directory = FixtureDirectory::new();

        let first = directory.write("first.py", b"x = 1");

        let second = directory.path.join("missing.py");

        let error = SourceFiles::load(&first, &second).unwrap_err();

        assert_eq!(error.source_side(), Some(SourceSide::Second),);
    }

    #[test]
    fn borrowed_pair_reuses_owned_source_storage() {
        let directory = FixtureDirectory::new();

        let first = directory.write("a.py", b"x = 1");
        let second = directory.write("b.py", b"y = 2");

        let sources = SourceFiles::load(&first, &second).unwrap();

        let pair = sources.as_pair();

        assert_eq!(pair.first().as_ptr(), sources.first().as_ptr(),);

        assert_eq!(pair.second().as_ptr(), sources.second().as_ptr(),);
    }

    #[test]
    fn canonical_validation_rejects_invalid_utf8() {
        let directory = FixtureDirectory::new();

        let first = directory.write("a.py", b"x = 1");
        let second = directory.write("b.py", &[0xff]);

        let sources = SourceFiles::load(&first, &second).unwrap();

        let error = sources.as_pair().validate().unwrap_err();

        assert_eq!(error.source_side(), Some(SourceSide::Second),);
    }

    #[test]
    fn consuming_pair_preserves_owned_buffers() {
        let directory = FixtureDirectory::new();

        let first = directory.write("a.py", b"first");
        let second = directory.write("b.py", b"second");

        let sources = SourceFiles::load(&first, &second).unwrap();

        let (first, second) = sources.into_parts();

        assert_eq!(first, b"first");
        assert_eq!(second, b"second");
    }

    #[test]
    fn source_debug_output_redacts_private_contents() {
        let directory = FixtureDirectory::new();

        let first = directory.write("a.py", b"private_source_fragment");

        let second = directory.write("b.py", b"another_private_fragment");

        let sources = SourceFiles::load(&first, &second).unwrap();

        let diagnostic = format!("{sources:?}");

        assert!(!diagnostic.contains("private"));
        assert!(diagnostic.contains("first_bytes"));
        assert!(diagnostic.contains("second_bytes"));
    }

    #[cfg(unix)]
    #[test]
    fn symbolic_link_to_regular_file_is_supported() {
        use std::os::unix::fs::symlink;

        let directory = FixtureDirectory::new();

        let original = directory.write("original.py", b"x = 1");

        let link = directory.path.join("link.py");

        symlink(original, &link).unwrap();

        assert_eq!(read_source(&link, SourceSide::First).unwrap(), b"x = 1",);
    }
}
