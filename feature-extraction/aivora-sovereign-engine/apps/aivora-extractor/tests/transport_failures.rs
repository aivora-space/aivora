use std::io::{self, BufReader, Cursor, Read, Write};

use aivora_extractor::serve;

struct FailingReader;

impl Read for FailingReader {
    fn read(&mut self, _buffer: &mut [u8]) -> io::Result<usize> {
        Err(io::Error::other("Synthetic read failure"))
    }
}

struct FailingWriter;

impl Write for FailingWriter {
    fn write(&mut self, _buffer: &[u8]) -> io::Result<usize> {
        Err(io::Error::new(
            io::ErrorKind::BrokenPipe,
            "Synthetic write failure",
        ))
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

struct FailingFlush;

impl Write for FailingFlush {
    fn write(&mut self, buffer: &[u8]) -> io::Result<usize> {
        Ok(buffer.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Err(io::Error::other("Synthetic flush failure"))
    }
}

#[test]
fn input_failure_is_propagated() {
    let mut input = BufReader::new(FailingReader);
    let mut output = Vec::new();

    let error = serve(&mut input, &mut output).unwrap_err();

    assert_eq!(error.kind(), io::ErrorKind::Other);
    assert!(output.is_empty());
}

#[test]
fn output_failure_is_propagated() {
    let mut input = Cursor::new([10_u8]);
    let mut output = FailingWriter;

    let error = serve(&mut input, &mut output).unwrap_err();

    assert_eq!(error.kind(), io::ErrorKind::BrokenPipe);
}

#[test]
fn flush_failure_is_propagated() {
    let mut input = Cursor::new([10_u8]);
    let mut output = FailingFlush;

    let error = serve(&mut input, &mut output).unwrap_err();

    assert_eq!(error.kind(), io::ErrorKind::Other);
}
