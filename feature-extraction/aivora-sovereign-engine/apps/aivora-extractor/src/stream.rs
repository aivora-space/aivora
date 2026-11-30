use std::io::{self, BufRead, Write};

use crate::{
    AuditResponse, ErrorCode, MAX_REQUEST_BYTES, MAX_RESPONSE_BYTES,
    audit_source, decode_request,
};

fn read_record(
    reader: &mut impl BufRead,
    record: &mut Vec<u8>,
) -> io::Result<Option<bool>> {
    record.clear();

    let mut seen = false;
    let mut oversized = false;

    loop {
        let available = reader.fill_buf()?;

        if available.is_empty() {
            return Ok(if seen { Some(oversized) } else { None });
        }

        seen = true;

        let newline = available.iter().position(|&b| b == b'\n');
        let count = newline.unwrap_or(available.len());

        if !oversized {
            if count > MAX_REQUEST_BYTES - record.len() {
                oversized = true;
                record.clear();
            } else {
                record.extend_from_slice(&available[..count]);
            }
        }

        reader.consume(count + usize::from(newline.is_some()));

        if newline.is_some() {
            return Ok(Some(oversized));
        }
    }
}

struct BoundedResponse {
    bytes: Vec<u8>,
}

impl BoundedResponse {
    fn new() -> Self {
        Self {
            bytes: Vec::with_capacity(MAX_RESPONSE_BYTES),
        }
    }
}

impl Write for BoundedResponse {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if bytes.len() > MAX_RESPONSE_BYTES - self.bytes.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Encoded response exceeds the transport limit",
            ));
        }

        self.bytes.extend_from_slice(bytes);

        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn write_response(
    writer: &mut impl Write,
    response: &AuditResponse,
) -> io::Result<()> {
    let mut encoded = BoundedResponse::new();

    serde_json::to_writer(&mut encoded, response).map_err(io::Error::other)?;

    writer.write_all(&encoded.bytes)?;
    writer.write_all(b"\n")?;
    writer.flush()
}

#[doc = "Processes bounded JSON Lines requests until input reaches EOF."]
pub fn serve(
    reader: &mut impl BufRead,
    writer: &mut impl Write,
) -> io::Result<()> {
    let mut record = Vec::with_capacity(MAX_REQUEST_BYTES);

    while let Some(oversized) = read_record(reader, &mut record)? {
        let response = if oversized {
            AuditResponse::protocol_error(
                None,
                None,
                ErrorCode::RequestTooLarge,
                "Encoded request exceeds the transport limit",
            )
        } else {
            match decode_request(&record) {
                Ok(request) => audit_source(&request),
                Err(response) => *response,
            }
        };

        write_response(writer, &response)?;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn response_buffer_accepts_exact_limit() {
        let mut buffer = BoundedResponse::new();
        let payload = vec![b'x'; MAX_RESPONSE_BYTES];

        buffer.write_all(&payload).unwrap();

        assert_eq!(buffer.bytes.len(), MAX_RESPONSE_BYTES);
    }

    #[test]
    fn response_buffer_rejects_oversized_write() {
        let mut buffer = BoundedResponse::new();
        let payload = vec![b'x'; MAX_RESPONSE_BYTES + 1];

        let error = buffer.write_all(&payload).unwrap_err();

        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
        assert!(buffer.bytes.is_empty());
    }

    #[test]
    fn response_buffer_rejects_cumulative_overflow() {
        let mut buffer = BoundedResponse::new();

        buffer.write_all(&vec![b'x'; MAX_RESPONSE_BYTES]).unwrap();

        let error = buffer.write_all(b"x").unwrap_err();

        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
        assert_eq!(buffer.bytes.len(), MAX_RESPONSE_BYTES);
    }

    #[test]
    fn oversized_response_never_reaches_output() {
        let mut response = AuditResponse::protocol_error(
            None,
            None,
            ErrorCode::InternalError,
            "Synthetic failure",
        );

        response.error_detail = Some("x".repeat(MAX_RESPONSE_BYTES + 1));

        let mut output = Vec::new();

        assert!(write_response(&mut output, &response).is_err());
        assert!(output.is_empty());
    }
}
