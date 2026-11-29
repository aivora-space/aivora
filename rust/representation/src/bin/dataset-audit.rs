use serde::{Deserialize, Serialize};
use sovereign_engine::lexical_audit::{
    audit_lexical, LexicalError,
};
use sovereign_engine::syntax::{
    parse_python, SyntaxError,
};
use std::io::{self, BufRead, Write};

#[derive(Deserialize)]
struct Request {
    id: String,
    source: String,
}

#[derive(Serialize)]
struct Response {
    id: Option<String>,
    valid: bool,
    byte_count: usize,
    token_count: Option<usize>,
    exact_sha256: Option<String>,
    normalized_sha256: Option<String>,
    error_code: Option<String>,
    error_detail: Option<String>,
}

fn process(request: Request) -> Response {
    let mut response = Response {
        id: Some(request.id),
        valid: false,
        byte_count: request.source.len(),
        token_count: None,
        exact_sha256: None,
        normalized_sha256: None,
        error_code: None,
        error_detail: None,
    };

    match audit_lexical(&request.source) {
        Ok(audit) => {
            response.token_count = Some(audit.token_count);
            response.exact_sha256 = Some(audit.exact_sha256);
            response.normalized_sha256 =
                Some(audit.normalized_sha256);
        }
        Err(error) => {
            response.error_code = Some(
                match error {
                    LexicalError::SourceTooLarge =>
                        "source_too_large",
                    LexicalError::EmptyTokens =>
                        "empty_tokens",
                }
                .to_string(),
            );

            return response;
        }
    }

    match parse_python(&request.source) {
        Ok(_) => {
            response.valid = true;
        }
        Err(error) => {
            let code = match &error {
                SyntaxError::EmptySource => "empty_source",
                SyntaxError::SourceTooLarge => "source_too_large",
                SyntaxError::EmptyModule => "empty_module",
                SyntaxError::InvalidSyntax(_) => "invalid_syntax",
            };

            response.error_code = Some(code.to_string());

            if let SyntaxError::InvalidSyntax(detail) = error {
                response.error_detail = Some(detail);
            }
        }
    }

    response
}

fn process_line(line: &str) -> Response {
    match serde_json::from_str::<Request>(line) {
        Ok(request) => process(request),
        Err(error) => Response {
            id: None,
            valid: false,
            byte_count: 0,
            token_count: None,
            exact_sha256: None,
            normalized_sha256: None,
            error_code: Some("invalid_request".to_string()),
            error_detail: Some(error.to_string()),
        },
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let stdin = io::stdin();
    let stdout = io::stdout();

    let mut output = io::BufWriter::new(stdout.lock());

    for line in stdin.lock().lines() {
        let line = line?;
        let response = process_line(&line);

        serde_json::to_writer(&mut output, &response)?;

        output.write_all(b"\n")?;
        output.flush()?;
    }

    Ok(())
}
