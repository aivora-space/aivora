#![doc = "Binary validation adapter for native model parity."]

use std::error::Error;
use std::io::{self, BufReader, BufWriter, Read, Write};

use aivora_inference::{Model, ModelId};

fn digest(value: &str) -> Result<[u8; 32], Box<dyn Error>> {
    if value.len() != 64 || !value.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err("Invalid SHA-256 digest".into());
    }

    let mut result = [0u8; 32];

    for (index, byte) in result.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&value[index * 2..index * 2 + 2], 16)?;
    }

    Ok(result)
}

fn read_array<const N: usize>(input: &mut impl Read) -> io::Result<[u8; N]> {
    let mut bytes = [0u8; N];

    input.read_exact(&mut bytes)?;

    Ok(bytes)
}

fn read_mask(input: &mut impl Read) -> Result<[bool; 1022], Box<dyn Error>> {
    let bytes = read_array::<1022>(input)?;

    if bytes.iter().any(|&value| value > 1) {
        return Err("Invalid mask value".into());
    }

    Ok(bytes.map(|value| value == 1))
}

fn main() -> Result<(), Box<dyn Error>> {
    let arguments: Vec<String> = std::env::args().collect();

    if arguments.len() != 4 {
        return Err(
            "Expected model path, artifact SHA-256 and vocabulary digest"
                .into(),
        );
    }

    let expected = digest(&arguments[2])?;
    let vocabulary = digest(&arguments[3])?;

    let model = Model::load_verified(&arguments[1], &expected)?;

    let stdin = io::stdin();
    let stdout = io::stdout();

    let mut input = BufReader::new(stdin.lock());
    let mut output = BufWriter::new(stdout.lock());

    let count = u32::from_le_bytes(read_array::<4>(&mut input)?);

    if count == 0 || count > 100_000 {
        return Err("Invalid prediction count".into());
    }

    output.write_all(&count.to_le_bytes())?;

    for _ in 0..count {
        let prediction = if model.id() == ModelId::E10 {
            let first = read_array::<1024>(&mut input)?;
            let second = read_array::<1024>(&mut input)?;

            let mask_a = read_mask(&mut input)?;
            let mask_b = read_mask(&mut input)?;

            model.predict_sequences(
                &first,
                &second,
                &mask_a,
                &mask_b,
                &vocabulary,
            )?
        } else {
            let dimension = model.id().input_dimension();

            let mut features = [0.0f64; 22];

            for value in features.iter_mut().take(dimension) {
                *value = f64::from_le_bytes(read_array::<8>(&mut input)?);
            }

            model.predict_numerical(&features[..dimension])?
        };

        output.write_all(&prediction.score.to_le_bytes())?;

        output.write_all(&[u8::from(prediction.is_similar)])?;
    }

    let mut trailing = [0u8; 1];

    if input.read(&mut trailing)? != 0 {
        return Err("Unexpected trailing input".into());
    }

    output.flush()?;

    Ok(())
}
