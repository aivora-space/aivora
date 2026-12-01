#![doc = "Integration tests for native Aivora inference."]

use aivora_inference::{InferenceError, Model, ModelId};
use sha2::{Digest, Sha256};

fn artifact(
    id: u8,
    family: u8,
    threshold: f64,
    vocabulary: [u8; 32],
    payload: &[u8],
) -> Vec<u8> {
    let mut bytes = Vec::new();

    bytes.extend_from_slice(b"AIVMOD01");
    bytes.extend_from_slice(&1u16.to_le_bytes());
    bytes.push(id);
    bytes.push(family);
    bytes.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    bytes.extend_from_slice(&threshold.to_le_bytes());
    bytes.extend_from_slice(&vocabulary);
    bytes.extend_from_slice(payload);

    bytes
}

fn load(bytes: &[u8]) -> Result<Model, InferenceError> {
    let digest: [u8; 32] = Sha256::digest(bytes).into();

    Model::from_verified_bytes(bytes, &digest)
}

fn logistic_payload(inputs: usize, bias: f64) -> Vec<u8> {
    let mut bytes = bias.to_le_bytes().to_vec();

    for _ in 0..inputs {
        bytes.extend_from_slice(&1.0f64.to_le_bytes());
    }

    bytes
}

fn mlp_payload(inputs: usize) -> Vec<u8> {
    let count = inputs * 16 + 16 + 16 * 8 + 8 + 8 + 1;

    let mut values = vec![0.0f32; count];

    values[count - 1] = 1.0;

    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

fn cnn_payload() -> Vec<u8> {
    let mut values = vec![0.0f32; 3649];

    values[32] = 1.0;
    values[2048] = 1.0;
    values[3616] = 1.0;

    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

fn node(
    output: &mut Vec<u8>,
    feature: i16,
    left: u16,
    right: u16,
    threshold: f64,
    value: f64,
) {
    output.extend_from_slice(&feature.to_le_bytes());
    output.extend_from_slice(&left.to_le_bytes());
    output.extend_from_slice(&right.to_le_bytes());
    output.extend_from_slice(&0u16.to_le_bytes());
    output.extend_from_slice(&threshold.to_le_bytes());
    output.extend_from_slice(&value.to_le_bytes());
}

fn boosting_payload() -> Vec<u8> {
    let mut bytes = Vec::new();

    bytes.extend_from_slice(&0.0f64.to_le_bytes());
    bytes.extend_from_slice(&0.5f64.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes());
    bytes.extend_from_slice(&3u16.to_le_bytes());

    node(&mut bytes, 0, 1, 2, 0.5, 0.0);

    node(&mut bytes, -1, u16::MAX, u16::MAX, 0.0, -2.0);

    node(&mut bytes, -1, u16::MAX, u16::MAX, 0.0, 2.0);

    bytes
}

fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-12);
}

#[test]
fn logistic_prediction() {
    for (id, inputs) in [(1, 11), (4, 11), (7, 22)] {
        let bytes =
            artifact(id, 1, 0.5, [0; 32], &logistic_payload(inputs, 0.0));

        let model = load(&bytes).unwrap();

        let result = model.predict_numerical(&vec![0.0; inputs]).unwrap();

        close(result.score, 0.5);

        assert!(result.is_similar);

        let result = model.predict_numerical(&vec![1.0; inputs]).unwrap();

        assert!(result.score > 0.99);
    }
}

#[test]
fn boosting_prediction() {
    for (id, inputs) in [(2, 11), (5, 11), (8, 22)] {
        let bytes = artifact(id, 2, 0.5, [0; 32], &boosting_payload());

        let model = load(&bytes).unwrap();

        let left = model.predict_numerical(&vec![0.5; inputs]).unwrap();

        let right = model.predict_numerical(&vec![1.0; inputs]).unwrap();

        close(left.score, 0.2689414213699951);
        close(right.score, 0.7310585786300049);

        assert!(!left.is_similar);
        assert!(right.is_similar);
    }
}

#[test]
fn mlp_prediction() {
    for (id, inputs) in [(3, 11), (6, 11), (9, 22)] {
        let bytes = artifact(id, 3, 0.5, [0; 32], &mlp_payload(inputs));

        let model = load(&bytes).unwrap();

        let result = model.predict_numerical(&vec![0.0; inputs]).unwrap();

        close(result.score, 0.7310585786300049);
    }
}

#[test]
fn cnn_prediction_and_symmetry() {
    let bytes = artifact(10, 4, 0.5, [1; 32], &cnn_payload());

    let model = load(&bytes).unwrap();

    assert_eq!(model.id(), ModelId::E10);

    let a = [2u8; 1024];
    let b = [3u8; 1024];
    let mask = [true; 1022];

    let ab = model
        .predict_sequences(&a, &b, &mask, &mask, &[1; 32])
        .unwrap();

    let ba = model
        .predict_sequences(&b, &a, &mask, &mask, &[1; 32])
        .unwrap();

    close(ab.score, 0.7310585786300049);

    assert_eq!(ab, ba);
}

#[test]
fn cnn_excludes_invalid_windows() {
    let bytes = artifact(10, 4, 0.5, [1; 32], &cnn_payload());

    let model = load(&bytes).unwrap();

    let a = [2u8; 1024];
    let b = [3u8; 1024];
    let mask = [false; 1022];

    let result = model
        .predict_sequences(&a, &b, &mask, &mask, &[1; 32])
        .unwrap();

    close(result.score, 0.5);
}

#[test]
fn digest_mismatch() {
    let bytes = artifact(1, 1, 0.5, [0; 32], &logistic_payload(11, 0.0));

    assert!(matches!(
        Model::from_verified_bytes(&bytes, &[0; 32]),
        Err(InferenceError::DigestMismatch)
    ));
}

#[test]
fn malformed_header() {
    let mut bytes = artifact(1, 1, 0.5, [0; 32], &logistic_payload(11, 0.0));

    bytes[0] = 0;

    assert!(matches!(load(&bytes), Err(InferenceError::InvalidArtifact)));
}

#[test]
fn invalid_threshold() {
    let bytes = artifact(1, 1, 1.5, [0; 32], &logistic_payload(11, 0.0));

    assert!(load(&bytes).is_err());
}

#[test]
fn nonfinite_weights() {
    let bytes = artifact(1, 1, 0.5, [0; 32], &logistic_payload(11, f64::NAN));

    assert!(matches!(load(&bytes), Err(InferenceError::NonFinite)));
}

#[test]
fn incorrect_payload_length() {
    let mut bytes = artifact(1, 1, 0.5, [0; 32], &logistic_payload(11, 0.0));

    bytes.pop();

    assert!(load(&bytes).is_err());
}

#[test]
fn invalid_family() {
    let bytes = artifact(1, 3, 0.5, [0; 32], &logistic_payload(11, 0.0));

    assert!(load(&bytes).is_err());
}

#[test]
fn invalid_numerical_input() {
    let bytes = artifact(1, 1, 0.5, [0; 32], &logistic_payload(11, 0.0));

    let model = load(&bytes).unwrap();

    for input in [
        vec![0.0; 10],
        vec![f64::NAN; 11],
        vec![1.5; 11],
        vec![-1.0; 11],
    ] {
        assert!(matches!(
            model.predict_numerical(&input),
            Err(InferenceError::InvalidInput)
        ));
    }
}

#[test]
fn vocabulary_mismatch() {
    let bytes = artifact(10, 4, 0.5, [1; 32], &cnn_payload());

    let model = load(&bytes).unwrap();

    assert!(matches!(
        model.predict_sequences(
            &[2; 1024],
            &[3; 1024],
            &[true; 1022],
            &[true; 1022],
            &[2; 32],
        ),
        Err(InferenceError::VocabularyMismatch)
    ));
}

#[test]
fn invalid_tree_cycle() {
    let mut payload = boosting_payload();

    payload[22..24].copy_from_slice(&0u16.to_le_bytes());

    let bytes = artifact(2, 2, 0.5, [0; 32], &payload);

    assert!(load(&bytes).is_err());
}

#[test]
fn stable_extreme_logits() {
    for bias in [-1000.0, 1000.0] {
        let bytes = artifact(1, 1, 0.5, [0; 32], &logistic_payload(11, bias));

        let model = load(&bytes).unwrap();

        let prediction = model.predict_numerical(&[0.0; 11]).unwrap();

        assert!(prediction.score.is_finite());

        assert_eq!(prediction.score, if bias < 0.0 { 0.0 } else { 1.0 },);
    }
}

#[cfg(feature = "lexical")]
#[test]
fn typed_lexical_prediction() {
    use aivora_representation::LexicalInput;

    let bytes = artifact(1, 1, 0.5, [0; 32], &logistic_payload(11, 0.0));

    let model = load(&bytes).unwrap();

    let input = LexicalInput::try_new([0.5; 11]).unwrap();

    assert_eq!(
        model.predict_lexical(&input).unwrap(),
        model.predict_numerical(input.as_slice()).unwrap(),
    );
}

#[cfg(feature = "structural")]
#[test]
fn typed_structural_prediction() {
    use aivora_representation::StructuralInput;

    let bytes = artifact(4, 1, 0.5, [0; 32], &logistic_payload(11, 0.0));

    let model = load(&bytes).unwrap();

    let input = StructuralInput::try_new([0.5; 11]).unwrap();

    assert_eq!(
        model.predict_structural(&input).unwrap(),
        model.predict_numerical(input.as_slice()).unwrap(),
    );
}

#[cfg(all(feature = "lexical", feature = "structural"))]
#[test]
fn typed_representation_mismatch() {
    use aivora_representation::{LexicalInput, StructuralInput};

    let lexical =
        load(&artifact(1, 1, 0.5, [0; 32], &logistic_payload(11, 0.0)))
            .unwrap();

    let structural =
        load(&artifact(4, 1, 0.5, [0; 32], &logistic_payload(11, 0.0)))
            .unwrap();

    let lexical_input = LexicalInput::try_new([0.5; 11]).unwrap();

    let structural_input = StructuralInput::try_new([0.5; 11]).unwrap();

    assert_eq!(
        lexical.predict_structural(&structural_input),
        Err(InferenceError::WrongFamily),
    );

    assert_eq!(
        structural.predict_lexical(&lexical_input),
        Err(InferenceError::WrongFamily),
    );
}

#[cfg(feature = "hybrid")]
#[test]
fn typed_hybrid_prediction() {
    use aivora_representation::HybridInput;

    let bytes = artifact(7, 1, 0.5, [0; 32], &logistic_payload(22, 0.0));

    let model = load(&bytes).unwrap();

    let input = HybridInput::try_new([0.5; 22]).unwrap();

    assert_eq!(
        model.predict_hybrid(&input).unwrap(),
        model.predict_numerical(input.as_slice()).unwrap(),
    );
}

#[cfg(feature = "sequence")]
#[test]
fn typed_encoded_pair_prediction() {
    use aivora_representation::{EncodedPair, TokenFrequency, Vocabulary};

    let observations = [
        TokenFrequency::try_new(b"IDENT".to_vec(), 100).unwrap(),
        TokenFrequency::try_new(b"NUMBER".to_vec(), 50).unwrap(),
        TokenFrequency::try_new(b"=".to_vec(), 25).unwrap(),
    ];

    let vocabulary = Vocabulary::from_frequencies(observations).unwrap();

    let pair =
        EncodedPair::from_sources("x = 1", "y = 2", &vocabulary).unwrap();

    let bytes = artifact(10, 4, 0.5, *vocabulary.digest(), &cnn_payload());

    let model = load(&bytes).unwrap();

    let typed = model.predict_encoded_pair(&pair, &vocabulary).unwrap();

    let raw = model
        .predict_sequences(
            pair.first().as_slice(),
            pair.second().as_slice(),
            &pair.first().window_mask(),
            &pair.second().window_mask(),
            vocabulary.digest(),
        )
        .unwrap();

    assert_eq!(typed, raw);

    let reversed = pair.reversed();

    assert_eq!(
        typed,
        model.predict_encoded_pair(&reversed, &vocabulary,).unwrap(),
    );

    let wrong_vocabulary = Vocabulary::empty();

    assert_eq!(
        model.predict_encoded_pair(&pair, &wrong_vocabulary,),
        Err(InferenceError::VocabularyMismatch),
    );
}
