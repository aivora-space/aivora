use crate::InferenceError;
use crate::format::Reader;

const VOCAB: usize = 128;
const EMBEDDING: usize = 16;
const FILTERS: usize = 32;
const KERNEL: usize = 3;
const SEQUENCE: usize = 1024;
const WINDOWS: usize = 1022;

pub(crate) struct Cnn {
    embedding: Vec<f32>,
    convolution: Vec<f32>,
    convolution_bias: Vec<f32>,
    output_weights: Vec<f32>,
    output_bias: f32,
}

impl Cnn {
    pub(crate) fn read(
        reader: &mut Reader<'_>,
    ) -> Result<Self, InferenceError> {
        let model = Self {
            embedding: reader.f32_vec(VOCAB * EMBEDDING)?,
            convolution: reader.f32_vec(FILTERS * EMBEDDING * KERNEL)?,
            convolution_bias: reader.f32_vec(FILTERS)?,
            output_weights: reader.f32_vec(FILTERS)?,
            output_bias: reader.f32()?,
        };

        if model.embedding[..EMBEDDING]
            .iter()
            .any(|&value| value != 0.0)
        {
            return Err(InferenceError::InvalidArtifact);
        }

        Ok(model)
    }

    fn encode(
        &self,
        ids: &[u8],
        mask: &[bool],
    ) -> Result<[f32; FILTERS], InferenceError> {
        if ids.len() != SEQUENCE
            || mask.len() != WINDOWS
            || ids.iter().any(|&id| usize::from(id) >= VOCAB)
        {
            return Err(InferenceError::InvalidInput);
        }

        let mut pooled = [0.0f32; FILTERS];

        for (position, &valid) in mask.iter().enumerate() {
            if !valid {
                continue;
            }

            let offsets = [
                usize::from(ids[position]) * EMBEDDING,
                usize::from(ids[position + 1]) * EMBEDDING,
                usize::from(ids[position + 2]) * EMBEDDING,
            ];

            if offsets.contains(&0) {
                return Err(InferenceError::InvalidInput);
            }

            for (filter, maximum) in pooled.iter_mut().enumerate() {
                let base = filter * EMBEDDING * KERNEL;
                let mut sum = 0.0f32;

                for channel in 0..EMBEDDING {
                    for (kernel, &offset) in offsets.iter().enumerate() {
                        let weight =
                            self.convolution[base + channel * KERNEL + kernel];

                        sum += weight * self.embedding[offset + channel];
                    }
                }

                sum += self.convolution_bias[filter];

                if !sum.is_finite() {
                    return Err(InferenceError::NonFinite);
                }

                if sum > *maximum {
                    *maximum = sum;
                }
            }
        }

        Ok(pooled)
    }

    pub(crate) fn forward(
        &self,
        a: &[u8],
        b: &[u8],
        mask_a: &[bool],
        mask_b: &[bool],
    ) -> Result<f64, InferenceError> {
        let first = self.encode(a, mask_a)?;
        let second = self.encode(b, mask_b)?;

        let mut logit = 0.0f32;

        for (index, weight) in self.output_weights.iter().enumerate() {
            logit += weight * (first[index] - second[index]).abs();
        }

        logit += self.output_bias;

        Ok(f64::from(logit))
    }
}
