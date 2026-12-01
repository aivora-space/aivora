use crate::InferenceError;
use crate::format::Reader;

pub(crate) struct Logistic {
    bias: f64,
    weights: Vec<f64>,
}

impl Logistic {
    pub(crate) fn read(
        reader: &mut Reader<'_>,
        inputs: usize,
    ) -> Result<Self, InferenceError> {
        let bias = reader.f64()?;

        let weights = (0..inputs)
            .map(|_| reader.f64())
            .collect::<Result<Vec<_>, _>>()?;

        Ok(Self { bias, weights })
    }

    pub(crate) fn forward(&self, input: &[f64]) -> f64 {
        self.weights
            .iter()
            .zip(input)
            .fold(self.bias, |sum, (weight, value)| sum + weight * value)
    }
}
