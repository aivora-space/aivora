use crate::InferenceError;
use crate::format::Reader;

struct Dense {
    inputs: usize,
    outputs: usize,
    weights: Vec<f32>,
    biases: Vec<f32>,
}

impl Dense {
    fn read(
        reader: &mut Reader<'_>,
        inputs: usize,
        outputs: usize,
    ) -> Result<Self, InferenceError> {
        Ok(Self {
            inputs,
            outputs,
            weights: reader.f32_vec(inputs * outputs)?,
            biases: reader.f32_vec(outputs)?,
        })
    }

    fn forward(&self, input: &[f32], output: &mut [f32], relu: bool) {
        for (index, target) in output.iter_mut().take(self.outputs).enumerate()
        {
            let start = index * self.inputs;

            let weights = &self.weights[start..start + self.inputs];

            let sum = weights
                .iter()
                .zip(input)
                .fold(0.0f32, |sum, (weight, value)| sum + weight * value)
                + self.biases[index];

            *target = if relu && sum < 0.0 { 0.0 } else { sum };
        }
    }
}

pub(crate) struct Mlp {
    first: Dense,
    second: Dense,
    third: Dense,
}

impl Mlp {
    pub(crate) fn read(
        reader: &mut Reader<'_>,
        inputs: usize,
    ) -> Result<Self, InferenceError> {
        Ok(Self {
            first: Dense::read(reader, inputs, 16)?,
            second: Dense::read(reader, 16, 8)?,
            third: Dense::read(reader, 8, 1)?,
        })
    }

    pub(crate) fn forward(&self, input: &[f64]) -> f64 {
        let mut values = [0.0f32; 22];

        for (target, value) in values.iter_mut().zip(input) {
            *target = *value as f32;
        }

        let mut first = [0.0f32; 16];
        let mut second = [0.0f32; 8];
        let mut output = [0.0f32; 1];

        self.first.forward(&values[..input.len()], &mut first, true);

        self.second.forward(&first, &mut second, true);
        self.third.forward(&second, &mut output, false);

        f64::from(output[0])
    }
}
