use crate::InferenceError;

pub(crate) const MAGIC: &[u8; 8] = b"AIVMOD01";
pub(crate) const VERSION: u16 = 1;
pub(crate) const HEADER_SIZE: usize = 56;
pub(crate) const MAX_ARTIFACT_SIZE: usize = 256 * 1024;

pub(crate) struct Reader<'a> {
    bytes: &'a [u8],
    position: usize,
}

impl<'a> Reader<'a> {
    pub(crate) fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, position: 0 }
    }

    pub(crate) fn take(
        &mut self,
        count: usize,
    ) -> Result<&'a [u8], InferenceError> {
        let end = self
            .position
            .checked_add(count)
            .ok_or(InferenceError::InvalidArtifact)?;

        let result = self
            .bytes
            .get(self.position..end)
            .ok_or(InferenceError::InvalidArtifact)?;

        self.position = end;

        Ok(result)
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N], InferenceError> {
        self.take(N)?
            .try_into()
            .map_err(|_| InferenceError::InvalidArtifact)
    }

    pub(crate) fn u8(&mut self) -> Result<u8, InferenceError> {
        Ok(self.array::<1>()?[0])
    }

    pub(crate) fn u16(&mut self) -> Result<u16, InferenceError> {
        Ok(u16::from_le_bytes(self.array()?))
    }

    pub(crate) fn i16(&mut self) -> Result<i16, InferenceError> {
        Ok(i16::from_le_bytes(self.array()?))
    }

    pub(crate) fn u32(&mut self) -> Result<u32, InferenceError> {
        Ok(u32::from_le_bytes(self.array()?))
    }

    pub(crate) fn f32(&mut self) -> Result<f32, InferenceError> {
        let value = f32::from_le_bytes(self.array()?);

        if !value.is_finite() {
            return Err(InferenceError::NonFinite);
        }

        Ok(value)
    }

    pub(crate) fn f64(&mut self) -> Result<f64, InferenceError> {
        let value = f64::from_le_bytes(self.array()?);

        if !value.is_finite() {
            return Err(InferenceError::NonFinite);
        }

        Ok(value)
    }

    pub(crate) fn f32_vec(
        &mut self,
        count: usize,
    ) -> Result<Vec<f32>, InferenceError> {
        (0..count).map(|_| self.f32()).collect()
    }

    pub(crate) fn finished(&self) -> bool {
        self.position == self.bytes.len()
    }
}

pub(crate) fn sigmoid(value: f64) -> Result<f64, InferenceError> {
    if !value.is_finite() {
        return Err(InferenceError::NonFinite);
    }

    let probability = if value >= 0.0 {
        1.0 / (1.0 + (-value).exp())
    } else {
        let exponential = value.exp();
        exponential / (1.0 + exponential)
    };

    Ok(probability)
}
