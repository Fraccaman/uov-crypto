use core::fmt;

/// A key or signature encoding has the wrong length.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InvalidLength {
    /// Length the parameter set requires, in bytes.
    pub expected: usize,
    /// Length supplied, in bytes.
    pub actual: usize,
}

impl InvalidLength {
    pub(crate) fn check(bytes: &[u8], expected: usize) -> Result<(), Self> {
        if bytes.len() == expected {
            Ok(())
        } else {
            Err(Self {
                expected,
                actual: bytes.len(),
            })
        }
    }
}

impl fmt::Display for InvalidLength {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "invalid length: expected {} bytes, got {}",
            self.expected, self.actual
        )
    }
}

impl core::error::Error for InvalidLength {}

/// A seed yields no compressed key.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SeedError {
    /// The seed has the wrong length.
    InvalidLength(InvalidLength),
    /// Key generation rejected the seed; draw another.
    Rejected,
}

impl From<InvalidLength> for SeedError {
    fn from(error: InvalidLength) -> Self {
        Self::InvalidLength(error)
    }
}

impl fmt::Display for SeedError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidLength(error) => error.fmt(f),
            Self::Rejected => f.write_str("seed rejected by key generation"),
        }
    }
}

impl core::error::Error for SeedError {}

/// Generating a compressed key failed, with `E` the error of the random
/// generator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum GenerateError<E> {
    /// The random generator failed.
    Rng(E),
    /// Key generation rejected 255 consecutive seeds, which indicates a broken
    /// random generator.
    AttemptsExhausted,
}

impl<E> fmt::Display for GenerateError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Rng(_) => "the random generator failed",
            Self::AttemptsExhausted => "every seed was rejected: the random generator is broken",
        })
    }
}

impl<E: core::error::Error + 'static> core::error::Error for GenerateError<E> {
    fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
        match self {
            Self::Rng(error) => Some(error),
            Self::AttemptsExhausted => None,
        }
    }
}
