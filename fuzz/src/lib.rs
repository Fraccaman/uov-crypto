//! Helpers shared by the fuzz targets.

use std::convert::Infallible;

use uov_crypto::{
    shake::{
        Shake256, Shake256Reader,
        digest::{ExtendableOutput, Update, XofReader},
    },
    signature::rand_core::{TryCryptoRng, TryRng},
};

/// Toy parameter sets, small enough for thousands of runs per second.
#[path = "../../tests/common/mod.rs"]
pub mod params;

/// A deterministic generator, so that crashes are reproducible.
pub struct SeededRng(Shake256Reader);

impl SeededRng {
    pub fn new(seed: &[u8]) -> Self {
        Self(Shake256::default().chain(seed).finalize_xof())
    }
}

impl TryRng for SeededRng {
    type Error = Infallible;

    fn try_next_u32(&mut self) -> Result<u32, Infallible> {
        let mut bytes = [0; 4];
        self.0.read(&mut bytes);
        Ok(u32::from_le_bytes(bytes))
    }

    fn try_next_u64(&mut self) -> Result<u64, Infallible> {
        let mut bytes = [0; 8];
        self.0.read(&mut bytes);
        Ok(u64::from_le_bytes(bytes))
    }

    fn try_fill_bytes(&mut self, dst: &mut [u8]) -> Result<(), Infallible> {
        self.0.read(dst);
        Ok(())
    }
}

impl TryCryptoRng for SeededRng {}

/// Repeats `data` to `len` bytes, or returns zeros if it is empty.
pub fn stretch(data: &[u8], len: usize) -> Vec<u8> {
    let repeated = data.iter().copied().cycle().take(len);
    let mut bytes: Vec<u8> = repeated.collect();
    bytes.resize(len, 0);
    bytes
}
