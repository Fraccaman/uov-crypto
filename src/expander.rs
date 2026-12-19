//! Expansion of the public seed.

use core::marker::PhantomData;

use aes::cipher::{KeyIvInit, StreamCipher};
use shake::digest::{ExtendableOutput, Update, XofReader};

/// Deterministic expansion of a public seed (`ExpandP` in the specification).
pub trait PublicExpander: 'static {
    /// Seed length in bytes.
    const SEED_LEN: usize;

    /// Fills `out` from a seed of [`SEED_LEN`](Self::SEED_LEN) bytes.
    fn expand(seed: &[u8], out: &mut [u8]);
}

/// AES-128-CTR with a zero nonce, as in the NIST parameter sets.
#[derive(Clone, Copy, Debug)]
pub struct Aes128Ctr;

impl PublicExpander for Aes128Ctr {
    const SEED_LEN: usize = 16;

    fn expand(seed: &[u8], out: &mut [u8]) {
        ctr::Ctr32BE::<aes::Aes128>::new_from_slices(seed, &[0; 16])
            .expect("the seed is an AES-128 key")
            .write_keystream(out);
    }
}

/// An extendable-output function, for targets without fast AES. Incompatible
/// with the NIST parameter sets.
#[derive(Clone, Copy, Debug)]
pub struct XofExpander<X, const SEED_LEN: usize = 16>(PhantomData<X>);

impl<X, const SEED_LEN: usize> PublicExpander for XofExpander<X, SEED_LEN>
where
    X: Default + Update + ExtendableOutput + 'static,
{
    const SEED_LEN: usize = SEED_LEN;

    fn expand(seed: &[u8], out: &mut [u8]) {
        X::default().chain(seed).finalize_xof().read(out);
    }
}

#[cfg(test)]
mod tests {
    use aes::cipher::{BlockCipherEncrypt, KeyInit};
    use alloc::{vec, vec::Vec};

    use super::*;

    #[test]
    fn aes_output_is_the_keystream_whatever_the_buffer_held() {
        let seed: [u8; 16] = core::array::from_fn(|i| i as u8);
        let aes = aes::Aes128::new(&seed.into());
        for len in (0..=100).chain([(1 << 20) + 5]) {
            let mut out = vec![0xa5; len];
            Aes128Ctr::expand(&seed, &mut out);

            let mut applied = vec![0; len];
            ctr::Ctr32BE::<aes::Aes128>::new(&seed.into(), &[0; 16].into())
                .apply_keystream(&mut applied);
            assert!(out == applied, "{len} bytes");

            let mut blocks: Vec<u8> = (0..len.div_ceil(16) as u128)
                .flat_map(|counter| {
                    let mut block = counter.to_be_bytes().into();
                    aes.encrypt_block(&mut block);
                    block
                })
                .collect();
            blocks.truncate(len);
            assert!(out == blocks, "{len} bytes");
        }
    }
}
