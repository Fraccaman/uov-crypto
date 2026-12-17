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
        out.fill(0);
        ctr::Ctr32BE::<aes::Aes128>::new_from_slices(seed, &[0; 16])
            .expect("the seed is an AES-128 key")
            .apply_keystream(out);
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
