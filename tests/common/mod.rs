//! Parameter sets defined outside the crate.

use uov_crypto::{
    Params,
    expander::XofExpander,
    field::{BinaryField, Gf16, Gf256},
    shake::{Shake128, Shake256},
};

/// GF(4) = GF(2)[x] / (x^2 + x + 1).
pub struct Gf4;

impl BinaryField for Gf4 {
    const BITS: usize = 2;

    fn mul(a: u8, b: u8) -> u8 {
        let high = (a >> 1) & (b >> 1);
        let cross = ((a >> 1) & b) ^ (a & (b >> 1));
        (((cross ^ high) & 1) << 1) | (((a & b) ^ high) & 1)
    }

    fn inv(a: u8) -> u8 {
        Self::mul(a, a)
    }

    fn mul_add(acc: &mut [u8], a: &[u8], scalar: u8) {
        for (r, &x) in acc.iter_mut().zip(a) {
            for shift in [0, 2, 4, 6] {
                *r ^= Self::mul((x >> shift) & 3, scalar) << shift;
            }
        }
    }
}

macro_rules! toy_params {
    ($name:ident, $field:ty, $n:literal, $m:literal) => {
        /// Insecure toy parameters.
        #[derive(Clone, Copy, Debug)]
        pub struct $name;

        impl Params for $name {
            type Field = $field;
            type Xof = Shake256;
            type Expander = XofExpander<Shake128, 24>;

            const NAME: &'static str = stringify!($name);
            const N: usize = $n;
            const M: usize = $m;
            const SALT_LEN: usize = 8;
        }
    };
}

// `V` spans three rows of `P3`, so that several columns are underdetermined in
// compressed key generation.
toy_params!(ToyGf4, Gf4, 28, 8);
toy_params!(ToyGf16, Gf16, 26, 8);
toy_params!(ToyGf256, Gf256, 28, 8);
// `V` exceeds `M^2`, so that every column is underdetermined.
toy_params!(ToyWide, Gf256, 12, 2);
