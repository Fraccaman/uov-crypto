//! Parameter sets.

use core::fmt::Debug;

use shake::{
    Shake256,
    digest::{ExtendableOutput, Update},
};

use crate::{
    expander::{Aes128Ctr, PublicExpander},
    field::{BinaryField, Gf16, Gf256, packed_len},
};

/// A UOV instantiation: dimensions, field and symmetric primitives.
///
/// Dimensions are checked at compile time: `M` and `N - M` elements must each
/// fill whole bytes, and `N` must exceed `2 * M` to rule out the Kipnis-Shamir
/// attack.
///
/// Passing these checks does **not** make a parameter set secure. Use the sets
/// defined here unless you have done the cryptanalysis.
pub trait Params: Debug + Clone + Copy + Send + Sync + 'static {
    /// Field of the multivariate system.
    type Field: BinaryField;
    /// Hash for messages, vinegar sampling and secret-seed expansion.
    type Xof: Default + Clone + Update + ExtendableOutput;
    /// Expander for the pseudorandom part of the public key.
    type Expander: PublicExpander;

    /// Human-readable name.
    const NAME: &'static str;
    /// Number of variables.
    const N: usize;
    /// Number of equations and of oil variables.
    const M: usize;
    /// Signature salt length in bytes.
    const SALT_LEN: usize = 16;
    /// Secret seed length in bytes.
    const SECRET_SEED_LEN: usize = 32;
}

/// Sizes derived from [`Params`], in bytes unless noted.
///
/// Implemented for every parameter set.
pub trait Sizes: Params {
    /// Number of vinegar variables.
    const V: usize = Self::N - Self::M;
    /// Length of the public seed.
    const PUBLIC_SEED_LEN: usize = <Self::Expander as PublicExpander>::SEED_LEN;

    /// Length of an encoded [`Signature`](crate::Signature).
    const SIGNATURE_LEN: usize = Self::V_BYTES + Self::M_BYTES + Self::SALT_LEN;
    /// Length of an encoded [`ExpandedSigningKey`](crate::ExpandedSigningKey).
    const EXPANDED_SIGNING_KEY_LEN: usize =
        Self::SECRET_SEED_LEN + Self::O_LEN + Self::P1_LEN + Self::P2_LEN;
    /// Length of an encoded [`ExpandedVerifyingKey`](crate::ExpandedVerifyingKey).
    const EXPANDED_VERIFYING_KEY_LEN: usize = Self::P1_LEN + Self::P2_LEN + Self::P3_LEN;
    /// Length of an encoded [`CompactVerifyingKey`](crate::CompactVerifyingKey).
    const COMPACT_VERIFYING_KEY_LEN: usize = Self::PUBLIC_SEED_LEN + Self::P3_LEN;
    /// Length of an encoded [`CompressedSigningKey`](crate::CompressedSigningKey).
    const COMPRESSED_SIGNING_KEY_LEN: usize = Self::SECRET_SEED_LEN + Self::O_LEN;
    /// Length of an encoded [`CompressedVerifyingKey`](crate::CompressedVerifyingKey).
    const COMPRESSED_VERIFYING_KEY_LEN: usize = Self::PUBLIC_SEED_LEN + Self::COMPRESSED_P3_LEN;
}

impl<P: Params> Sizes for P {}

/// Sizes of the parts that encodings consist of, in bytes unless noted.
pub(crate) trait Layout: Sizes {
    /// Length of a packed vector of `M` elements.
    const M_BYTES: usize = packed_len::<Self::Field>(Self::M);
    /// Length of a packed vector of `V` elements.
    const V_BYTES: usize = packed_len::<Self::Field>(Self::V);
    /// Length of the secret oil space `O`.
    const O_LEN: usize = Self::V_BYTES * Self::M;
    /// Length of the vinegar-vinegar block `P1` of the public map.
    const P1_LEN: usize = Self::M_BYTES * (Self::V * (Self::V + 1) / 2);
    /// Length of the vinegar-oil block `P2` of the public map.
    const P2_LEN: usize = Self::M_BYTES * Self::V * Self::M;
    /// Length of the oil-oil block `P3` of the public map.
    const P3_LEN: usize = Self::M_BYTES * (Self::M * (Self::M + 1) / 2);

    /// Number of `P3` elements prescribed by the public seed in the compressed
    /// encoding: `N = sum_j min((j - 1) * M, V)` in the paper.
    const PRESCRIBED: usize = {
        let mut total = 0;
        let mut column = 1;
        while column < Self::M {
            total += prescribed_in_column(column, Self::M, Self::V);
            column += 1;
        }
        total
    };
    /// Length of the prescribed targets, which the public seed expands to after
    /// `P1` and `P2`.
    const R_LEN: usize = packed_len::<Self::Field>(Self::PRESCRIBED);
    /// Number of elements in `P3`.
    const P3_ELEMENTS: usize = Self::M * (Self::M * (Self::M + 1) / 2);
    /// Length of `P3` without its prescribed elements.
    const COMPRESSED_P3_LEN: usize =
        packed_len::<Self::Field>(Self::P3_ELEMENTS - Self::PRESCRIBED);

    /// Evaluated by constructors to reject malformed dimensions at compile
    /// time.
    const VALID: () = {
        let bits = <Self::Field as BinaryField>::BITS;
        assert!(
            bits == 1 || bits == 2 || bits == 4 || bits == 8,
            "field elements must pack evenly into bytes"
        );
        assert!(Self::M > 0, "M must be positive");
        assert!(Self::N > 2 * Self::M, "N must exceed 2 * M");
        assert!(
            (Self::M * bits).is_multiple_of(8) && (Self::V * bits).is_multiple_of(8),
            "M and N - M elements must each fill whole bytes"
        );
    };
}

impl<P: Params> Layout for P {}

/// Number of prescribed coordinates in a column of `P3`, with columns counted
/// from zero (`n_(column + 1)` in the paper).
pub(crate) const fn prescribed_in_column(column: usize, m: usize, v: usize) -> usize {
    if column * m < v { column * m } else { v }
}

macro_rules! nist_params {
    ($(#[$doc:meta])* $name:ident, $str:literal, $field:ty, $n:literal, $m:literal) => {
        $(#[$doc])*
        #[derive(Clone, Copy, Debug)]
        pub struct $name;

        impl Params for $name {
            type Field = $field;
            type Xof = Shake256;
            type Expander = Aes128Ctr;

            const NAME: &'static str = $str;
            const N: usize = $n;
            const M: usize = $m;
        }
    };
}

nist_params!(
    /// NIST level 1 over GF(256): smaller keys than [`UovIs`].
    UovIp,
    "uov-Ip",
    Gf256,
    119,
    45
);
nist_params!(
    /// NIST level 1 over GF(16): smaller signatures than [`UovIp`].
    UovIs,
    "uov-Is",
    Gf16,
    160,
    64
);
nist_params!(
    /// NIST level 3.
    UovIII,
    "uov-III",
    Gf256,
    193,
    72
);
nist_params!(
    /// NIST level 5.
    UovV,
    "uov-V",
    Gf256,
    259,
    96
);

#[cfg(test)]
mod tests {
    use super::*;

    /// Table 1 of the paper on compressed keys.
    #[test]
    fn prescribed_elements_match_the_paper() {
        assert_eq!(UovIs::PRESCRIBED, 6016);
        assert_eq!(UovIp::PRESCRIBED, 3227);
        assert_eq!(UovIII::PRESCRIBED, 8542);
        assert_eq!(UovV::PRESCRIBED, 15418);
    }
}
