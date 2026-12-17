//! Bit matrices for GF2P8AFFINEQB, which the sibling module `gfni` uses, and
//! which are plain integer code, so they are tested on every target.
//!
//! GF2P8AFFINEQB maps each byte `x` to the byte whose bit `i` is the parity of
//! `x & A[7 - i]`, where `A[k]` is byte `k` of a 64-bit matrix `A` (Intel SDM,
//! Vol. 2A, "GF2P8AFFINEQB"). Multiplication by a scalar of
//! [`Gf16`](crate::field::Gf16) is linear on each nibble, so one block-diagonal
//! matrix multiplies both elements of a byte.

/// The matrix of multiplication by `x^k` in GF(16), for `k < 4`, on both
/// nibbles of a byte.
const fn power_matrix(k: u32) -> u64 {
    // Columns: x^(k + j) for the bits `j` of a nibble.
    let mut columns = [0u8; 4];
    let mut p = 1u8;
    let mut n = 0;
    while n < k + 4 {
        if n >= k {
            columns[(n - k) as usize] = p;
        }
        // p *= x, modulo x^4 + x + 1.
        p <<= 1;
        if p & 0x10 != 0 {
            p ^= 0b1_0011;
        }
        n += 1;
    }
    let mut matrix = 0;
    let mut i = 0;
    while i < 4 {
        // Row `i` selects the input bits whose columns have bit `i` set.
        let mut row = 0u8;
        let mut j = 0;
        while j < 4 {
            row |= ((columns[j] >> i) & 1) << j;
            j += 1;
        }
        matrix |= (row as u64) << (8 * (7 - i));
        matrix |= ((row as u64) << 4) << (8 * (3 - i));
        i += 1;
    }
    matrix
}

/// [`power_matrix`] for each `k`.
const POWER_MATRICES: [u64; 4] = [
    power_matrix(0),
    power_matrix(1),
    power_matrix(2),
    power_matrix(3),
];

/// The matrix of multiplication by `scalar` in GF(16), on both nibbles of a
/// byte, in constant time: the sum of the matrices of the powers of `x` whose
/// bits are set in `scalar`.
#[inline(always)]
pub(super) fn gf16_matrix(scalar: u8) -> u64 {
    POWER_MATRICES.iter().enumerate().fold(0, |m, (k, &power)| {
        m ^ (power & u64::from(scalar >> k & 1).wrapping_neg())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::{BinaryField, Gf16, Gf256};

    /// GF2P8AFFINEQB on one byte, with no constant, as the Intel SDM defines
    /// it.
    fn affine(matrix: u64, x: u8) -> u8 {
        let rows = matrix.to_le_bytes();
        (0..8).fold(0, |r, i| {
            r | (((rows[7 - i] & x).count_ones() & 1) as u8) << i
        })
    }

    /// GF2P8MULB on one byte, as the Intel SDM defines it.
    fn gf2p8mulb(a: u8, b: u8) -> u8 {
        let mut t = 0u16;
        for i in 0..8 {
            if b >> i & 1 == 1 {
                t ^= u16::from(a) << i;
            }
        }
        for i in (8..15).rev() {
            if t >> i & 1 == 1 {
                t ^= 0x11b << (i - 8);
            }
        }
        t as u8
    }

    /// The matrix of every scalar, on every byte.
    #[test]
    fn gf16_matrix_multiplies_both_nibbles() {
        for scalar in 0..16 {
            let matrix = gf16_matrix(scalar);
            for x in 0..=u8::MAX {
                let want = Gf16::mul(scalar, x & 0xf) | Gf16::mul(scalar, x >> 4) << 4;
                assert_eq!(affine(matrix, x), want, "scalar {scalar}, byte {x}");
            }
        }
    }

    /// GF2P8MULB reduces by the polynomial of [`Gf256`], so it is its product.
    #[test]
    fn gf2p8mulb_is_gf256_mul() {
        for a in 0..=u8::MAX {
            for b in 0..=u8::MAX {
                assert_eq!(gf2p8mulb(a, b), Gf256::mul(a, b), "{a} * {b}");
            }
        }
    }
}
