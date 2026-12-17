//! Transposition of packed matrices.

use crate::{
    field::{self, BinaryField},
    secret::SecretBytes,
};

/// Side of the byte squares transposed at once.
const SIDE: usize = 8;

/// Computes `out[e][s] = src[s][e]` for `count` packed vectors `s` of `len`
/// elements `e`.
///
/// Strides are in bytes. `out` must be zero, and `out_stride` a multiple of 8
/// with room for `count` elements.
pub(super) fn transpose<F: BinaryField>(
    src: &[u8],
    src_stride: usize,
    count: usize,
    len: usize,
    out: &mut [u8],
    out_stride: usize,
) {
    debug_assert!(out_stride.is_multiple_of(SIDE));
    debug_assert!(out_stride >= field::packed_len::<F>(count));
    match F::BITS {
        8 => transpose_bytes(src, src_stride, count, len, out, out_stride),
        4 => transpose_nibbles(src, src_stride, count, len, out, out_stride),
        _ => {
            for (s, vector) in src.chunks(src_stride).take(count).enumerate() {
                for (e, out) in out.chunks_exact_mut(out_stride).take(len).enumerate() {
                    field::add_at::<F>(out, s, field::get::<F>(vector, e));
                }
            }
        }
    }
}

/// [`transpose`] for one-byte elements.
fn transpose_bytes(
    src: &[u8],
    src_stride: usize,
    count: usize,
    len: usize,
    out: &mut [u8],
    out_stride: usize,
) {
    for s in (0..count).step_by(SIDE) {
        for e in (0..len).step_by(SIDE) {
            // Pad squares that overhang the matrix with zeros.
            let width = SIDE.min(len - e);
            let mut square = [0u64; SIDE];
            for (k, x) in square.iter_mut().enumerate().take(count - s) {
                let vector = &src[(s + k) * src_stride + e..];
                let bytes = vector.first_chunk().copied().unwrap_or_else(|| {
                    let mut padded = [0; SIDE];
                    padded[..width].copy_from_slice(&vector[..width]);
                    padded
                });
                *x = u64::from_le_bytes(bytes);
            }
            transpose_square(&mut square);
            for (k, x) in square.iter().enumerate().take(width) {
                out[(e + k) * out_stride + s..][..SIDE].copy_from_slice(&x.to_le_bytes());
            }
        }
    }
}

/// [`transpose`] for half-byte elements.
fn transpose_nibbles(
    src: &[u8],
    src_stride: usize,
    count: usize,
    len: usize,
    out: &mut [u8],
    out_stride: usize,
) {
    // Transposing bytes leaves pairs of output vectors interleaved.
    let pairs = len.div_ceil(2);
    let pair_len = count.next_multiple_of(SIDE);
    let mut interleaved = SecretBytes::zeros(pairs * pair_len);
    transpose_bytes(src, src_stride, count, pairs, &mut interleaved, pair_len);

    for (pair, out) in interleaved
        .chunks_exact(pair_len)
        .zip(out.chunks_mut(2 * out_stride))
    {
        let (pair, _) = pair.as_chunks::<2>();
        let (even, odd) = out.split_at_mut(out_stride);
        for (out, [a, b]) in even.iter_mut().zip(pair) {
            *out = (a & 0xf) | (b << 4);
        }
        // Empty for the last pair if `len` is odd.
        for (out, [a, b]) in odd.iter_mut().zip(pair) {
            *out = (a >> 4) | (b & 0xf0);
        }
    }
}

/// Transposes a square of bytes, given as little-endian rows, by swapping ever
/// smaller off-diagonal quarters.
#[inline(always)]
fn transpose_square(rows: &mut [u64; SIDE]) {
    /// Distance between swapped rows, and mask of the parts swapped.
    const STEPS: [(usize, u64); 3] = [
        (4, 0x0000_0000_ffff_ffff),
        (2, 0x0000_ffff_0000_ffff),
        (1, 0x00ff_00ff_00ff_00ff),
    ];
    for (distance, low) in STEPS {
        let shift = 8 * distance;
        for i in (0..SIDE).filter(|i| i & distance == 0) {
            let difference = ((rows[i] >> shift) ^ rows[i + distance]) & low;
            rows[i + distance] ^= difference;
            rows[i] ^= difference << shift;
        }
    }
}

#[cfg(kani)]
mod proofs {
    use super::*;
    use crate::field::{Gf16, Gf256};

    /// Holds for every square, since all loops are bounded by constants.
    #[kani::proof]
    #[kani::unwind(9)]
    fn transpose_square_swaps_indices() {
        let before: [u64; SIDE] = kani::any();
        let mut after = before;
        transpose_square(&mut after);

        let (i, j): (usize, usize) = (kani::any(), kani::any());
        kani::assume(i < SIDE && j < SIDE);
        assert_eq!(after[i].to_le_bytes()[j], before[j].to_le_bytes()[i]);
    }

    /// Stands in for inline assembly, which Kani does not support.
    fn no_barrier<T: ?Sized>(_: &T) {}

    /// Checks `COUNT` vectors of `LEN` elements in `SRC_STRIDE` bytes each.
    fn check_transpose<
        F: BinaryField,
        const COUNT: usize,
        const LEN: usize,
        const SRC_STRIDE: usize,
    >() {
        const OUT_STRIDE: usize = 2 * SIDE;

        let src: [[u8; SRC_STRIDE]; COUNT] = kani::any();
        let mut out = [[0; OUT_STRIDE]; LEN];
        transpose::<F>(
            src.as_flattened(),
            SRC_STRIDE,
            COUNT,
            LEN,
            out.as_flattened_mut(),
            OUT_STRIDE,
        );

        let (s, e): (usize, usize) = (kani::any(), kani::any());
        kani::assume(s < COUNT && e < LEN);
        assert_eq!(field::get::<F>(&out[e], s), field::get::<F>(&src[s], e));
    }

    macro_rules! proofs {
        ($($name:ident: $check:expr;)*) => {$(
            #[kani::proof]
            #[kani::unwind(17)]
            #[kani::stub(zeroize::optimization_barrier, no_barrier)]
            fn $name() {
                $check;
            }
        )*};
    }

    // Squares that fit the matrix, and ones that overhang it on each side.
    proofs! {
        transpose_bytes_square: check_transpose::<Gf256, 8, 8, 8>();
        transpose_bytes_few: check_transpose::<Gf256, 3, 8, 8>();
        transpose_bytes_short: check_transpose::<Gf256, 8, 3, 3>();
        transpose_bytes_overhanging: check_transpose::<Gf256, 9, 9, 9>();
        transpose_nibbles_even: check_transpose::<Gf16, 3, 4, 2>();
        transpose_nibbles_odd: check_transpose::<Gf16, 9, 3, 2>();
    }
}
