//! [`Gf16`](crate::field::Gf16) multiplication with carry-less products of
//! bytes (PMUL), on aarch64.
//!
//! The carry-less product of two elements is a polynomial of degree at most 6,
//! which fits in a byte. So one instruction multiplies a scalar by every
//! nibble, and three more reduce the products to a table for [`shuffle`]. That
//! is faster than to combine the products of the scalar with each bit.
//!
//! [`mul_add_many`] needs a table per vector of `a`. If the vectors are short,
//! it multiplies them without tables, and reduces only the sum.
//!
//! Every instruction here, PMUL included, is one that ARM lists as taking a
//! time independent of its data (FEAT_DIT).

use alloc::vec;
use core::{
    arch::aarch64::{uint8x16_t, vmulq_p8, vreinterpretq_p8_u8, vreinterpretq_u8_p8},
    iter,
};

use fearless_simd::{Neon, SimdBase, SimdInto, u8x16};

use super::{
    BATCH, BLOCK, level,
    rows::{self, Multiplier, Nibbles},
    shuffle::{self, Table},
};
use crate::secret::SecretBytes;

/// Whether the kernels here exist.
pub(super) const SUPPORTED: bool = true;

/// Scalars that one vector is multiplied by per pass in [`mul_add_each`].
const EACH_GROUP: usize = 8;

/// Length up to which [`mul_add_many`] is faster with the products of
/// [`Direct`] than with tables, measured on an Apple M3 Max.
const DIRECT_MAX_LEN: usize = 96;

/// Every element.
const NIBBLES: [u8; BLOCK] = {
    let mut nibbles = [0; BLOCK];
    let mut i = 0;
    while i < BLOCK {
        nibbles[i] = i as u8;
        i += 1;
    }
    nibbles
};

fearless_simd::kernel!(
    /// The carry-less products of the bytes of `x` and `k`, without the terms
    /// of degree 8 and above.
    #[inline]
    fn carry_less(neon: Neon, x: uint8x16_t, k: uint8x16_t) -> uint8x16_t {
        let _ = neon;
        let (x, k) = (vreinterpretq_p8_u8(x), vreinterpretq_p8_u8(k));
        vreinterpretq_u8_p8(vmulq_p8(x, k))
    }
);

/// [`carry_less`] for the vectors of fearless_simd.
#[inline(always)]
fn multiply(x: u8x16<Neon>, k: u8x16<Neon>) -> u8x16<Neon> {
    carry_less(x.simd, x.into(), k.into()).simd_into(x.simd)
}

/// Reduces carry-less products of elements, or sums of them.
///
/// They are polynomials `l + h x^4`, with `h` of degree at most 2. As
/// `h * (x^4 + x + 1)` has the same high part `h`, adding it leaves only an
/// element.
#[inline(always)]
fn reduce(p: u8x16<Neon>) -> u8x16<Neon> {
    p ^ multiply(p >> 4, u8x16::splat(p.simd, 0x13))
}

/// The products of `scalar` with every low nibble, and with every high nibble,
/// as [`shuffle`] looks them up.
#[inline(always)]
fn nibble_tables(neon: Neon, scalar: u8) -> (u8x16<Neon>, u8x16<Neon>) {
    let nibbles = u8x16::from_slice(neon, &NIBBLES);
    let lo = reduce(multiply(nibbles, u8x16::splat(neon, scalar)));
    // The high nibble is a separate element.
    (lo, lo << 4)
}

/// Stores the tables of `scalars` in `out`, one per scalar.
#[inline(always)]
fn store_tables(neon: Neon, out: &mut [Table], scalars: &[u8]) {
    for ([out_lo, out_hi], &scalar) in out.iter_mut().zip(scalars) {
        let (lo, hi) = nibble_tables(neon, scalar);
        lo.store_slice(out_lo);
        hi.store_slice(out_hi);
    }
}

/// Adds to `acc` the product of `a` with `scalar`.
///
/// Returns `false`, leaving `acc` unchanged, without NEON.
#[inline(always)]
pub(super) fn mul_add(acc: &mut [u8], a: &[u8], scalar: u8) -> bool {
    let Some(neon) = level().as_neon() else {
        return false;
    };
    let (lo, hi) = nibble_tables(neon, scalar);
    shuffle::add_product(neon, acc, a, lo, hi);
    true
}

/// Adds to `acc` the product of each vector in `a` with its scalar.
///
/// Returns `false` under the same conditions as [`mul_add`].
#[inline(always)]
pub(super) fn mul_add_many(acc: &mut [u8], a: &[u8], scalars: &[u8]) -> bool {
    let Some(neon) = level().as_neon() else {
        return false;
    };
    let len = acc.len();
    if len == 0 {
        return true;
    }
    if (BLOCK..=DIRECT_MAX_LEN).contains(&len) {
        rows::run::<_, _, Direct>(neon, acc, len, iter::once(a), scalars);
        return true;
    }
    let mut tables = [Table::default(); BATCH];
    for (a, scalars) in a.chunks(BATCH * len).zip(scalars.chunks(BATCH)) {
        store_tables(neon, &mut tables, scalars);
        shuffle::kernel_many(neon, acc, a, &tables[..scalars.len()]);
    }
    true
}

/// Adds to each vector in `accs` the sum of products of a row of the upper
/// triangular matrix `a` with `scalars`.
///
/// Returns `false` under the same conditions as [`mul_add`].
#[inline(always)]
pub(super) fn mul_add_triangle(accs: &mut [u8], a: &[u8], scalars: &[u8]) -> bool {
    let Some(neon) = level().as_neon() else {
        return false;
    };
    if accs.is_empty() {
        return true;
    }
    let len = accs.len() / scalars.len();
    let mut tables = SecretBytes::zeros(scalars.len() * size_of::<Table>());
    let (tables, _) = tables.as_chunks_mut().0.as_chunks_mut();
    store_tables(neon, tables, scalars);
    shuffle::kernel_triangle(neon, accs, len, a, tables);
    true
}

/// Adds to each vector in `accs`, `stride` bytes apart, the product of `a` with
/// its scalar.
///
/// Returns `false` under the same conditions as [`mul_add`].
#[inline(always)]
pub(super) fn mul_add_each(accs: &mut [u8], stride: usize, a: &[u8], scalars: &[u8]) -> bool {
    let Some(neon) = level().as_neon() else {
        return false;
    };
    if a.is_empty() {
        return true;
    }
    let mut accs = accs.chunks_mut(stride);
    let (groups, rest) = scalars.as_chunks::<EACH_GROUP>();
    for group in groups {
        // Not `array::map`, whose closures are not reliably inlined.
        let mut tables = [(u8x16::splat(neon, 0), u8x16::splat(neon, 0)); EACH_GROUP];
        for (table, &scalar) in tables.iter_mut().zip(group) {
            *table = nibble_tables(neon, scalar);
        }
        shuffle::add_each(neon, &mut accs, a, tables);
    }
    for &scalar in rest {
        shuffle::add_each(neon, &mut accs, a, [nibble_tables(neon, scalar)]);
    }
    true
}

/// Multiplication by a scalar for [`rows::run`] without tables. It takes as many
/// instructions as two lookups, but the scalar needs no preparation beyond a
/// broadcast.
#[derive(Clone, Copy)]
struct Direct(u8x16<Neon>);

impl Multiplier<Neon, u8x16<Neon>> for Direct {
    type Prepared = u8;

    /// Sums of carry-less products with the low and with the high nibbles.
    type Sum = [u8x16<Neon>; 2];

    #[inline(always)]
    fn load(neon: Neon, &scalar: &u8) -> Self {
        Self(u8x16::splat(neon, scalar))
    }

    #[inline(always)]
    fn start(x: u8x16<Neon>) -> Self::Sum {
        [x & 0x0f, x >> 4]
    }

    #[inline(always)]
    fn add(self, [lo, hi]: Self::Sum, x: u8x16<Neon>) -> Self::Sum {
        [
            lo ^ multiply(x & 0x0f, self.0),
            hi ^ multiply(x >> 4, self.0),
        ]
    }

    #[inline(always)]
    fn finish([lo, hi]: Self::Sum) -> u8x16<Neon> {
        reduce(lo) ^ (reduce(hi) << 4)
    }
}

/// [`rows::mul_add_rows`] for GF(16).
///
/// Returns `false`, leaving `accs` unchanged, without NEON or if vectors do not
/// fit in the registers.
///
/// Copies of the scalars are not wiped, so they must be public.
#[inline(always)]
pub(super) fn mul_add_rows<'a>(
    accs: &mut [u8],
    len: usize,
    rows: impl Iterator<Item = &'a [u8]>,
    scalars: &[u8],
) -> bool {
    if !(BLOCK..=rows::MAX_SUMS * BLOCK).contains(&len) {
        return false;
    }
    let Some(neon) = level().as_neon() else {
        return false;
    };
    let mut tables = vec![Table::default(); scalars.len()];
    store_tables(neon, &mut tables, scalars);
    rows::run::<Neon, u8x16<Neon>, Nibbles<_>>(neon, accs, len, rows, &tables);
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::Gf16;

    /// Every scalar, against the bitsliced products with every nibble.
    #[test]
    fn nibble_tables_match_bitsliced() {
        let neon = level().as_neon().expect("aarch64 has NEON");
        for scalar in 0..16 {
            let mut got = [Table::default()];
            store_tables(neon, &mut got, &[scalar]);
            let mut want = Table::default();
            Gf16::mul_add_bitsliced(&mut want[0], &NIBBLES, scalar);
            Gf16::mul_add_bitsliced(&mut want[1], &NIBBLES.map(|x| x << 4), scalar);
            assert_eq!(got, [want], "scalar {scalar}");
        }
    }

    /// Every scalar with every byte, for a length with products by [`Direct`].
    #[test]
    fn mul_add_many_matches_bitsliced() {
        const LEN: usize = 32;
        const { assert!(LEN <= DIRECT_MAX_LEN) };
        let bytes: [u8; 256] = core::array::from_fn(|i| i as u8);
        for a in bytes.as_chunks::<LEN>().0 {
            for scalar in 0..16 {
                let (mut got, mut want) = ([0x5a; LEN], [0x5a; LEN]);
                assert!(mul_add_many(&mut got, a, &[scalar]));
                Gf16::mul_add_bitsliced(&mut want, a, scalar);
                assert_eq!(got, want, "scalar {scalar}");
            }
        }
    }
}
