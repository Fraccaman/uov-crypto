//! [`Gf256`](crate::field::Gf256) multiplication with carry-less products of
//! bytes (PMULL), on aarch64.
//!
//! The carry-less product of two bytes is a polynomial of degree at most 14,
//! which fits in 16 bits. Products are summed in that form, and a sum is reduced
//! modulo x^8 + x^4 + x^3 + x + 1 once, rather than every product. Unlike table
//! lookups, a scalar needs no preparation beyond a broadcast.
//!
//! Where a sum has a single product, as in [`mul_add`] and [`mul_add_each`],
//! its reduction costs more than the table lookups of the parent module, so
//! those keep the lookups, and only build their tables with carry-less
//! products.
//!
//! Every instruction here, PMULL included, is one that ARM lists as taking a
//! time independent of its data (FEAT_DIT).

use alloc::vec::Vec;
use core::arch::aarch64::{
    uint8x16_t, vdupq_n_p8, vdupq_n_u8, veorq_u8, vget_low_p8, vmull_high_p8, vmull_p8, vmulq_p8,
    vreinterpretq_p8_u8, vreinterpretq_u8_p8, vreinterpretq_u8_p16, vshrq_n_u8, vuzp1q_u8,
    vuzp2q_u8, vzip1q_u8, vzip2q_u8,
};

use fearless_simd::{Level, Neon, Simd, SimdBase, SimdInto, u8x16};

use super::{
    rows::{self, Multiplier},
    shuffle,
};

/// Whether the kernels here exist. They do on aarch64, which has NEON, and so
/// replace the table lookups of the parent module for GF(256).
pub(in crate::field) const SUPPORTED: bool = true;

/// Bytes in a vector.
const BLOCK: usize = 16;

/// Vectors of an accumulator that are summed in registers at a time. A sum
/// takes two of the 32 registers.
const SUMS: usize = 8;

/// Scalars that one vector is multiplied by per pass in [`mul_add_each`].
const EACH_GROUP: usize = 8;

/// A sum of carry-less products of 16 pairs of bytes, unreduced: the 16-bit
/// polynomials of lanes 0 to 7 in `lo`, and of lanes 8 to 15 in `hi`, little
/// endian.
#[derive(Clone, Copy)]
struct Wide {
    lo: uint8x16_t,
    hi: uint8x16_t,
    neon: Neon,
}

fearless_simd::kernel!(
    /// The 16-bit polynomials of the bytes of `x`.
    #[inline]
    fn widen(neon: Neon, x: uint8x16_t) -> Wide {
        let zero = vdupq_n_u8(0);
        Wide {
            lo: vzip1q_u8(x, zero),
            hi: vzip2q_u8(x, zero),
            neon,
        }
    }
);

fearless_simd::kernel!(
    /// Adds the carry-less products of the bytes of `x` and `k` to `sum`.
    #[inline]
    fn add_product(neon: Neon, sum: Wide, x: uint8x16_t, k: uint8x16_t) -> Wide {
        let (x, k) = (vreinterpretq_p8_u8(x), vreinterpretq_p8_u8(k));
        let lo = vmull_p8(vget_low_p8(x), vget_low_p8(k));
        let hi = vmull_high_p8(x, k);
        Wide {
            lo: veorq_u8(sum.lo, vreinterpretq_u8_p16(lo)),
            hi: veorq_u8(sum.hi, vreinterpretq_u8_p16(hi)),
            neon,
        }
    }
);

fearless_simd::kernel!(
    /// Reduces each 16-bit polynomial `l + h x^8` to a byte.
    ///
    /// Since x^8 = 0x1b, a polynomial of degree at most 14 is `l + h * 0x1b`.
    /// The low byte of `h * 0x1b` is what `vmulq_p8` gives. Its high byte comes
    /// from the terms x^4 and x^3 of 0x1b, and is `q = (h >> 4) + (h >> 5)`,
    /// of degree at most 2, whose product with 0x1b fits in a byte. So the
    /// result is `l + (h + q) * 0x1b`, with one multiplication.
    #[inline]
    fn reduce(neon: Neon, sum: Wide) -> uint8x16_t {
        let _ = neon;
        let (l, h) = (vuzp1q_u8(sum.lo, sum.hi), vuzp2q_u8(sum.lo, sum.hi));
        let h = veorq_u8(veorq_u8(h, vshrq_n_u8::<4>(h)), vshrq_n_u8::<5>(h));
        let h = vmulq_p8(vreinterpretq_p8_u8(h), vdupq_n_p8(0x1b));
        veorq_u8(l, vreinterpretq_u8_p8(h))
    }
);

impl Wide {
    #[inline(always)]
    fn zero(neon: Neon) -> Self {
        widen(neon, u8x16::splat(neon, 0).into())
    }

    #[inline(always)]
    fn add(self, x: u8x16<Neon>, k: uint8x16_t) -> Self {
        add_product(self.neon, self, x.into(), k)
    }

    #[inline(always)]
    fn reduce(self) -> u8x16<Neon> {
        reduce(self.neon, self).simd_into(self.neon)
    }
}

/// A scalar broadcast to every byte.
#[inline(always)]
fn broadcast(neon: Neon, scalar: u8) -> uint8x16_t {
    u8x16::splat(neon, scalar).into()
}

#[inline(always)]
fn level() -> Level {
    #[cfg(feature = "std")]
    return Level::new();
    #[cfg(not(feature = "std"))]
    Level::baseline()
}

/// Adds to `acc` the product of each vector in `a` with its scalar.
///
/// Returns `false`, leaving `acc` unchanged, without NEON or if `acc` is
/// shorter than a vector.
#[inline(always)]
pub(in crate::field) fn mul_add_many(acc: &mut [u8], a: &[u8], scalars: &[u8]) -> bool {
    if acc.len() < BLOCK {
        return false;
    }
    let Some(neon) = level().as_neon() else {
        return false;
    };
    sum_rows(neon, acc, a, scalars);
    true
}

/// Adds to each vector in `accs` the sum of products of a row of the upper
/// triangular matrix `a` with `scalars`.
///
/// Returns `false` under the same conditions as [`mul_add_many`], for the
/// vectors of `accs`.
#[inline(always)]
pub(in crate::field) fn mul_add_triangle(accs: &mut [u8], mut a: &[u8], scalars: &[u8]) -> bool {
    let len = accs.len().checked_div(scalars.len()).unwrap_or(0);
    if len < BLOCK {
        return false;
    }
    let Some(neon) = level().as_neon() else {
        return false;
    };
    for (i, acc) in accs.chunks_exact_mut(len).enumerate() {
        let scalars = &scalars[i..];
        let (row, rest) = a.split_at(scalars.len() * len);
        sum_rows(neon, acc, row, scalars);
        a = rest;
    }
    true
}

/// Adds to `acc` the product of each vector in `a` with its scalar. `acc` is
/// at least a vector long.
#[inline(always)]
fn sum_rows(neon: Neon, acc: &mut [u8], a: &[u8], scalars: &[u8]) {
    let len = acc.len();
    let mut at = 0;
    while len - at > SUMS * BLOCK {
        // Leave at least one vector.
        if len - at >= (SUMS + 1) * BLOCK {
            sum_columns::<SUMS>(neon, acc, a, at, SUMS * BLOCK, scalars);
            at += SUMS * BLOCK;
        } else {
            sum_columns::<{ SUMS - 1 }>(neon, acc, a, at, (SUMS - 1) * BLOCK, scalars);
            at += (SUMS - 1) * BLOCK;
        }
    }
    let rest = len - at;
    match rest.div_ceil(BLOCK) {
        1 => sum_columns::<1>(neon, acc, a, at, rest, scalars),
        2 => sum_columns::<2>(neon, acc, a, at, rest, scalars),
        3 => sum_columns::<3>(neon, acc, a, at, rest, scalars),
        4 => sum_columns::<4>(neon, acc, a, at, rest, scalars),
        5 => sum_columns::<5>(neon, acc, a, at, rest, scalars),
        6 => sum_columns::<6>(neon, acc, a, at, rest, scalars),
        7 => sum_columns::<7>(neon, acc, a, at, rest, scalars),
        _ => sum_columns::<SUMS>(neon, acc, a, at, rest, scalars),
    }
}

/// [`sum_rows`] for the `width` bytes from `at` on, which `W` vectors just
/// cover. The last two overlap if `width` is not a multiple of theirs.
#[inline(always)]
fn sum_columns<const W: usize>(
    neon: Neon,
    acc: &mut [u8],
    a: &[u8],
    at: usize,
    width: usize,
    scalars: &[u8],
) {
    let len = acc.len();
    let acc = &mut acc[at..][..width];
    let start = |w| {
        if w + 1 < W { w * BLOCK } else { width - BLOCK }
    };

    let mut sums = [Wide::zero(neon); W];
    for (a, &scalar) in a.chunks_exact(len).zip(scalars) {
        let a = &a[at..][..width];
        let k = broadcast(neon, scalar);
        for (w, sum) in sums.iter_mut().enumerate() {
            *sum = sum.add(u8x16::from_slice(neon, &a[start(w)..][..BLOCK]), k);
        }
    }
    // All loads precede all stores, so overlapping bytes get the same sum
    // twice.
    let mut out = [u8x16::splat(neon, 0); W];
    for (w, (out, sum)) in out.iter_mut().zip(sums).enumerate() {
        *out = u8x16::from_slice(neon, &acc[start(w)..][..BLOCK]) ^ sum.reduce();
    }
    for (w, out) in out.iter().enumerate() {
        out.store_slice(&mut acc[start(w)..][..BLOCK]);
    }
}

/// Adds to `acc` the product of `a` with `scalar`, with table lookups.
///
/// Returns `false`, leaving `acc` unchanged, without NEON.
#[inline(always)]
pub(in crate::field) fn mul_add(acc: &mut [u8], a: &[u8], scalar: u8) -> bool {
    let Some(neon) = level().as_neon() else {
        return false;
    };
    neon.vectorize(
        #[inline(always)]
        || {
            let (lo, hi) = nibble_tables(neon, scalar);
            let len = acc.len();
            if len < BLOCK {
                shuffle::add_product(neon, acc, a, lo, hi);
                return;
            }
            // A last block that overlaps the one before, rather than a copy of
            // the rest, as the parent module has. It gets its sum before any
            // store, so that no load waits for one, and overlapping bytes get
            // the same sum twice.
            let start = len - BLOCK;
            let last = (!len.is_multiple_of(BLOCK)).then(|| {
                let x = u8x16::from_slice(neon, &a[start..]);
                u8x16::from_slice(neon, &acc[start..]) ^ shuffle::product(x, lo, hi)
            });
            let (acc_blocks, _) = acc.as_chunks_mut::<BLOCK>();
            let (a_blocks, _) = a.as_chunks::<BLOCK>();
            for (r, x) in acc_blocks.iter_mut().zip(a_blocks) {
                let x = u8x16::from_slice(neon, x);
                (u8x16::from_slice(neon, r) ^ shuffle::product(x, lo, hi)).store_slice(r);
            }
            if let Some(last) = last {
                last.store_slice(&mut acc[start..]);
            }
        },
    );
    true
}

/// Adds to each vector in `accs`, `stride` bytes apart, the product of `a` with
/// its scalar.
///
/// Table lookups do this faster than carry-less products, which would each
/// need a reduction.
///
/// Returns `false`, leaving `accs` unchanged, without NEON.
#[inline(always)]
pub(in crate::field) fn mul_add_each(
    accs: &mut [u8],
    stride: usize,
    a: &[u8],
    scalars: &[u8],
) -> bool {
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

/// The products of `scalar` with every low nibble, and with every high nibble,
/// as [`shuffle`] looks them up.
#[inline(always)]
fn nibble_tables(neon: Neon, scalar: u8) -> (u8x16<Neon>, u8x16<Neon>) {
    /// Every low nibble.
    const NIBBLES: [u8; BLOCK] = {
        let mut nibbles = [0; BLOCK];
        let mut i = 0;
        while i < BLOCK {
            nibbles[i] = i as u8;
            i += 1;
        }
        nibbles
    };

    let nibbles = u8x16::from_slice(neon, &NIBBLES);
    let lo = Wide::zero(neon).add(nibbles, broadcast(neon, scalar));
    let lo = reduce_short(neon, lo).simd_into(neon);
    // High nibbles are low ones times x^4.
    let hi = Wide::zero(neon).add(lo, broadcast(neon, 0x10));
    (lo, reduce_short(neon, hi).simd_into(neon))
}

fearless_simd::kernel!(
    /// [`reduce`] for polynomials of degree at most 11, which a single
    /// multiplication by 0x1b reduces.
    #[inline]
    fn reduce_short(neon: Neon, sum: Wide) -> uint8x16_t {
        let _ = neon;
        let (l, h) = (vuzp1q_u8(sum.lo, sum.hi), vuzp2q_u8(sum.lo, sum.hi));
        let h = vmulq_p8(vreinterpretq_p8_u8(h), vdupq_n_p8(0x1b));
        veorq_u8(l, vreinterpretq_u8_p8(h))
    }
);

/// Multiplication by a scalar for [`rows::run`].
#[derive(Clone, Copy)]
struct Pmull(uint8x16_t);

impl Multiplier<Neon, u8x16<Neon>> for Pmull {
    /// The scalar in every byte. A broadcast from memory would show LLVM that
    /// the halves are equal, and it would then extract the high half of each
    /// vector for PMULL rather than use PMULL2.
    type Prepared = [u8; BLOCK];
    type Sum = Wide;

    #[inline(always)]
    fn load(simd: Neon, prepared: &[u8; BLOCK]) -> Self {
        Self(u8x16::from_slice(simd, prepared).into())
    }

    #[inline(always)]
    fn start(x: u8x16<Neon>) -> Wide {
        widen(x.simd, x.into())
    }

    #[inline(always)]
    fn add(self, sum: Wide, x: u8x16<Neon>) -> Wide {
        sum.add(x, self.0)
    }

    #[inline(always)]
    fn finish(sum: Wide) -> u8x16<Neon> {
        sum.reduce()
    }
}

/// [`rows::mul_add_rows`] for GF(256).
///
/// Returns `false`, leaving `accs` unchanged, without NEON or if vectors do not
/// fit in the registers.
///
/// Copies of the scalars are not wiped, so they must be public.
#[inline(always)]
pub(in crate::field) fn mul_add_rows<'a>(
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
    let scalars: Vec<[u8; BLOCK]> = scalars.iter().map(|&x| [x; BLOCK]).collect();
    rows::run::<Neon, u8x16<Neon>, Pmull>(neon, accs, len, rows, &scalars);
    true
}

#[cfg(test)]
mod tests {
    use alloc::vec::Vec;

    use super::*;
    use crate::field::Gf256;

    /// Bytes that differ from one position to the next, without short periods.
    fn bytes(len: usize, seed: usize) -> Vec<u8> {
        (0..len)
            .map(|i| ((i * 167 + seed * 31) >> 3) as u8 ^ (i * seed) as u8)
            .collect()
    }

    /// `acc += scalar * a`, one byte at a time.
    fn reference(acc: &mut [u8], a: &[u8], scalar: u8) {
        Gf256::mul_add_bitsliced(acc, a, scalar);
    }

    /// Every scalar, for lengths around every block boundary.
    #[test]
    fn mul_add_matches_reference() {
        let data = bytes(2 * 301, 1);
        for len in 0..=300 {
            // Start at an odd offset, so that blocks are not aligned.
            let (acc, a) = (&data[1..][..len], &data[301..][..len]);
            for scalar in 0..=u8::MAX {
                let (mut got, mut want) = (acc.to_vec(), acc.to_vec());
                assert!(mul_add(&mut got, a, scalar));
                reference(&mut want, a, scalar);
                assert_eq!(got, want, "length {len}, scalar {scalar}");
            }
        }
    }

    /// Every scalar in one call, which leaves a partial group, with gaps
    /// between the vectors that must not change.
    #[test]
    fn mul_add_each_matches_reference() {
        let scalars: Vec<u8> = (0..=u8::MAX).chain([7, 0, 255]).collect();
        for len in 0..=300 {
            let stride = len + 1 + len % 17;
            let accs = bytes(scalars.len() * stride + 5, len);
            let a = bytes(len, len + 1);
            let mut got = accs.clone();
            assert!(mul_add_each(&mut got[3..], stride, &a, &scalars));
            let mut want = accs;
            for (i, &scalar) in scalars.iter().enumerate() {
                reference(&mut want[3 + i * stride..][..len], &a, scalar);
            }
            assert_eq!(got, want, "length {len}");
        }
    }

    /// Every scalar in one sum, so that reductions see sums of many products.
    #[test]
    fn mul_add_many_matches_reference() {
        let scalars: Vec<u8> = (0..=u8::MAX).rev().collect();
        for len in 0..=300 {
            let acc = bytes(len + 1, len);
            let a = bytes(scalars.len() * len + 1, len + 2);
            let (acc, a) = (&acc[1..], &a[1..]);
            let mut got = acc.to_vec();
            if !mul_add_many(&mut got, a, &scalars) {
                assert!(len < BLOCK);
                continue;
            }
            let mut want = acc.to_vec();
            for (a, &scalar) in a.chunks_exact(len).zip(&scalars) {
                reference(&mut want, a, scalar);
            }
            assert_eq!(got, want, "length {len}");
        }
    }

    /// Every scalar, over the lengths.
    #[test]
    fn mul_add_triangle_matches_reference() {
        for len in 0..=300 {
            for n in [1, 2, 9, 23] {
                let accs = bytes(n * len, len);
                let a = bytes(n * (n + 1) / 2 * len, len + n);
                let scalars: Vec<u8> = (0..n).map(|i| (len * 23 + i * 11) as u8).collect();
                let mut got = accs.clone();
                if !mul_add_triangle(&mut got, &a, &scalars) {
                    assert!(len < BLOCK);
                    continue;
                }
                let mut want = accs;
                let mut entries = a.chunks_exact(len);
                for (i, acc) in want.chunks_exact_mut(len).enumerate() {
                    for &scalar in &scalars[i..] {
                        reference(acc, entries.next().unwrap(), scalar);
                    }
                }
                assert_eq!(got, want, "length {len}, {n} rows");
            }
        }
    }

    /// Every scalar, for rows of different lengths, including none.
    #[test]
    fn mul_add_rows_matches_reference() {
        const ROWS: [usize; 4] = [5, 0, 3, 1];
        let scalars_of = |x: u8| core::array::from_fn::<u8, 5, _>(|i| x.wrapping_add(i as u8));
        for len in 0..=300 {
            let accs = bytes(ROWS.len() * len, len);
            let data = bytes(9 * len, len + 3);
            for x in (0..=u8::MAX).step_by(5) {
                let scalars = scalars_of(x);
                let mut rest = &data[..];
                let rows: Vec<&[u8]> = ROWS
                    .iter()
                    .map(|count| rest.split_off(..count * len).unwrap())
                    .collect();
                let mut got = accs.clone();
                let supported = (BLOCK..=rows::MAX_SUMS * BLOCK).contains(&len);
                let done = mul_add_rows(&mut got, len, rows.iter().copied(), &scalars);
                assert_eq!(done, supported);
                let mut want = accs.clone();
                if done {
                    for (acc, row) in want.chunks_exact_mut(len).zip(&rows) {
                        let scalars = &scalars[scalars.len() - row.len() / len..];
                        for (a, &scalar) in row.chunks_exact(len).zip(scalars) {
                            reference(acc, a, scalar);
                        }
                    }
                }
                assert_eq!(got, want, "length {len}, scalars from {x}");
            }
        }
    }
}
