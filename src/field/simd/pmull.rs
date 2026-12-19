//! [`Gf256`](crate::field::Gf256) multiplication with carry-less products of
//! bytes (PMULL), on aarch64.
//!
//! The carry-less product of two bytes is a polynomial of degree at most 14,
//! which fits in 16 bits. Products are summed in that form, and a sum is reduced
//! modulo x^8 + x^4 + x^3 + x + 1 once, rather than every product. Unlike table
//! lookups, a scalar needs no preparation beyond a broadcast.
//!
//! [`mul_add_matrix`] shares the loads of vectors between sums as well.
//!
//! Where a sum has a single product, as in [`mul_add`] and [`mul_add_each`],
//! its reduction costs more than the table lookups of [`shuffle`], so those
//! keep the lookups, and only build their tables with carry-less products.
//!
//! Every instruction here, PMULL included, is one that ARM lists as taking a
//! time independent of its data (FEAT_DIT).

use core::arch::aarch64::{
    uint8x16_t, uint16x8_t, vdupq_n_p8, vdupq_n_u16, vdupq_n_u32, veorq_u8, veorq_u16, vmulq_p8,
    vqtbl1q_u8, vreinterpretq_p8_u8, vreinterpretq_u8_p8, vreinterpretq_u8_u16,
    vreinterpretq_u8_u32, vshrq_n_u8, vuzp1q_u8, vuzp2q_u8,
};
#[cfg(feature = "asm")]
use core::arch::asm;
use core::hint::black_box;

use fearless_simd::{Neon, Simd, SimdBase, SimdInto, u8x16};

use super::{
    BLOCK, level,
    rows::{self, Nibbles},
    shuffle,
};

/// Whether the kernels here exist. They do on aarch64, which has NEON, and so
/// replace the table lookups of [`shuffle`] and [`rows`] for GF(256).
pub(super) const SUPPORTED: bool = true;

/// Vectors of an accumulator that are summed in registers at a time. A sum
/// takes two of the 32 registers.
const SUMS: usize = 8;

/// Vectors of an accumulator that [`mul_add_matrix`] sums in registers at a time,
/// for several accumulators.
const MATRIX_SUMS: usize = 4;

/// With `asm`, the most vectors whose sums are split in two, over alternating
/// pairs of scalars. With products and additions fused, a few sums would
/// otherwise wait for their previous addition. Unfused, splitting does not help.
const MAX_SPLIT: usize = 4;

/// Scalars that one vector is multiplied by per pass in [`mul_add_each`].
const EACH_GROUP: usize = 8;

/// A sum of carry-less products of 16 pairs of bytes, unreduced: the 16-bit
/// polynomials of lanes 0 to 7 in `lo`, and of lanes 8 to 15 in `hi`, little
/// endian.
#[derive(Clone, Copy)]
struct Wide {
    lo: uint16x8_t,
    hi: uint16x8_t,
    neon: Neon,
}

fearless_simd::kernel!(
    /// The empty sum.
    #[inline]
    fn zero(neon: Neon) -> Wide {
        let zero = vdupq_n_u16(0);
        Wide {
            lo: zero,
            hi: zero,
            neon,
        }
    }
);

fearless_simd::kernel!(
    /// Adds two sums.
    #[inline]
    fn merge(neon: Neon, a: Wide, b: Wide) -> Wide {
        Wide {
            lo: veorq_u16(a.lo, b.lo),
            hi: veorq_u16(a.hi, b.hi),
            neon,
        }
    }
);

#[cfg(not(feature = "asm"))]
fearless_simd::kernel!(
    /// Adds the carry-less products of the bytes of `x` and `k` to `sum`.
    #[inline]
    fn add_product(neon: Neon, sum: Wide, x: uint8x16_t, k: uint8x16_t) -> Wide {
        use core::arch::aarch64::{vget_low_p8, vmull_high_p8, vmull_p8, vreinterpretq_u16_p16};

        let (x, k) = (vreinterpretq_p8_u8(x), vreinterpretq_p8_u8(k));
        let lo = vmull_p8(vget_low_p8(x), vget_low_p8(k));
        let hi = vmull_high_p8(x, k);
        Wide {
            lo: veorq_u16(sum.lo, vreinterpretq_u16_p16(lo)),
            hi: veorq_u16(sum.hi, vreinterpretq_u16_p16(hi)),
            neon,
        }
    }
);

#[cfg(feature = "asm")]
fearless_simd::kernel!(
    /// Adds the carry-less products of the bytes of `x` and `k` to `sum`.
    ///
    /// Apple cores run PMULL and an EOR right after it as one operation if the
    /// EOR overwrites the product. LLVM does not choose registers that way.
    #[inline]
    fn add_product(neon: Neon, sum: Wide, x: uint8x16_t, k: uint8x16_t) -> Wide {
        let (lo, hi);
        // SAFETY: the instructions are in NEON, whose support `neon` proves.
        // They read and write only the operands, in registers: no memory, stack
        // or flags. Outputs depend only on inputs.
        #[allow(unsafe_code)]
        unsafe {
            asm!(
                "pmull {lo:v}.8h, {x:v}.8b, {k:v}.8b",
                "eor {lo:v}.16b, {lo:v}.16b, {sum_lo:v}.16b",
                "pmull2 {hi:v}.8h, {x:v}.16b, {k:v}.16b",
                "eor {hi:v}.16b, {hi:v}.16b, {sum_hi:v}.16b",
                x = in(vreg) x,
                k = in(vreg) k,
                sum_lo = in(vreg) sum.lo,
                sum_hi = in(vreg) sum.hi,
                // Not `lateout`: both are written before the last input is read.
                lo = out(vreg) lo,
                hi = out(vreg) hi,
                options(pure, nomem, nostack, preserves_flags),
            );
        }
        Wide { lo, hi, neon }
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
        let (lo, hi) = (vreinterpretq_u8_u16(sum.lo), vreinterpretq_u8_u16(sum.hi));
        let (l, h) = (vuzp1q_u8(lo, hi), vuzp2q_u8(lo, hi));
        let h = veorq_u8(veorq_u8(h, vshrq_n_u8::<4>(h)), vshrq_n_u8::<5>(h));
        let h = vmulq_p8(vreinterpretq_p8_u8(h), vdupq_n_p8(0x1b));
        veorq_u8(l, vreinterpretq_u8_p8(h))
    }
);

impl Wide {
    #[inline(always)]
    fn zero(neon: Neon) -> Self {
        zero(neon)
    }

    #[inline(always)]
    fn add(self, x: u8x16<Neon>, k: uint8x16_t) -> Self {
        add_product(self.neon, self, x.into(), k)
    }

    #[inline(always)]
    fn merge(self, other: Self) -> Self {
        merge(self.neon, self, other)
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

/// For each of four bytes, the indices that copy it to a whole vector.
type Lanes = [uint8x16_t; 4];

/// The [`Lanes`], whose values LLVM cannot see.
///
/// If it knew that the halves of a broadcast scalar are equal, it could move
/// the high half of each vector for PMULL rather than use PMULL2, depending on
/// the number of codegen units. Nothing but speed relies on this.
#[inline(always)]
fn lanes(neon: Neon) -> Lanes {
    static LANES: [[u8; BLOCK]; 4] = [[0; BLOCK], [1; BLOCK], [2; BLOCK], [3; BLOCK]];
    let [a, b, c, d] = black_box(&LANES);
    [
        u8x16::from_slice(neon, a).into(),
        u8x16::from_slice(neon, b).into(),
        u8x16::from_slice(neon, c).into(),
        u8x16::from_slice(neon, d).into(),
    ]
}

fearless_simd::kernel!(
    /// Four scalars, each broadcast with one of the [`lanes`].
    #[inline]
    fn broadcast_each(neon: Neon, scalars: [u8; 4], lanes: Lanes) -> [uint8x16_t; 4] {
        let _ = neon;
        let k = vreinterpretq_u8_u32(vdupq_n_u32(u32::from_le_bytes(scalars)));
        let [a, b, c, d] = lanes;
        [
            vqtbl1q_u8(k, a),
            vqtbl1q_u8(k, b),
            vqtbl1q_u8(k, c),
            vqtbl1q_u8(k, d),
        ]
    }
);

/// Adds to `acc` the product of each vector in `a` with its scalar.
///
/// Returns `false`, leaving `acc` unchanged, without NEON or if `acc` is
/// shorter than a vector.
#[inline(always)]
pub(super) fn mul_add_many(acc: &mut [u8], a: &[u8], scalars: &[u8]) -> bool {
    if acc.len() < BLOCK {
        return false;
    }
    let Some(neon) = level().as_neon() else {
        return false;
    };
    sum_rows(neon, lanes(neon), acc, a, scalars);
    true
}

/// Adds to each vector in `accs` the sum of products of a row of the upper
/// triangular matrix `a` with `scalars`.
///
/// Returns `false` under the same conditions as [`mul_add_many`], for the
/// vectors of `accs`.
#[inline(always)]
pub(super) fn mul_add_triangle(accs: &mut [u8], mut a: &[u8], scalars: &[u8]) -> bool {
    let len = accs.len().checked_div(scalars.len()).unwrap_or(0);
    if len < BLOCK {
        return false;
    }
    let Some(neon) = level().as_neon() else {
        return false;
    };
    let lanes = lanes(neon);
    for (i, acc) in accs.chunks_exact_mut(len).enumerate() {
        let scalars = &scalars[i..];
        let (row, rest) = a.split_at(scalars.len() * len);
        sum_rows(neon, lanes, acc, row, scalars);
        a = rest;
    }
    true
}

/// Adds to `acc` the product of each vector in `a` with its scalar. `acc` is
/// at least a vector long.
#[inline(always)]
fn sum_rows(neon: Neon, lanes: Lanes, acc: &mut [u8], a: &[u8], scalars: &[u8]) {
    let len = acc.len();
    let mut at = 0;
    while len - at > SUMS * BLOCK {
        // Leave at least one vector.
        if len - at >= (SUMS + 1) * BLOCK {
            sum_columns::<SUMS>(neon, lanes, acc, a, at, SUMS * BLOCK, scalars);
            at += SUMS * BLOCK;
        } else {
            sum_columns::<{ SUMS - 1 }>(neon, lanes, acc, a, at, (SUMS - 1) * BLOCK, scalars);
            at += (SUMS - 1) * BLOCK;
        }
    }
    let rest = len - at;
    match rest.div_ceil(BLOCK) {
        1 => sum_columns::<1>(neon, lanes, acc, a, at, rest, scalars),
        2 => sum_columns::<2>(neon, lanes, acc, a, at, rest, scalars),
        3 => sum_columns::<3>(neon, lanes, acc, a, at, rest, scalars),
        4 => sum_columns::<4>(neon, lanes, acc, a, at, rest, scalars),
        5 => sum_columns::<5>(neon, lanes, acc, a, at, rest, scalars),
        6 => sum_columns::<6>(neon, lanes, acc, a, at, rest, scalars),
        7 => sum_columns::<7>(neon, lanes, acc, a, at, rest, scalars),
        _ => sum_columns::<SUMS>(neon, lanes, acc, a, at, rest, scalars),
    }
}

/// [`sum_rows`] for the `width` bytes from `at` on, which `W` vectors just
/// cover. The last two overlap if `width` is not a multiple of theirs.
#[inline(always)]
fn sum_columns<const W: usize>(
    neon: Neon,
    lanes: Lanes,
    acc: &mut [u8],
    a: &[u8],
    at: usize,
    width: usize,
    scalars: &[u8],
) {
    let len = acc.len();
    let acc = &mut acc[at..][..width];

    let mut sums = [[Wide::zero(neon); W]; 2];
    let second = usize::from(cfg!(feature = "asm") && W <= MAX_SPLIT);
    let (groups, rest) = scalars.as_chunks::<4>();
    let (a, a_rest) = a.split_at(groups.len() * 4 * len);
    for (a, &scalars) in a.chunks_exact(4 * len).zip(groups) {
        let [k0, k1, k2, k3] = broadcast_each(neon, scalars, lanes);
        let (a, b) = a.split_at(2 * len);
        add_pair(neon, &mut sums[0], a, at, width, [k0, k1]);
        add_pair(neon, &mut sums[second], b, at, width, [k2, k3]);
    }
    // Not `zip` here and below, whose iterators are not reliably inlined.
    let [mut sums, others] = sums;
    for (w, sum) in sums.iter_mut().enumerate() {
        *sum = sum.merge(others[w]);
    }
    for (a, &scalar) in a_rest.chunks_exact(len).zip(rest) {
        let a = &a[at..][..width];
        let k = broadcast(neon, scalar);
        for (w, sum) in sums.iter_mut().enumerate() {
            *sum = sum.add(load::<W>(neon, a, w), k);
        }
    }
    add_sums(neon, acc, sums);
}

/// Adds the reduced `sums` to `acc`, which `W` vectors just cover.
#[inline(always)]
fn add_sums<const W: usize>(neon: Neon, acc: &mut [u8], sums: [Wide; W]) {
    // All loads precede all stores, so overlapping bytes get the same sum
    // twice.
    let mut out = load_all::<W>(neon, acc);
    for (w, out) in out.iter_mut().enumerate() {
        *out ^= sums[w].reduce();
    }
    let width = acc.len();
    for (w, out) in out.iter().enumerate() {
        out.store_slice(&mut acc[start::<W>(width, w)..][..BLOCK]);
    }
}

/// Adds the products of the two vectors in `a` with their scalars, which are
/// broadcast, to `sums`, for the `width` bytes from `at` on.
///
/// LLVM adds two products to a sum with one EOR3 where SHA3 instructions are
/// enabled at compile time, as for Apple targets.
#[inline(always)]
fn add_pair<const W: usize>(
    neon: Neon,
    sums: &mut [Wide; W],
    a: &[u8],
    at: usize,
    width: usize,
    [kx, ky]: [uint8x16_t; 2],
) {
    let (x, y) = a.split_at(a.len() / 2);
    let (x, y) = (&x[at..][..width], &y[at..][..width]);
    for (w, sum) in sums.iter_mut().enumerate() {
        *sum = sum
            .add(load::<W>(neon, x, w), kx)
            .add(load::<W>(neon, y, w), ky);
    }
}

/// Where vector `w` of the `W` that cover `width` bytes starts.
#[inline(always)]
fn start<const W: usize>(width: usize, w: usize) -> usize {
    if w + 1 < W { w * BLOCK } else { width - BLOCK }
}

/// Vector `w` of the `W` that cover `a`.
#[inline(always)]
fn load<const W: usize>(neon: Neon, a: &[u8], w: usize) -> u8x16<Neon> {
    u8x16::from_slice(neon, &a[start::<W>(a.len(), w)..][..BLOCK])
}

/// The `W` vectors that cover `a`.
#[inline(always)]
fn load_all<const W: usize>(neon: Neon, a: &[u8]) -> [u8x16<Neon>; W] {
    let mut vectors = [u8x16::splat(neon, 0); W];
    for (w, vector) in vectors.iter_mut().enumerate() {
        *vector = load::<W>(neon, a, w);
    }
    vectors
}

/// Adds to `acc` the product of `a` with `scalar`, with table lookups.
///
/// Returns `false`, leaving `acc` unchanged, without NEON.
#[inline(always)]
pub(super) fn mul_add(acc: &mut [u8], a: &[u8], scalar: u8) -> bool {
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
            } else {
                rows::add_overlapping::<_, u8x16<_>, _>(neon, acc, a, Nibbles { lo, hi });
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

/// Adds to every vector of `len` bytes in `accs` the products of the vectors in
/// `a` with its column of `scalars`, which has a row per vector in `a`.
///
/// Returns `false`, leaving `accs` unchanged, without NEON or if vectors are
/// shorter than a block.
#[inline(always)]
pub(in crate::field) fn mul_add_matrix(
    accs: &mut [u8],
    len: usize,
    a: &[u8],
    scalars: &[u8],
) -> bool {
    if len < BLOCK {
        return false;
    }
    let Some(neon) = level().as_neon() else {
        return false;
    };
    let mut at = 0;
    while at < len {
        let rest = len - at;
        // Leave at least one vector, or none.
        let width = if rest <= MATRIX_SUMS * BLOCK {
            rest
        } else if rest < (MATRIX_SUMS + 1) * BLOCK {
            (MATRIX_SUMS - 1) * BLOCK
        } else {
            MATRIX_SUMS * BLOCK
        };
        // At most 16 registers for sums. With 18, LLVM may spill some, depending
        // on the number of codegen units.
        match width.div_ceil(BLOCK) {
            1 => matrix_columns::<1, 3>(neon, accs, len, at, width, a, scalars),
            2 => matrix_columns::<2, 3>(neon, accs, len, at, width, a, scalars),
            3 => matrix_columns::<3, 2>(neon, accs, len, at, width, a, scalars),
            _ => matrix_columns::<4, 2>(neon, accs, len, at, width, a, scalars),
        }
        at += width;
    }
    true
}

/// [`mul_add_matrix`] for the `width` bytes from `at` on, which `W` vectors just
/// cover, `R` accumulators at a time.
#[inline(always)]
fn matrix_columns<const W: usize, const R: usize>(
    neon: Neon,
    accs: &mut [u8],
    len: usize,
    at: usize,
    width: usize,
    a: &[u8],
    scalars: &[u8],
) {
    let count = accs.len() / len;
    let mut groups = accs.chunks_exact_mut(R * len);
    let mut first = 0;
    for accs in &mut groups {
        matrix_block::<W, R>(neon, accs, len, at, width, a, scalars, count, first);
        first += R;
    }
    for acc in groups.into_remainder().chunks_exact_mut(len) {
        matrix_block::<W, 1>(neon, acc, len, at, width, a, scalars, count, first);
        first += 1;
    }
}

/// [`matrix_columns`] for `R` vectors in `accs`, whose scalars start at `first`
/// in each row of `count`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn matrix_block<const W: usize, const R: usize>(
    neon: Neon,
    accs: &mut [u8],
    len: usize,
    at: usize,
    width: usize,
    a: &[u8],
    scalars: &[u8],
    count: usize,
    first: usize,
) {
    let mut sums = [[Wide::zero(neon); W]; R];
    // Two vectors per iteration. With one, LLVM copies every sum back to the
    // register it started in.
    let mut pairs = a.chunks_exact(2 * len);
    let mut scalar_pairs = scalars.chunks_exact(2 * count);
    for (pair, scalars) in (&mut pairs).zip(&mut scalar_pairs) {
        let (x, y) = pair.split_at(len);
        let (kx, ky) = scalars.split_at(count);
        add_to_each(neon, &mut sums, &x[at..][..width], &kx[first..][..R]);
        add_to_each(neon, &mut sums, &y[at..][..width], &ky[first..][..R]);
    }
    let rest = scalar_pairs.remainder().chunks_exact(count);
    for (x, scalars) in pairs.remainder().chunks_exact(len).zip(rest) {
        add_to_each(neon, &mut sums, &x[at..][..width], &scalars[first..][..R]);
    }
    for (acc, sums) in accs.chunks_exact_mut(len).zip(sums) {
        add_sums(neon, &mut acc[at..][..width], sums);
    }
}

/// Adds to each of the `sums` the products of `x`, which `W` vectors just cover,
/// with its scalar.
#[inline(always)]
fn add_to_each<const W: usize, const R: usize>(
    neon: Neon,
    sums: &mut [[Wide; W]; R],
    x: &[u8],
    scalars: &[u8],
) {
    let x = load_all::<W>(neon, x);
    for (r, sums) in sums.iter_mut().enumerate() {
        let k = broadcast(neon, scalars[r]);
        for (w, sum) in sums.iter_mut().enumerate() {
            *sum = sum.add(x[w], k);
        }
    }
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
        let (lo, hi) = (vreinterpretq_u8_u16(sum.lo), vreinterpretq_u8_u16(sum.hi));
        let (l, h) = (vuzp1q_u8(lo, hi), vuzp2q_u8(lo, hi));
        let h = vmulq_p8(vreinterpretq_p8_u8(h), vdupq_n_p8(0x1b));
        veorq_u8(l, vreinterpretq_u8_p8(h))
    }
);

/// [`rows::mul_add_rows`] for GF(256).
///
/// Returns `false`, leaving `accs` unchanged, without NEON or if vectors do not
/// fit in the registers.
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
    let lanes = lanes(neon);
    for (acc, row) in accs.chunks_exact_mut(len).zip(rows) {
        sum_rows(
            neon,
            lanes,
            acc,
            row,
            &scalars[scalars.len() - row.len() / len..],
        );
    }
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

    /// Numbers of rows and columns around those that are summed together.
    #[test]
    fn mul_add_matrix_matches_reference() {
        for len in 0..=150 {
            for count in 0..=7 {
                for n in [0, 1, 2, 3, 8, 37] {
                    let accs = bytes(count * len + 1, len);
                    let a = bytes(n * len + 1, len + n);
                    let (accs, a) = (&accs[1..], &a[1..]);
                    let scalars: Vec<u8> =
                        (0..n * count).map(|i| (len * 23 + i * 11) as u8).collect();
                    let mut got = accs.to_vec();
                    if !mul_add_matrix(&mut got, len, a, &scalars) {
                        assert!(len < BLOCK);
                        assert_eq!(got, accs);
                        continue;
                    }
                    let mut want = accs.to_vec();
                    for (i, acc) in want.chunks_exact_mut(len).enumerate() {
                        for (j, a) in a.chunks_exact(len).enumerate() {
                            reference(acc, a, scalars[j * count + i]);
                        }
                    }
                    assert_eq!(got, want, "length {len}, {n} x {count} scalars");
                }
            }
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
