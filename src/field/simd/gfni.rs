//! [`Gf256`] and [`Gf16`] multiplication with the Galois field instructions of
//! x86 (GFNI).
//!
//! GF2P8MULB multiplies bytes in GF(2)\[x\] / (x^8 + x^4 + x^3 + x + 1), the
//! field of [`Gf256`], so its products come out reduced, and a scalar needs no
//! preparation beyond a broadcast. GF2P8AFFINEQB multiplies each byte by an 8x8
//! bit matrix. Multiplication by a scalar of [`Gf16`] is linear on each nibble,
//! so a block-diagonal matrix multiplies both elements of a byte; the sibling
//! module `affine` builds it.
//!
//! fearless_simd enables GFNI only with its `Avx512` level, which requires the
//! AVX-512 extensions of Ice Lake as well: Intel Xeon from Ice Lake on and AMD
//! Zen 4 and later have it. CPUs with GFNI but not AVX-512, such as Intel Alder
//! Lake and Raptor Lake, keep the table lookups of the parent module.
//!
//! Vectors are 256 bits wide where values are summed in registers: on Ice Lake
//! and Zen 4, 512-bit GFNI runs at half the rate of 256-bit, so it gains
//! nothing there, and m-vectors of 44, 72 or 96 bytes waste less of 32-byte
//! blocks. Where each product is stored, as in [`mul_add`], stores limit the
//! rate, so 512-bit vectors are used, which store twice the bytes. These rates
//! are from published tables (uops.info), not measured here.
//!
//! AVX-512 masked loads and stores would avoid overlapping tails, but take raw
//! pointers, so they are unsafe; the last vector of a run overlaps the one
//! before instead, as in the sibling module `pmull`.
//!
//! GF2P8MULB and GF2P8AFFINEQB are on Intel's list of instructions with data
//! operand independent timing (DOIT), as are the loads, broadcasts, XORs and
//! constant shifts around them:
//! <https://www.intel.com/content/www/us/en/developer/articles/technical/software-security-guidance/resources/data-operand-independent-timing-instructions.html>.
//! From Ice Lake on, Intel guarantees that timing only in its DOITM mode, which
//! is off by default; this holds for the table lookups of the parent module
//! too. AMD publishes no such list.

use alloc::vec::Vec;
#[cfg(target_arch = "x86")]
use core::arch::x86::{
    __m128i, __m256i, __m512i, _mm_gf2p8affine_epi64_epi8, _mm_gf2p8mul_epi8, _mm_set1_epi64x,
    _mm256_gf2p8affine_epi64_epi8, _mm256_gf2p8mul_epi8, _mm256_set1_epi64x,
    _mm512_gf2p8affine_epi64_epi8, _mm512_gf2p8mul_epi8, _mm512_set1_epi64,
};
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::{
    __m128i, __m256i, __m512i, _mm_gf2p8affine_epi64_epi8, _mm_gf2p8mul_epi8, _mm_set1_epi64x,
    _mm256_gf2p8affine_epi64_epi8, _mm256_gf2p8mul_epi8, _mm256_set1_epi64x,
    _mm512_gf2p8affine_epi64_epi8, _mm512_gf2p8mul_epi8, _mm512_set1_epi64,
};
use core::marker::PhantomData;

use fearless_simd::{Avx512, Level, Simd, SimdBase, SimdInt, SimdInto, u8x16, u8x32, u8x64};

use super::{
    affine,
    rows::{self, Multiplier},
};
use crate::field::{Gf16, Gf256};

/// Bytes in the narrowest vector.
const BLOCK: usize = 16;

/// Vectors of an accumulator that are summed in registers at a time.
const SUMS: usize = 8;

/// A field whose multiplication by a scalar is one GFNI instruction.
pub(in crate::field) trait Gfni: Copy {
    /// Whether the product is GF2P8AFFINEQB by a matrix, rather than
    /// GF2P8MULB by the scalar in each byte.
    const AFFINE: bool;

    /// The second operand for `scalar`, in every 64 bits of a vector.
    fn operand(scalar: u8) -> u64;
}

impl Gfni for Gf256 {
    const AFFINE: bool = false;

    #[inline(always)]
    fn operand(scalar: u8) -> u64 {
        u64::from_ne_bytes([scalar; 8])
    }
}

impl Gfni for Gf16 {
    const AFFINE: bool = true;

    #[inline(always)]
    fn operand(scalar: u8) -> u64 {
        affine::gf16_matrix(scalar)
    }
}

/// A vector of bytes with GFNI.
trait Lanes: SimdInt<Avx512, Element = u8> {
    /// `x` in every 64 bits.
    fn broadcast(simd: Avx512, x: u64) -> Self;

    /// GF2P8MULB.
    fn gf_mul(self, k: Self) -> Self;

    /// GF2P8AFFINEQB, with no constant.
    fn gf_affine(self, matrix: Self) -> Self;
}

macro_rules! lanes {
    ($module:ident, $vector:ident, $register:ty, $set1:ident, $mul:ident, $affine:ident) => {
        mod $module {
            use super::*;

            fearless_simd::kernel!(
                #[inline]
                pub(super) fn broadcast(avx512: Avx512, x: u64) -> $register {
                    $set1(x.cast_signed())
                }
            );

            fearless_simd::kernel!(
                #[inline]
                pub(super) fn mul(avx512: Avx512, x: $register, k: $register) -> $register {
                    $mul(x, k)
                }
            );

            fearless_simd::kernel!(
                #[inline]
                pub(super) fn affine(avx512: Avx512, x: $register, matrix: $register) -> $register {
                    $affine::<0>(x, matrix)
                }
            );
        }

        impl Lanes for $vector<Avx512> {
            #[inline(always)]
            fn broadcast(simd: Avx512, x: u64) -> Self {
                $module::broadcast(simd, x).simd_into(simd)
            }

            #[inline(always)]
            fn gf_mul(self, k: Self) -> Self {
                $module::mul(self.simd, self.into(), k.into()).simd_into(self.simd)
            }

            #[inline(always)]
            fn gf_affine(self, matrix: Self) -> Self {
                $module::affine(self.simd, self.into(), matrix.into()).simd_into(self.simd)
            }
        }
    };
}

lanes!(
    x16,
    u8x16,
    __m128i,
    _mm_set1_epi64x,
    _mm_gf2p8mul_epi8,
    _mm_gf2p8affine_epi64_epi8
);
lanes!(
    x32,
    u8x32,
    __m256i,
    _mm256_set1_epi64x,
    _mm256_gf2p8mul_epi8,
    _mm256_gf2p8affine_epi64_epi8
);
lanes!(
    x64,
    u8x64,
    __m512i,
    _mm512_set1_epi64,
    _mm512_gf2p8mul_epi8,
    _mm512_gf2p8affine_epi64_epi8
);

/// The products of the bytes of `x` with the scalar whose operand is `k`.
#[inline(always)]
fn product<F: Gfni, V: Lanes>(x: V, k: V) -> V {
    if F::AFFINE {
        x.gf_affine(k)
    } else {
        x.gf_mul(k)
    }
}

/// The operand of `scalar` in every 64 bits.
#[inline(always)]
fn broadcast<F: Gfni, V: Lanes>(simd: Avx512, scalar: u8) -> V {
    V::broadcast(simd, F::operand(scalar))
}

#[inline(always)]
fn level() -> Level {
    #[cfg(feature = "std")]
    return Level::new();
    #[cfg(not(feature = "std"))]
    Level::baseline()
}

/// Whether the kernels here run, rather than decline every input.
#[inline(always)]
pub(in crate::field) fn available() -> bool {
    level().as_avx512().is_some()
}

/// Adds to `acc` the product of `a` with `scalar`.
///
/// Returns `false`, leaving `acc` unchanged, without GFNI or if `acc` is
/// shorter than a vector.
#[inline(always)]
pub(in crate::field) fn mul_add<F: Gfni>(acc: &mut [u8], a: &[u8], scalar: u8) -> bool {
    if acc.len() < BLOCK {
        return false;
    }
    let Some(avx512) = level().as_avx512() else {
        return false;
    };
    avx512.vectorize(
        #[inline(always)]
        || stream::<F>(avx512, acc, a, scalar),
    );
    true
}

/// Adds to each vector in `accs`, `stride` bytes apart, the product of `a` with
/// its scalar.
///
/// Each product is a [`mul_add`]: unlike table lookups, a scalar needs no work
/// that products with it could share.
///
/// Returns `false` under the same conditions as [`mul_add`], for `a`.
#[inline(always)]
pub(in crate::field) fn mul_add_each<F: Gfni>(
    accs: &mut [u8],
    stride: usize,
    a: &[u8],
    scalars: &[u8],
) -> bool {
    if a.len() < BLOCK {
        return false;
    }
    let Some(avx512) = level().as_avx512() else {
        return false;
    };
    avx512.vectorize(
        #[inline(always)]
        || {
            for (acc, &scalar) in accs.chunks_mut(stride).zip(scalars) {
                stream::<F>(avx512, &mut acc[..a.len()], a, scalar);
            }
        },
    );
    true
}

/// [`mul_add`] in the widest vectors that `acc` fills, at least one.
#[inline(always)]
fn stream<F: Gfni>(avx512: Avx512, acc: &mut [u8], a: &[u8], scalar: u8) {
    let len = acc.len();
    if len >= u8x64::<Avx512>::LEN {
        add_product::<F, u8x64<_>>(avx512, acc, a, broadcast::<F, _>(avx512, scalar));
    } else if len >= u8x32::<Avx512>::LEN {
        add_product::<F, u8x32<_>>(avx512, acc, a, broadcast::<F, _>(avx512, scalar));
    } else {
        add_product::<F, u8x16<_>>(avx512, acc, a, broadcast::<F, _>(avx512, scalar));
    }
}

/// Adds to `acc`, which is at least a vector long, the product of `a` with the
/// scalar whose operand is `k`.
#[inline(always)]
fn add_product<F: Gfni, V: Lanes>(simd: Avx512, acc: &mut [u8], a: &[u8], k: V) {
    let len = acc.len();
    // A last vector that overlaps the one before. It gets its sum before any
    // store, so that no load waits for one, and overlapping bytes get the same
    // sum twice.
    let start = len - V::LEN;
    // Not `bool::then`, whose closure would not get the target features.
    let x = V::from_slice(simd, &a[start..]);
    let last = V::from_slice(simd, &acc[start..]) ^ product::<F, V>(x, k);
    let overlaps = !len.is_multiple_of(V::LEN);
    for (r, x) in acc.chunks_exact_mut(V::LEN).zip(a.chunks_exact(V::LEN)) {
        let x = V::from_slice(simd, x);
        (V::from_slice(simd, r) ^ product::<F, V>(x, k)).store_slice(r);
    }
    if overlaps {
        last.store_slice(&mut acc[start..]);
    }
}

/// Adds to `acc` the product of each vector in `a` with its scalar.
///
/// Returns `false`, leaving `acc` unchanged, without GFNI or if `acc` is
/// shorter than a vector.
#[inline(always)]
pub(in crate::field) fn mul_add_many<F: Gfni>(acc: &mut [u8], a: &[u8], scalars: &[u8]) -> bool {
    if acc.len() < BLOCK {
        return false;
    }
    let Some(avx512) = level().as_avx512() else {
        return false;
    };
    avx512.vectorize(
        #[inline(always)]
        || sum_rows::<F>(avx512, acc, a, scalars),
    );
    true
}

/// Adds to each vector in `accs` the sum of products of a row of the upper
/// triangular matrix `a` with `scalars`.
///
/// Returns `false` under the same conditions as [`mul_add_many`], for the
/// vectors of `accs`.
#[inline(always)]
pub(in crate::field) fn mul_add_triangle<F: Gfni>(
    accs: &mut [u8],
    mut a: &[u8],
    scalars: &[u8],
) -> bool {
    let len = accs.len().checked_div(scalars.len()).unwrap_or(0);
    if len < BLOCK {
        return false;
    }
    let Some(avx512) = level().as_avx512() else {
        return false;
    };
    avx512.vectorize(
        #[inline(always)]
        || {
            for (i, acc) in accs.chunks_exact_mut(len).enumerate() {
                let scalars = &scalars[i..];
                let (row, rest) = a.split_at(scalars.len() * len);
                sum_rows::<F>(avx512, acc, row, scalars);
                a = rest;
            }
        },
    );
    true
}

/// Adds to `acc` the product of each vector in `a` with its scalar. `acc` is
/// at least [`BLOCK`] bytes long.
#[inline(always)]
fn sum_rows<F: Gfni>(avx512: Avx512, acc: &mut [u8], a: &[u8], scalars: &[u8]) {
    if acc.len() >= u8x32::<Avx512>::LEN {
        sum_rows_in::<F, u8x32<_>>(avx512, acc, a, scalars);
    } else {
        sum_rows_in::<F, u8x16<_>>(avx512, acc, a, scalars);
    }
}

/// [`sum_rows`] in vectors `V`, which `acc` fills at least once.
#[inline(always)]
fn sum_rows_in<F: Gfni, V: Lanes>(avx512: Avx512, acc: &mut [u8], a: &[u8], scalars: &[u8]) {
    let len = acc.len();
    let mut at = 0;
    while len - at > SUMS * V::LEN {
        // Leave at least one vector.
        if len - at >= (SUMS + 1) * V::LEN {
            sum_columns::<F, V, SUMS>(avx512, acc, a, at, SUMS * V::LEN, scalars);
            at += SUMS * V::LEN;
        } else {
            let width = (SUMS - 1) * V::LEN;
            sum_columns::<F, V, { SUMS - 1 }>(avx512, acc, a, at, width, scalars);
            at += width;
        }
    }
    let rest = len - at;
    match rest.div_ceil(V::LEN) {
        1 => sum_columns::<F, V, 1>(avx512, acc, a, at, rest, scalars),
        2 => sum_columns::<F, V, 2>(avx512, acc, a, at, rest, scalars),
        3 => sum_columns::<F, V, 3>(avx512, acc, a, at, rest, scalars),
        4 => sum_columns::<F, V, 4>(avx512, acc, a, at, rest, scalars),
        5 => sum_columns::<F, V, 5>(avx512, acc, a, at, rest, scalars),
        6 => sum_columns::<F, V, 6>(avx512, acc, a, at, rest, scalars),
        7 => sum_columns::<F, V, 7>(avx512, acc, a, at, rest, scalars),
        _ => sum_columns::<F, V, SUMS>(avx512, acc, a, at, rest, scalars),
    }
}

/// [`sum_rows`] for the `width` bytes from `at` on, which `W` vectors just
/// cover. The last two overlap if `width` is not a multiple of theirs.
#[inline(always)]
fn sum_columns<F: Gfni, V: Lanes, const W: usize>(
    avx512: Avx512,
    acc: &mut [u8],
    a: &[u8],
    at: usize,
    width: usize,
    scalars: &[u8],
) {
    let len = acc.len();
    let acc = &mut acc[at..][..width];
    let start = |w| {
        if w + 1 < W {
            w * V::LEN
        } else {
            width - V::LEN
        }
    };

    // All loads precede all stores, so overlapping bytes get the same sum
    // twice.
    let mut sums = [V::splat(avx512, 0); W];
    for (w, sum) in sums.iter_mut().enumerate() {
        *sum = V::from_slice(avx512, &acc[start(w)..][..V::LEN]);
    }
    for (a, &scalar) in a.chunks_exact(len).zip(scalars) {
        let a = &a[at..][..width];
        let k = broadcast::<F, V>(avx512, scalar);
        for (w, sum) in sums.iter_mut().enumerate() {
            *sum ^= product::<F, V>(V::from_slice(avx512, &a[start(w)..][..V::LEN]), k);
        }
    }
    for (w, sum) in sums.iter().enumerate() {
        sum.store_slice(&mut acc[start(w)..][..V::LEN]);
    }
}

/// Multiplication by a scalar for [`rows::run`].
struct Product<F, V> {
    operand: V,
    field: PhantomData<F>,
}

impl<F, V: Copy> Clone for Product<F, V> {
    #[inline(always)]
    fn clone(&self) -> Self {
        *self
    }
}

impl<F, V: Copy> Copy for Product<F, V> {}

impl<F: Gfni, V: Lanes> Multiplier<Avx512, V> for Product<F, V> {
    /// [`Gfni::operand`] of the scalar.
    type Prepared = u64;
    type Sum = V;

    #[inline(always)]
    fn load(simd: Avx512, prepared: &u64) -> Self {
        Self {
            operand: V::broadcast(simd, *prepared),
            field: PhantomData,
        }
    }

    #[inline(always)]
    fn start(x: V) -> V {
        x
    }

    #[inline(always)]
    fn add(self, sum: V, x: V) -> V {
        sum ^ product::<F, V>(x, self.operand)
    }

    #[inline(always)]
    fn finish(sum: V) -> V {
        sum
    }
}

/// [`rows::mul_add_rows`] with GFNI.
///
/// Returns `false`, leaving `accs` unchanged, without GFNI or if vectors do not
/// fit in the registers.
///
/// Copies of the scalars are not wiped, so they must be public.
#[inline(always)]
pub(in crate::field) fn mul_add_rows<'a, F: Gfni>(
    accs: &mut [u8],
    len: usize,
    rows: impl Iterator<Item = &'a [u8]>,
    scalars: &[u8],
) -> bool {
    if !(BLOCK..=rows::MAX_SUMS * BLOCK).contains(&len) {
        return false;
    }
    let Some(avx512) = level().as_avx512() else {
        return false;
    };
    let operands: Vec<u64> = scalars.iter().map(|&x| F::operand(x)).collect();
    if len >= u8x32::<Avx512>::LEN {
        rows::run::<Avx512, u8x32<_>, Product<F, _>>(avx512, accs, len, rows, &operands);
    } else {
        rows::run::<Avx512, u8x16<_>, Product<F, _>>(avx512, accs, len, rows, &operands);
    }
    true
}

#[cfg(test)]
mod tests {
    extern crate std;

    use alloc::vec::Vec;

    use super::*;
    use crate::field::BinaryField;

    /// Whether the kernels run here. Tests that they match portable code pass
    /// without checking anything if not, and say so, unless the variable
    /// `UOV_REQUIRE_GFNI` is set, as in CI under an emulator.
    fn supported(test: &str) -> bool {
        let supported = level().as_avx512().is_some();
        if !supported {
            assert!(
                std::env::var_os("UOV_REQUIRE_GFNI").is_none(),
                "{test}: no AVX-512 with GFNI, but UOV_REQUIRE_GFNI is set"
            );
            std::eprintln!("{test}: skipped, no AVX-512 with GFNI on this CPU");
        }
        supported
    }

    /// Bytes that differ from one position to the next, without short periods.
    fn bytes(len: usize, seed: usize) -> Vec<u8> {
        (0..len)
            .map(|i| ((i * 167 + seed * 31) >> 3) as u8 ^ (i * seed) as u8)
            .collect()
    }

    /// `acc += scalar * a`, one byte at a time.
    fn reference<F: BinaryField>(acc: &mut [u8], a: &[u8], scalar: u8) {
        for (r, &x) in acc.iter_mut().zip(a) {
            *r ^= if F::BITS == 8 {
                F::mul(scalar, x)
            } else {
                F::mul(scalar, x & 0xf) | F::mul(scalar, x >> 4) << 4
            };
        }
    }

    /// Every scalar of the field.
    fn scalars<F: BinaryField>() -> impl DoubleEndedIterator<Item = u8> + Clone {
        (0..=u8::MAX).take(1 << F::BITS)
    }

    /// Every scalar, for lengths around every vector boundary.
    fn check_mul_add<F: Gfni + BinaryField>() {
        let data = bytes(2 * 301, 1);
        for len in 0..=300 {
            // Start at an odd offset, so that vectors are not aligned.
            let (acc, a) = (&data[1..][..len], &data[301..][..len]);
            for scalar in scalars::<F>() {
                let (mut got, mut want) = (acc.to_vec(), acc.to_vec());
                assert_eq!(mul_add::<F>(&mut got, a, scalar), len >= BLOCK);
                if len >= BLOCK {
                    reference::<F>(&mut want, a, scalar);
                }
                assert_eq!(got, want, "length {len}, scalar {scalar}");
            }
        }
    }

    /// Every scalar in one call, with gaps between the vectors that must not
    /// change.
    fn check_mul_add_each<F: Gfni + BinaryField>() {
        let scalars: Vec<u8> = scalars::<F>().chain([7, 0, 15]).collect();
        for len in 0..=300 {
            let stride = len + 1 + len % 17;
            let accs = bytes(scalars.len() * stride + 5, len);
            let a = bytes(len, len + 1);
            let mut got = accs.clone();
            let done = mul_add_each::<F>(&mut got[3..], stride, &a, &scalars);
            assert_eq!(done, len >= BLOCK);
            let mut want = accs;
            if done {
                for (i, &scalar) in scalars.iter().enumerate() {
                    reference::<F>(&mut want[3 + i * stride..][..len], &a, scalar);
                }
            }
            assert_eq!(got, want, "length {len}");
        }
    }

    /// Every scalar in one sum.
    fn check_mul_add_many<F: Gfni + BinaryField>() {
        let scalars: Vec<u8> = scalars::<F>().rev().collect();
        for len in 0..=300 {
            let acc = bytes(len + 1, len);
            let a = bytes(scalars.len() * len + 1, len + 2);
            let (acc, a) = (&acc[1..], &a[1..]);
            let mut got = acc.to_vec();
            let done = mul_add_many::<F>(&mut got, a, &scalars);
            assert_eq!(done, len >= BLOCK);
            let mut want = acc.to_vec();
            if done {
                for (a, &scalar) in a.chunks_exact(len).zip(&scalars) {
                    reference::<F>(&mut want, a, scalar);
                }
            }
            assert_eq!(got, want, "length {len}");
        }
    }

    /// Scalars that cover the field over the lengths.
    fn check_mul_add_triangle<F: Gfni + BinaryField>() {
        let mask = ((1u16 << F::BITS) - 1) as usize;
        for len in 0..=300 {
            for n in [1, 2, 9, 23] {
                let accs = bytes(n * len, len);
                let a = bytes(n * (n + 1) / 2 * len, len + n);
                let scalars: Vec<u8> = (0..n).map(|i| ((len * 23 + i * 11) & mask) as u8).collect();
                let mut got = accs.clone();
                let done = mul_add_triangle::<F>(&mut got, &a, &scalars);
                assert_eq!(done, len >= BLOCK);
                let mut want = accs;
                if done {
                    let mut entries = a.chunks_exact(len);
                    for (i, acc) in want.chunks_exact_mut(len).enumerate() {
                        for &scalar in &scalars[i..] {
                            reference::<F>(acc, entries.next().unwrap(), scalar);
                        }
                    }
                }
                assert_eq!(got, want, "length {len}, {n} rows");
            }
        }
    }

    /// Every scalar, for rows of different lengths, including none.
    fn check_mul_add_rows<F: Gfni + BinaryField>() {
        const ROWS: [usize; 4] = [5, 0, 3, 1];
        let mask = ((1u16 << F::BITS) - 1) as u8;
        let scalars_of =
            |x: u8| core::array::from_fn::<u8, 5, _>(|i| x.wrapping_add(i as u8) & mask);
        for len in 0..=300 {
            let accs = bytes(ROWS.len() * len, len);
            let data = bytes(9 * len, len + 3);
            for x in scalars::<F>() {
                let scalars = scalars_of(x);
                let mut rest = &data[..];
                let rows: Vec<&[u8]> = ROWS
                    .iter()
                    .map(|count| rest.split_off(..count * len).unwrap())
                    .collect();
                let mut got = accs.clone();
                let supported = (BLOCK..=rows::MAX_SUMS * BLOCK).contains(&len);
                let done = mul_add_rows::<F>(&mut got, len, rows.iter().copied(), &scalars);
                assert_eq!(done, supported);
                let mut want = accs.clone();
                if done {
                    for (acc, row) in want.chunks_exact_mut(len).zip(&rows) {
                        let scalars = &scalars[scalars.len() - row.len() / len..];
                        for (a, &scalar) in row.chunks_exact(len).zip(scalars) {
                            reference::<F>(acc, a, scalar);
                        }
                    }
                }
                assert_eq!(got, want, "length {len}, scalars from {x}");
            }
        }
    }

    macro_rules! tests {
        ($($name:ident: $check:ident::<$field:ty>,)*) => {
            $(
                #[test]
                fn $name() {
                    if supported(stringify!($name)) {
                        $check::<$field>();
                    }
                }
            )*
        };
    }

    tests! {
        gf256_mul_add_matches_reference: check_mul_add::<Gf256>,
        gf256_mul_add_each_matches_reference: check_mul_add_each::<Gf256>,
        gf256_mul_add_many_matches_reference: check_mul_add_many::<Gf256>,
        gf256_mul_add_triangle_matches_reference: check_mul_add_triangle::<Gf256>,
        gf256_mul_add_rows_matches_reference: check_mul_add_rows::<Gf256>,
        gf16_mul_add_matches_reference: check_mul_add::<Gf16>,
        gf16_mul_add_each_matches_reference: check_mul_add_each::<Gf16>,
        gf16_mul_add_many_matches_reference: check_mul_add_many::<Gf16>,
        gf16_mul_add_triangle_matches_reference: check_mul_add_triangle::<Gf16>,
        gf16_mul_add_rows_matches_reference: check_mul_add_rows::<Gf16>,
    }

    /// Without GFNI, every kernel declines, so that portable code runs.
    #[test]
    fn kernels_decline_without_gfni() {
        if level().as_avx512().is_some() {
            return;
        }
        let mut acc = [1u8; 64];
        let a = [2u8; 4 * 64];
        let scalars = [3u8; 4];
        assert!(!mul_add::<Gf256>(&mut acc, &a[..64], 3));
        assert!(!mul_add_each::<Gf16>(&mut acc, 16, &a[..16], &scalars));
        assert!(!mul_add_many::<Gf256>(&mut acc, &a, &scalars));
        assert!(!mul_add_triangle::<Gf16>(
            &mut acc[..32],
            &a[..48],
            &scalars[..2]
        ));
        let rows = [&a[..64]].into_iter();
        assert!(!mul_add_rows::<Gf256>(&mut acc, 64, rows, &scalars[..4]));
        assert_eq!(acc, [1; 64]);
    }
}
