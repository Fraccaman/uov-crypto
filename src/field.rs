//! Binary fields and kernels on packed vectors.
//!
//! [`BinaryField::mul_add`] and [`BinaryField::mul_add_many`] dominate the
//! running time of UOV. To accelerate them, implement the trait for your own
//! type and use it as [`Params::Field`](crate::Params::Field).
//!
//! With the `simd` feature, [`Gf16`] and [`Gf256`] use NEON, SSE4.2, AVX2 or
//! WebAssembly SIMD 128 where available. On AArch64, [`Gf256`] sums carry-less
//! products (PMULL) where it multiplies a vector by several scalars, and
//! [`Gf16`] builds its tables with carry-less products (PMUL). On x86 with
//! AVX-512 and GFNI, both multiply with GFNI instead of table lookups.

mod gf16;
mod gf256;
mod packed;
mod simd;
#[cfg(test)]
mod tests;

use core::{any::TypeId, hint::black_box};

use crate::secret::SecretBytes;

pub(crate) use self::packed::{add, add_at, add_run, get, pack, packed_len, unpack};
pub(crate) use self::simd::CARRY_LESS;
pub use self::{gf16::Gf16, gf256::Gf256};

/// The field GF(2^[`BITS`](Self::BITS)), with elements in the low bits of a
/// `u8` and XOR as addition.
///
/// Vectors are packed little-endian: element 0 is in the least significant
/// bits of byte 0.
///
/// # Contract
///
/// Inputs are secret, so implementations must be constant time: no branches or
/// table lookups that depend on element values. Element arguments are always
/// reduced (`< 2^BITS`).
pub trait BinaryField: 'static {
    /// Bits per element. Must be 1, 2, 4 or 8.
    const BITS: usize;

    /// Multiplies two elements.
    fn mul(a: u8, b: u8) -> u8;

    /// Inverts an element, mapping 0 to 0.
    fn inv(a: u8) -> u8;

    /// Computes `acc += scalar * a` over packed vectors of equal length.
    fn mul_add(acc: &mut [u8], a: &[u8], scalar: u8);

    /// Computes `acc += scalars[0] * a[0] + scalars[1] * a[1] + ...`, where
    /// `a` concatenates one packed vector of the length of `acc` per scalar.
    ///
    /// Defaults to repeated [`mul_add`](Self::mul_add). Override it if scalars
    /// can share work.
    #[inline]
    fn mul_add_many(acc: &mut [u8], a: &[u8], scalars: &[u8]) {
        assert_eq!(a.len(), acc.len() * scalars.len());
        for (a, &scalar) in a.chunks_exact(acc.len().max(1)).zip(scalars) {
            Self::mul_add(acc, a, scalar);
        }
    }

    /// Computes `accs[i] += scalars[i] * a[i][i] + scalars[i + 1] * a[i][i + 1] +
    /// ...` for an upper triangular matrix `a` of packed vectors, stored by rows
    /// without the zeros. `accs` concatenates one vector per scalar.
    ///
    /// Defaults to [`mul_add_many`](Self::mul_add_many) for each row. Override
    /// it if rows can share work on the scalars.
    ///
    /// # Panics
    ///
    /// If the lengths do not match.
    #[inline]
    fn mul_add_triangle(accs: &mut [u8], a: &[u8], scalars: &[u8]) {
        check_triangle(accs.len(), a, scalars);
        triangle_by_rows::<Self>(accs, a, scalars);
    }

    /// Computes `acc += x^T * a * x`, the quadratic form of the upper triangular
    /// matrix `a` of packed vectors of the length of `acc`, stored by rows
    /// without the zeros.
    ///
    /// Defaults to a [`mul_add`](Self::mul_add) per row of `a`, then
    /// [`mul_add_many`](Self::mul_add_many). Override it if
    /// [`mul_add_triangle`](Self::mul_add_triangle) is faster for `a * x`.
    ///
    /// # Panics
    ///
    /// If the lengths do not match.
    #[inline]
    fn mul_add_quadratic_form(acc: &mut [u8], a: &[u8], x: &[u8]) {
        quadratic_form::<Self>(acc, a, x, |_| false);
    }

    /// Computes `acc_i += scalars[i] * a` for every scalar, where `acc_i` is
    /// the packed vector of the length of `a` at byte `i * stride` of `accs`.
    ///
    /// Defaults to repeated [`mul_add`](Self::mul_add). Override it if products
    /// of the same vector can share work.
    ///
    /// # Panics
    ///
    /// If `accs` is too short, or `stride` is zero or less than the length of
    /// `a`.
    #[inline]
    fn mul_add_each(accs: &mut [u8], stride: usize, a: &[u8], scalars: &[u8]) {
        check_strided(accs, stride, a, scalars);
        for (acc, &scalar) in accs.chunks_mut(stride).zip(scalars) {
            Self::mul_add(&mut acc[..a.len()], a, scalar);
        }
    }

    /// Adds to the `i`-th packed vector of `len` bytes in `accs` the product of
    /// the `i`-th row with the scalars, if that is fast, and returns whether it
    /// did. If not, `accs` is unchanged.
    ///
    /// A row concatenates packed vectors of `len` bytes, one for each of the
    /// last scalars. Rows may differ in length, so a row of `k` vectors adds
    /// `scalars[n - k] * row[0] + ... + scalars[n - 1] * row[k - 1]`, where `n`
    /// is the number of scalars.
    ///
    /// Verification uses this, and sorts coefficients by monomial instead if it
    /// returns `false`, as it does by default. Override it if work on the
    /// scalars can be shared between rows.
    ///
    /// Unlike for other methods, scalars are public.
    ///
    /// # Panics
    ///
    /// Implementations may panic if there are not as many rows as vectors in
    /// `accs`, or if a row has more vectors than there are scalars.
    #[inline]
    fn mul_add_rows<'a>(
        accs: &mut [u8],
        len: usize,
        rows: impl Iterator<Item = &'a [u8]>,
        scalars: &[u8],
    ) -> bool {
        let _ = (accs, len, rows, scalars);
        false
    }
}

/// Adds the `rows` whose mask is `0xff`, rather than 0, to `acc`. Rows are as
/// long as `acc`, which is a multiple of 16 bytes.
///
/// Returns `false`, leaving `acc` unchanged, if there is no SIMD kernel.
#[inline]
pub(crate) fn add_selected(acc: &mut [u8], rows: &[u8], masks: &[u8]) -> bool {
    simd::add_selected(acc, rows, masks)
}

/// Whether [`mul_add_matrix`] beats [`BinaryField::mul_add_each`] for vectors of
/// `len` bytes.
#[inline]
pub(crate) fn sums_matrices<F: BinaryField>(len: usize) -> bool {
    is_gf256::<F>() && simd::sums_matrices(len)
}

/// Computes `accs[i] += a[0] * scalars[0][i] + a[1] * scalars[1][i] + ...`,
/// where `accs` and `a` concatenate packed vectors of `len` bytes, and `scalars`
/// has a row per vector of `a` and a column per vector of `accs`.
///
/// Not a method of [`BinaryField`], as other fields have no use for it.
#[inline(always)]
pub(crate) fn mul_add_matrix<F: BinaryField>(
    accs: &mut [u8],
    len: usize,
    a: &[u8],
    scalars: &[u8],
) {
    let count = accs.len() / len;
    assert_eq!(accs.len(), count * len);
    assert_eq!(a.len() * count, scalars.len() * len);
    if is_gf256::<F>() && simd::mul_add_matrix(accs, len, a, scalars) {
        return;
    }
    for (a, scalars) in a.chunks_exact(len).zip(scalars.chunks_exact(count)) {
        F::mul_add_each(accs, len, a, scalars);
    }
}

#[inline(always)]
fn is_gf256<F: BinaryField>() -> bool {
    TypeId::of::<F>() == TypeId::of::<Gf256>()
}

/// Checks the arguments of [`BinaryField::mul_add_each`].
#[inline(always)]
fn check_strided(accs: &[u8], stride: usize, a: &[u8], scalars: &[u8]) {
    assert!(stride > 0 && a.len() <= stride);
    if let Some(last) = scalars.len().checked_sub(1) {
        assert!(last * stride + a.len() <= accs.len());
    }
}

/// Checks the arguments of [`BinaryField::mul_add_triangle`], given the length
/// of `accs`.
#[inline(always)]
fn check_triangle(accs_len: usize, a: &[u8], scalars: &[u8]) {
    let n = scalars.len();
    let len = accs_len.checked_div(n).unwrap_or(0);
    assert_eq!(accs_len, n * len);
    assert_eq!(a.len(), n * (n + 1) / 2 * len);
}

/// [`BinaryField::mul_add_triangle`], row by row.
#[inline]
fn triangle_by_rows<F: BinaryField + ?Sized>(accs: &mut [u8], mut a: &[u8], scalars: &[u8]) {
    let len = accs.len().checked_div(scalars.len()).unwrap_or(0);
    for (i, acc) in accs.chunks_exact_mut(len.max(1)).enumerate() {
        let scalars = &scalars[i..];
        let (row, rest) = a.split_at(scalars.len() * len);
        F::mul_add_many(acc, row, scalars);
        a = rest;
    }
}

/// [`BinaryField::mul_add_quadratic_form`], with `triangle` for `a * x` if it
/// returns `true` (like the accelerated kernels).
///
/// The accelerated kernels sum `a * x` in 16-byte vectors, and redo the bytes
/// by which they overrun a vector of `a`. On an Apple M3, that is faster for
/// overruns of 3 bytes in 45 ([`UovIp`](crate::UovIp)), but slower for 8 in 72
/// ([`UovIII`](crate::UovIII)).
#[inline(always)]
fn quadratic_form<F: BinaryField + ?Sized>(
    acc: &mut [u8],
    mut a: &[u8],
    x: &[u8],
    triangle: impl FnOnce(&mut [u8]) -> bool,
) {
    let len = acc.len();
    check_triangle(x.len() * len, a, x);
    let mut products = SecretBytes::zeros(x.len() * len);
    let overrun = len.next_multiple_of(16) - len;
    if overrun * 15 > len || !triangle(&mut products) {
        // x^T * a, which multiplies runs as long as the rows of `a`.
        for (i, &xi) in x.iter().enumerate() {
            let (row, rest) = a.split_at((x.len() - i) * len);
            F::mul_add(&mut products[i * len..], row, xi);
            a = rest;
        }
    }
    F::mul_add_many(acc, &products, x);
}

/// Inverses in the field GF(2)\[x\] / `modulus` of `ORDER` elements, given an
/// element `g` that generates its multiplicative group: the inverse of `g^k` is
/// `g^(ORDER - 1 - k)`.
const fn inverses<const ORDER: usize>(modulus: u16, g: u8) -> [u8; ORDER] {
    let mut powers = [0; ORDER];
    let mut x = 1;
    let mut k = 0;
    while k < ORDER - 1 {
        powers[k] = x;
        // x *= g
        let (mut product, mut bit) = (0u16, 0);
        while bit < 8 {
            product ^= ((g as u16 >> bit) & 1) * ((x as u16) << bit);
            bit += 1;
        }
        let mut bit = 14;
        while bit >= ORDER.ilog2() {
            if product >> bit & 1 == 1 {
                product ^= modulus << (bit - ORDER.ilog2());
            }
            bit -= 1;
        }
        x = product as u8;
        k += 1;
    }
    let mut inverses = [0; ORDER];
    let mut k = 0;
    while k < ORDER - 1 {
        inverses[powers[k] as usize] = powers[(ORDER - 1 - k) % (ORDER - 1)];
        k += 1;
    }
    inverses
}

/// `table[index]`, read in constant time: every entry is read, and the index
/// only takes part in arithmetic. The table has at most 256 entries.
#[inline(always)]
fn lookup(table: &[u8], index: u8) -> u8 {
    /// Every index, as bytes, which unlike a range keeps the loop in byte
    /// vectors.
    const INDICES: [u8; 256] = {
        let mut indices = [0; 256];
        let mut i = 0;
        while i < 256 {
            indices[i] = i as u8;
            i += 1;
        }
        indices
    };

    let index = black_box(index);
    INDICES.iter().zip(table).fold(0, |r, (&i, &x)| {
        // 0xff if `i == index`, else 0.
        let d = i ^ index;
        r | (x & ((!d & d.wrapping_sub(1)) as i8 >> 7) as u8)
    })
}

/// `0xff` if the lowest bit of `x` is set, else 0.
#[inline(always)]
const fn bit_mask(x: u8) -> u8 {
    (x & 1).wrapping_neg()
}

/// Multiples `scalar * x^k`. The `black_box` keeps the compiler from
/// specializing on the scalar.
#[inline(always)]
fn multiples<const K: usize>(scalar: u8, double: impl Fn(u8) -> u8) -> [u8; K] {
    let mut s = black_box(scalar);
    core::array::from_fn(|_| {
        let cur = s;
        s = double(s);
        cur
    })
}

/// [`multiples`] of several scalars: entry `[k][i]` is `scalars[i] * x^k`.
#[inline(always)]
fn multiples_of_each<const K: usize, const N: usize>(
    scalars: [u8; N],
    double: impl Fn(u8) -> u8,
) -> [[u8; N]; K] {
    let mut s = black_box(scalars);
    let mut multiples = [[0; N]; K];
    for m in &mut multiples {
        *m = s;
        for x in &mut s {
            *x = double(*x);
        }
    }
    multiples
}

#[cfg(kani)]
mod proofs {
    use super::*;

    #[kani::proof]
    #[kani::unwind(17)]
    fn lookup_reads_the_entry() {
        let table: [u8; 16] = kani::any();
        let index: u8 = kani::any();
        kani::assume(usize::from(index) < table.len());
        assert_eq!(lookup(&table, index), table[usize::from(index)]);
    }
}
