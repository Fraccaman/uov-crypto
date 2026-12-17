//! Binary fields and kernels on packed vectors.
//!
//! [`BinaryField::mul_add`] and [`BinaryField::mul_add_many`] dominate the
//! running time of UOV. To accelerate them, implement the trait for your own
//! type and use it as [`Params::Field`](crate::Params::Field).
//!
//! With the `simd` feature, [`Gf16`] and [`Gf256`] use NEON, SSE4.2 or AVX2
//! where available.

mod gf16;
mod gf256;
mod packed;
mod simd;
#[cfg(test)]
mod tests;

use core::hint::black_box;

use crate::secret::SecretBytes;

pub(crate) use self::packed::{add, add_at, add_run, get, pack, packed_len, unpack};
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
