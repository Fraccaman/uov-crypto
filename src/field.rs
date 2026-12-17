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
}

/// Checks the arguments of [`BinaryField::mul_add_each`].
#[inline(always)]
fn check_strided(accs: &[u8], stride: usize, a: &[u8], scalars: &[u8]) {
    assert!(stride > 0 && a.len() <= stride);
    if let Some(last) = scalars.len().checked_sub(1) {
        assert!(last * stride + a.len() <= accs.len());
    }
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
