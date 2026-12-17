use super::{
    BinaryField, bit_mask, check_strided, check_triangle, multiples, multiples_of_each,
    quadratic_form, simd, triangle_by_rows,
};

/// GF(256) = GF(2)\[x\] / (x^8 + x^4 + x^3 + x + 1), the AES field.
#[derive(Clone, Copy, Debug)]
pub struct Gf256;

impl BinaryField for Gf256 {
    const BITS: usize = 8;

    #[inline]
    fn mul(a: u8, b: u8) -> u8 {
        let m: [u8; 8] = multiples(a, Self::double);
        (0..8).fold(0, |r, k| r ^ (m[k] & bit_mask(b >> k)))
    }

    #[inline]
    fn inv(a: u8) -> u8 {
        // a^254 = a^2 * a^4 * ... * a^128
        let mut square = a;
        let mut r = 1;
        for _ in 0..7 {
            square = Self::mul(square, square);
            r = Self::mul(r, square);
        }
        r
    }

    #[inline]
    fn mul_add(acc: &mut [u8], a: &[u8], scalar: u8) {
        assert_eq!(acc.len(), a.len());
        if !simd::mul_add(acc, a, || multiples(scalar, Self::double)) {
            Self::mul_add_bitsliced(acc, a, scalar);
        }
    }

    #[inline]
    fn mul_add_many(acc: &mut [u8], a: &[u8], scalars: &[u8]) {
        assert_eq!(a.len(), acc.len() * scalars.len());
        let accelerated = simd::mul_add_many(acc, a, scalars, |scalars| {
            multiples_of_each(scalars, Self::double)
        });
        if !accelerated {
            for (a, &scalar) in a.chunks_exact(acc.len().max(1)).zip(scalars) {
                Self::mul_add_bitsliced(acc, a, scalar);
            }
        }
    }

    #[inline]
    fn mul_add_triangle(accs: &mut [u8], a: &[u8], scalars: &[u8]) {
        check_triangle(accs.len(), a, scalars);
        if !simd::mul_add_triangle(accs, a, scalars, |scalars| {
            multiples_of_each(scalars, Self::double)
        }) {
            triangle_by_rows::<Self>(accs, a, scalars);
        }
    }

    #[inline]
    fn mul_add_quadratic_form(acc: &mut [u8], a: &[u8], x: &[u8]) {
        quadratic_form::<Self>(acc, a, x, |a_x| {
            simd::mul_add_triangle(a_x, a, x, |scalars| {
                multiples_of_each(scalars, Self::double)
            })
        });
    }

    #[inline]
    fn mul_add_each(accs: &mut [u8], stride: usize, a: &[u8], scalars: &[u8]) {
        check_strided(accs, stride, a, scalars);
        let accelerated = simd::mul_add_each(accs, stride, a, scalars, |scalars| {
            multiples_of_each(scalars, Self::double)
        });
        if !accelerated {
            for (acc, &scalar) in accs.chunks_mut(stride).zip(scalars) {
                Self::mul_add_bitsliced(&mut acc[..a.len()], a, scalar);
            }
        }
    }

    #[inline]
    fn mul_add_rows<'a>(
        accs: &mut [u8],
        len: usize,
        rows: impl Iterator<Item = &'a [u8]>,
        scalars: &[u8],
    ) -> bool {
        simd::mul_add_rows(accs, len, rows, scalars, |scalars| {
            multiples_of_each(scalars, Self::double)
        })
    }
}

impl Gf256 {
    #[inline(always)]
    pub(super) fn mul_add_bitsliced(acc: &mut [u8], a: &[u8], scalar: u8) {
        let m: [u8; 8] = multiples(scalar, Self::double);
        for (r, &x) in acc.iter_mut().zip(a) {
            for (k, &mk) in m.iter().enumerate() {
                *r ^= mk & bit_mask(x >> k);
            }
        }
    }

    /// Multiplies by `x`.
    #[inline(always)]
    fn double(a: u8) -> u8 {
        (a << 1) ^ (bit_mask(a >> 7) & 0x1b)
    }
}

#[cfg(kani)]
mod proofs {
    use super::*;

    #[kani::proof]
    #[kani::unwind(9)]
    fn mul_add_bitsliced_is_elementwise() {
        let before: [u8; 3] = kani::any();
        let a: [u8; 3] = kani::any();
        let scalar: u8 = kani::any();

        let mut after = before;
        Gf256::mul_add_bitsliced(&mut after, &a, scalar);

        let i: usize = kani::any();
        kani::assume(i < after.len());
        assert_eq!(after[i], before[i] ^ Gf256::mul(scalar, a[i]));
    }
}
