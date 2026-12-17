use super::{
    BinaryField, bit_mask, check_strided, check_triangle, inverses, lookup, multiples,
    multiples_of_each, quadratic_form, simd, triangle_by_rows,
};

/// GF(16) = GF(2)\[x\] / (x^4 + x + 1), two elements per byte.
#[derive(Clone, Copy, Debug)]
pub struct Gf16;

impl BinaryField for Gf16 {
    const BITS: usize = 4;

    #[inline]
    fn mul(a: u8, b: u8) -> u8 {
        let m: [u8; 4] = multiples(a, Self::double);
        (0..4).fold(0, |r, k| r ^ (m[k] & bit_mask(b >> k)))
    }

    #[inline]
    fn inv(a: u8) -> u8 {
        lookup(&Self::INVERSES, a)
    }

    #[inline]
    fn mul_add(acc: &mut [u8], a: &[u8], scalar: u8) {
        assert_eq!(acc.len(), a.len());
        let accelerated = acc.len() > Self::BITSLICED_MAX_LEN
            && (simd::gfni::mul_add::<Self>(acc, a, scalar)
                || simd::mul_add(acc, a, || {
                    let [a, b, c, d] = multiples(scalar, Self::double);
                    [a, b, c, d, a << 4, b << 4, c << 4, d << 4]
                }));
        if !accelerated {
            Self::mul_add_bitsliced(acc, a, scalar);
        }
    }

    #[inline]
    fn mul_add_many(acc: &mut [u8], a: &[u8], scalars: &[u8]) {
        assert_eq!(a.len(), acc.len() * scalars.len());
        let accelerated = simd::gfni::mul_add_many::<Self>(acc, a, scalars)
            || simd::mul_add_many(acc, a, scalars, Self::bit_products);
        if !accelerated {
            for (a, &scalar) in a.chunks_exact(acc.len().max(1)).zip(scalars) {
                Self::mul_add_bitsliced(acc, a, scalar);
            }
        }
    }

    #[inline]
    fn mul_add_triangle(accs: &mut [u8], a: &[u8], scalars: &[u8]) {
        check_triangle(accs.len(), a, scalars);
        if !simd::gfni::mul_add_triangle::<Self>(accs, a, scalars)
            && !simd::mul_add_triangle(accs, a, scalars, Self::bit_products)
        {
            triangle_by_rows::<Self>(accs, a, scalars);
        }
    }

    #[inline]
    fn mul_add_quadratic_form(acc: &mut [u8], a: &[u8], x: &[u8]) {
        quadratic_form::<Self>(acc, a, x, |a_x| {
            simd::gfni::mul_add_triangle::<Self>(a_x, a, x)
                || simd::mul_add_triangle(a_x, a, x, Self::bit_products)
        });
    }

    #[inline]
    fn mul_add_each(accs: &mut [u8], stride: usize, a: &[u8], scalars: &[u8]) {
        check_strided(accs, stride, a, scalars);
        if !simd::gfni::mul_add_each::<Self>(accs, stride, a, scalars)
            && !simd::mul_add_each(accs, stride, a, scalars, Self::bit_products)
        {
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
        // Table lookups decline the same lengths as GFNI.
        if simd::gfni::available() {
            return simd::gfni::mul_add_rows::<Self>(accs, len, rows, scalars);
        }
        simd::mul_add_rows(accs, len, rows, scalars, Self::bit_products)
    }
}

impl Gf16 {
    /// `x` generates the multiplicative group.
    const INVERSES: [u8; 16] = inverses(0b1_0011, 2);

    /// Length up to which the bitsliced kernel beats SIMD, measured on an
    /// Apple M3.
    const BITSLICED_MAX_LEN: usize = 15;

    #[inline(always)]
    pub(super) fn mul_add_bitsliced(acc: &mut [u8], a: &[u8], scalar: u8) {
        let m: [u8; 4] = multiples(scalar, Self::double);
        for (r, &x) in acc.iter_mut().zip(a) {
            // Products are at most 0x11 * 0xf, so nibbles never carry.
            for (k, &mk) in m.iter().enumerate() {
                *r ^= ((x >> k) & 0x11).wrapping_mul(mk);
            }
        }
    }

    /// Products of each scalar with each bit of a byte.
    #[inline(always)]
    fn bit_products<const N: usize>(scalars: [u8; N]) -> [[u8; N]; 8] {
        // Shift for the high nibble, which is a separate element.
        let mut bits: [_; 8] = multiples_of_each(scalars, Self::double);
        let (low, high) = bits.split_at_mut(4);
        for (high, low) in high.iter_mut().zip(low) {
            for (high, &mut low) in high.iter_mut().zip(low) {
                *high = low << 4;
            }
        }
        bits
    }

    /// Multiplies by `x`.
    #[inline(always)]
    fn double(a: u8) -> u8 {
        ((a << 1) & 0xf) ^ (bit_mask(a >> 3) & 0x3)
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
        kani::assume(scalar < 16);

        let mut after = before;
        Gf16::mul_add_bitsliced(&mut after, &a, scalar);

        let i: usize = kani::any();
        kani::assume(i < after.len());
        let product = Gf16::mul(scalar, a[i] & 0xf) | (Gf16::mul(scalar, a[i] >> 4) << 4);
        assert_eq!(after[i], before[i] ^ product);
    }
}
