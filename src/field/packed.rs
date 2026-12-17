//! Element access in packed vectors.

use super::BinaryField;
use crate::secret::SecretBytes;

/// Bytes in a packed vector of `len` elements, rounded up.
pub(crate) const fn packed_len<F: BinaryField>(len: usize) -> usize {
    (len * F::BITS).div_ceil(8)
}

#[inline(always)]
pub(crate) fn get<F: BinaryField>(v: &[u8], i: usize) -> u8 {
    let bit = i * F::BITS;
    (v[bit / 8] >> (bit % 8)) & (0xff >> (8 - F::BITS))
}

/// XORs `x` into element `i`.
#[inline(always)]
pub(crate) fn add_at<F: BinaryField>(v: &mut [u8], i: usize, x: u8) {
    let bit = i * F::BITS;
    v[bit / 8] ^= x << (bit % 8);
}

/// XORs `len` elements of `src` from `src_start` into `dst` at `dst_start`.
#[inline]
pub(crate) fn add_run<F: BinaryField>(
    dst: &mut [u8],
    dst_start: usize,
    src: &[u8],
    src_start: usize,
    len: usize,
) {
    let [dst_bit, src_bit, bits] = [dst_start, src_start, len].map(|i| i * F::BITS);
    if (dst_bit | src_bit | bits).is_multiple_of(8) {
        let bytes = bits / 8;
        add(
            &mut dst[dst_bit / 8..][..bytes],
            &src[src_bit / 8..][..bytes],
        );
    } else {
        for i in 0..len {
            add_at::<F>(dst, dst_start + i, get::<F>(src, src_start + i));
        }
    }
}

#[inline(always)]
pub(crate) fn add(acc: &mut [u8], a: &[u8]) {
    assert_eq!(acc.len(), a.len());
    for (r, &x) in acc.iter_mut().zip(a) {
        *r ^= x;
    }
}

/// Packs a vector given as one element per byte.
pub(crate) fn pack<F: BinaryField>(elements: &[u8]) -> SecretBytes {
    let mut packed = SecretBytes::zeros(packed_len::<F>(elements.len()));
    for (i, &x) in elements.iter().enumerate() {
        add_at::<F>(&mut packed, i, x);
    }
    packed
}

/// Unpacks `len` elements to one per byte.
pub(crate) fn unpack<F: BinaryField>(packed: &[u8], len: usize) -> SecretBytes {
    SecretBytes::from_vec((0..len).map(|i| get::<F>(packed, i)).collect())
}
