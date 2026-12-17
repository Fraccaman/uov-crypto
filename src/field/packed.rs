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

#[cfg(kani)]
mod proofs {
    use super::*;

    /// A field of which only the element width matters.
    struct Width<const BITS: usize>;

    impl<const BITS: usize> BinaryField for Width<BITS> {
        const BITS: usize = BITS;

        fn mul(_: u8, _: u8) -> u8 {
            unreachable!()
        }

        fn inv(_: u8) -> u8 {
            unreachable!()
        }

        fn mul_add(_: &mut [u8], _: &[u8], _: u8) {
            unreachable!()
        }
    }

    /// Bytes per vector. Enough for runs with unaligned ends around a whole
    /// byte.
    const LEN: usize = 4;

    /// An arbitrary index into a vector of `LEN` bytes.
    fn any_index<F: BinaryField>() -> usize {
        let i = kani::any();
        kani::assume(i < LEN * 8 / F::BITS);
        i
    }

    /// `add_at` adds to the given element and changes no other.
    fn check_add_at<F: BinaryField>() {
        let before: [u8; LEN] = kani::any();
        let (i, j) = (any_index::<F>(), any_index::<F>());
        let x: u8 = kani::any();
        kani::assume(x <= 0xff >> (8 - F::BITS));

        let mut after = before;
        add_at::<F>(&mut after, i, x);

        let added = if i == j { x } else { 0 };
        assert_eq!(get::<F>(&after, j), get::<F>(&before, j) ^ added);
    }

    /// `add_run` adds exactly the run, whether or not it is byte-aligned.
    fn check_add_run<F: BinaryField>() {
        let elements = LEN * 8 / F::BITS;
        let before: [u8; LEN] = kani::any();
        let src: [u8; LEN] = kani::any();
        let [dst_start, src_start, len]: [usize; 3] = kani::any();
        kani::assume(len <= elements);
        kani::assume(dst_start <= elements - len && src_start <= elements - len);

        let mut after = before;
        add_run::<F>(&mut after, dst_start, &src, src_start, len);

        let j = any_index::<F>();
        let added = if (dst_start..dst_start + len).contains(&j) {
            get::<F>(&src, src_start + (j - dst_start))
        } else {
            0
        };
        assert_eq!(get::<F>(&after, j), get::<F>(&before, j) ^ added);
    }

    /// Instantiates the checks for an element width. Loops run at most once per
    /// element.
    macro_rules! proofs {
        ($name:ident, $bits:literal) => {
            mod $name {
                use super::*;

                #[kani::proof]
                fn add_at_changes_one_element() {
                    check_add_at::<Width<$bits>>();
                }

                #[kani::proof]
                #[kani::unwind(33)]
                fn add_run_adds_exactly_the_run() {
                    check_add_run::<Width<$bits>>();
                }
            }
        };
    }

    proofs!(bits_1, 1);
    proofs!(bits_2, 2);
    proofs!(bits_4, 4);
    proofs!(bits_8, 8);
}
