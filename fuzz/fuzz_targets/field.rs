//! Compares the vector kernels with element-wise multiplication.

#![no_main]

use arbitrary::Arbitrary;
use libfuzzer_sys::fuzz_target;
use uov_crypto::field::{BinaryField, Gf16, Gf256};
use uov_crypto_fuzz::stretch;

#[derive(Arbitrary, Debug)]
struct Input<'a> {
    len: u8,
    /// Extra bytes between vectors, and before the first.
    gap: u8,
    offset: u8,
    scalars: [u8; 20],
    scalar_count: u8,
    data: &'a [u8],
}

/// Adds `scalar * a` to `acc` one element at a time.
fn reference<F: BinaryField>(acc: &mut [u8], a: &[u8], scalar: u8) {
    for (r, &x) in acc.iter_mut().zip(a) {
        for shift in (0..8).step_by(F::BITS) {
            let element = (x >> shift) & (0xff >> (8 - F::BITS));
            *r ^= F::mul(element, scalar) << shift;
        }
    }
}

fn check<F: BinaryField>(input: &Input<'_>) {
    let len = usize::from(input.len);
    let offset = usize::from(input.offset % 64);
    let stride = len + usize::from(input.gap % 32) + 1;
    let count = usize::from(input.scalar_count) % (input.scalars.len() + 1);
    let scalars = input.scalars.map(|x| x & (0xff >> (8 - F::BITS)));
    let scalars = &scalars[..count];

    let data = stretch(input.data, offset + (count + 1) * stride);
    let a = &data[offset..];
    let acc = stretch(&data[data.len() / 2..], data.len());

    // One accumulator for many vectors.
    let mut got = acc.clone();
    F::mul_add_many(&mut got[offset..][..len], &a[..count * len], scalars);
    let mut want = acc.clone();
    for (i, &scalar) in scalars.iter().enumerate() {
        reference::<F>(&mut want[offset..][..len], &a[i * len..][..len], scalar);
    }
    assert_eq!(got, want, "mul_add_many");

    // One vector for many accumulators.
    let mut got = acc.clone();
    F::mul_add_each(&mut got[offset..], stride, &a[..len], scalars);
    let mut want = acc.clone();
    for (i, &scalar) in scalars.iter().enumerate() {
        reference::<F>(&mut want[offset + i * stride..][..len], &a[..len], scalar);
    }
    assert_eq!(got, want, "mul_add_each");

    if let Some(&scalar) = scalars.first() {
        let mut got = acc.clone();
        F::mul_add(&mut got[offset..][..len], &a[..len], scalar);
        let mut want = acc;
        reference::<F>(&mut want[offset..][..len], &a[..len], scalar);
        assert_eq!(got, want, "mul_add");
    }
}

fuzz_target!(|input: Input<'_>| {
    check::<Gf16>(&input);
    check::<Gf256>(&input);
});
