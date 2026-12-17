//! Checks the field axioms, and compares the vector kernels with element-wise
//! multiplication.

#![no_main]

use arbitrary::Arbitrary;
use libfuzzer_sys::fuzz_target;
use uov_crypto::field::{BinaryField, Gf16, Gf256};
use uov_crypto_fuzz::{params::Gf4, stretch};

#[derive(Arbitrary, Debug)]
struct Input<'a> {
    len: u8,
    /// Extra bytes between vectors.
    gap: u8,
    /// Bytes before the first vector and the first accumulator, so that
    /// they are aligned differently.
    offset: u8,
    acc_offset: u8,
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

/// Checks multiplication and inversion on the given elements.
fn axioms<F: BinaryField>(elements: &[u8]) {
    assert_eq!(F::inv(0), 0, "inv(0)");
    for &a in elements {
        assert_eq!(F::mul(a, 1), a, "identity");
        assert_eq!(F::mul(a, 0), 0, "zero");
        if a != 0 {
            assert_eq!(F::mul(a, F::inv(a)), 1, "inverse");
        }
        for &b in elements {
            assert_eq!(F::mul(a, b), F::mul(b, a), "commutativity");
            for &c in &elements[..elements.len().min(4)] {
                assert_eq!(
                    F::mul(F::mul(a, b), c),
                    F::mul(a, F::mul(b, c)),
                    "associativity"
                );
                assert_eq!(
                    F::mul(a, b ^ c),
                    F::mul(a, b) ^ F::mul(a, c),
                    "distributivity"
                );
            }
        }
    }
}

fn check<F: BinaryField>(input: &Input<'_>) {
    let len = usize::from(input.len);
    let offset = usize::from(input.offset % 64);
    let acc_offset = usize::from(input.acc_offset % 64);
    let stride = len + usize::from(input.gap % 32) + 1;
    let count = usize::from(input.scalar_count) % (input.scalars.len() + 1);
    let scalars = input.scalars.map(|x| x & (0xff >> (8 - F::BITS)));
    let scalars = &scalars[..count];
    axioms::<F>(scalars);

    // Room for a vector per scalar and one more, and for two rows; the
    // vectors also hold a triangle of rows.
    let room = ((count + 1) * stride).max(2 * len);
    let triangle = (count + 1) * (count + 2) / 2 * stride;
    let data = stretch(input.data, offset + room.max(triangle));
    let a = &data[offset..];
    let acc = stretch(&data[data.len() / 2..], acc_offset + room);
    let offset = acc_offset;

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

    // Rows of different lengths, if the kernel supports `len`.
    let counts = [count, count / 2];
    let rows = || counts.iter().map(|&count| &a[..count * len]);
    let mut got = acc.clone();
    if F::mul_add_rows(&mut got[offset..][..2 * len], len, rows(), scalars) {
        let mut want = acc.clone();
        for (i, row) in rows().enumerate() {
            let scalars = &scalars[count - counts[i]..];
            for (a, &scalar) in row.chunks_exact(len).zip(scalars) {
                reference::<F>(&mut want[offset + i * len..][..len], a, scalar);
            }
        }
        assert_eq!(got, want, "mul_add_rows");
    } else {
        assert_eq!(got, acc, "mul_add_rows");
    }

    // A row of an upper triangular matrix for each accumulator.
    let mut got = acc.clone();
    let accs = &mut got[offset..][..count * len];
    F::mul_add_triangle(accs, &a[..count * (count + 1) / 2 * len], scalars);
    let mut want = acc.clone();
    let mut entries = a.chunks_exact(len.max(1));
    for i in 0..count {
        for &scalar in &scalars[i..] {
            let acc = &mut want[offset + i * len..][..len];
            reference::<F>(acc, entries.next().unwrap(), scalar);
        }
    }
    assert_eq!(got, want, "mul_add_triangle");

    // The quadratic form of the same matrix.
    let mut got = acc.clone();
    let a_x = &want[offset..][..count * len];
    let a_x: Vec<u8> = a_x.iter().zip(&acc[offset..]).map(|(x, y)| x ^ y).collect();
    F::mul_add_quadratic_form(&mut got[..len], &a[..count * (count + 1) / 2 * len], scalars);
    let mut want = acc.clone();
    for (i, &scalar) in scalars.iter().enumerate() {
        reference::<F>(&mut want[..len], &a_x[i * len..][..len], scalar);
    }
    assert_eq!(got, want, "mul_add_quadratic_form");

    if let Some(&scalar) = scalars.first() {
        let mut got = acc.clone();
        F::mul_add(&mut got[offset..][..len], &a[..len], scalar);
        let mut want = acc;
        reference::<F>(&mut want[offset..][..len], &a[..len], scalar);
        assert_eq!(got, want, "mul_add");
    }
}

fuzz_target!(|input: Input<'_>| {
    // Gf4 checks the default kernels.
    check::<Gf4>(&input);
    check::<Gf16>(&input);
    check::<Gf256>(&input);
});
