use super::*;
use alloc::vec::Vec;
use proptest::prelude::*;

/// Schoolbook carry-less multiplication.
fn reference_mul(a: u8, b: u8, bits: u32, modulus: u16) -> u8 {
    let mut r = 0u16;
    for k in 0..bits {
        if (b >> k) & 1 == 1 {
            r ^= u16::from(a) << k;
        }
    }
    for k in (bits..2 * bits).rev() {
        if (r >> k) & 1 == 1 {
            r ^= modulus << (k - bits);
        }
    }
    r as u8
}

fn check_exhaustively<F: BinaryField>(modulus: u16) {
    let order = 1u16 << F::BITS;
    for a in 0..order {
        let a = a as u8;
        for b in 0..order {
            let b = b as u8;
            assert_eq!(F::mul(a, b), reference_mul(a, b, F::BITS as u32, modulus));
        }
        assert_eq!(F::mul(a, F::inv(a)), u8::from(a != 0));
    }
}

fn check_mul_add<F: BinaryField>(acc: &[u8], a: &[u8], scalar: u8) {
    let mut got = acc.to_vec();
    F::mul_add(&mut got, a, scalar);
    for i in 0..acc.len() * 8 / F::BITS {
        let want = get::<F>(acc, i) ^ F::mul(get::<F>(a, i), scalar);
        assert_eq!(get::<F>(&got, i), want);
    }
}

fn check_mul_add_many<F: BinaryField>(acc: &[u8], a: &[u8], scalars: &[u8]) {
    let mut got = acc.to_vec();
    F::mul_add_many(&mut got, a, scalars);
    let mut want = acc.to_vec();
    for i in 0..scalars.len() {
        F::mul_add(&mut want, &a[i * acc.len()..][..acc.len()], scalars[i]);
    }
    assert_eq!(got, want);
}

fn check_mul_add_triangle<F: BinaryField>(accs: &[u8], a: &[u8], scalars: &[u8]) {
    let mut got = accs.to_vec();
    F::mul_add_triangle(&mut got, a, scalars);
    let mut want = accs.to_vec();
    let mut entries = a.chunks_exact(accs.len() / scalars.len());
    for (i, acc) in want
        .chunks_exact_mut(accs.len() / scalars.len())
        .enumerate()
    {
        for &scalar in &scalars[i..] {
            F::mul_add(acc, entries.next().unwrap(), scalar);
        }
    }
    assert_eq!(got, want);
}

/// Checks [`BinaryField::mul_add_quadratic_form`] against
/// [`BinaryField::mul_add_triangle`], which `check_mul_add_triangle` checks.
fn check_mul_add_quadratic_form<F: BinaryField>(acc: &[u8], a: &[u8], x: &[u8]) {
    let mut got = acc.to_vec();
    F::mul_add_quadratic_form(&mut got, a, x);
    let mut a_x = acc.repeat(x.len());
    a_x.fill(0);
    F::mul_add_triangle(&mut a_x, a, x);
    let mut want = acc.to_vec();
    F::mul_add_many(&mut want, &a_x, x);
    assert_eq!(got, want);
}

/// Only the required methods, to check the defaults of the others.
struct Plain;

impl BinaryField for Plain {
    const BITS: usize = 8;

    fn mul(a: u8, b: u8) -> u8 {
        Gf256::mul(a, b)
    }

    fn inv(a: u8) -> u8 {
        Gf256::inv(a)
    }

    fn mul_add(acc: &mut [u8], a: &[u8], scalar: u8) {
        Gf256::mul_add_bitsliced(acc, a, scalar);
    }
}

fn check_mul_add_each<F: BinaryField>(
    accs: &[u8],
    offset: usize,
    stride: usize,
    a: &[u8],
    scalars: &[u8],
) {
    let mut got = accs.to_vec();
    F::mul_add_each(&mut got[offset..], stride, a, scalars);
    // Bytes between and after the vectors must not change.
    let mut want = accs.to_vec();
    for (i, &scalar) in scalars.iter().enumerate() {
        F::mul_add(&mut want[offset + i * stride..][..a.len()], a, scalar);
    }
    assert_eq!(got, want);
}

/// Checks rows of `counts` vectors, if rows are accelerated for `len`.
fn check_mul_add_rows<F: BinaryField>(
    accs: &[u8],
    len: usize,
    mut data: &[u8],
    counts: &[usize],
    scalars: &[u8],
) {
    let rows: Vec<&[u8]> = counts
        .iter()
        .map(|count| data.split_off(..count * len).unwrap())
        .collect();
    let mut got = accs.to_vec();
    let mut want = accs.to_vec();
    let accelerated = F::mul_add_rows(&mut got, len, rows.iter().copied(), scalars);
    let supported = cfg!(all(
        feature = "simd",
        any(
            target_arch = "aarch64",
            all(target_arch = "wasm32", target_feature = "simd128")
        )
    ));
    assert!(accelerated || !supported || !(16..=128).contains(&len));
    if accelerated {
        for (acc, row) in want.chunks_exact_mut(len).zip(rows) {
            let scalars = &scalars[scalars.len() - row.len() / len..];
            for (a, &scalar) in row.chunks_exact(len).zip(scalars) {
                F::mul_add(acc, a, scalar);
            }
        }
    }
    assert_eq!(got, want);
}

#[test]
fn gf16_matches_schoolbook() {
    check_exhaustively::<Gf16>(0b1_0011);
}

#[test]
fn gf256_matches_schoolbook() {
    check_exhaustively::<Gf256>(0x11b);
}

/// Covers every scalar, and lengths around every vector boundary.
#[test]
fn mul_add_matches_bitsliced() {
    let a: Vec<u8> = (0..=u8::MAX).map(|i| i.wrapping_mul(167) ^ 0x5c).collect();
    let acc: Vec<u8> = a.iter().rev().copied().collect();
    for len in (0..=100).chain([a.len()]) {
        for scalar in 0..=u8::MAX {
            let (mut got, mut want) = (acc.clone(), acc.clone());
            Gf256::mul_add(&mut got[..len], &a[..len], scalar);
            Gf256::mul_add_bitsliced(&mut want[..len], &a[..len], scalar);
            assert_eq!(got, want);
            Gf16::mul_add(&mut got[..len], &a[..len], scalar & 0xf);
            Gf16::mul_add_bitsliced(&mut want[..len], &a[..len], scalar & 0xf);
            assert_eq!(got, want);
        }
    }
}

/// Covers every scalar, and lengths around every vector boundary.
#[test]
fn mul_add_rows_is_repeated_mul_add() {
    const ROWS: [usize; 4] = [5, 0, 3, 1];
    let data: Vec<u8> = (0..9 * 140).map(|i| (i * 167 + i / 256) as u8).collect();
    for len in 0..=140 {
        let accs = &data[7..][..ROWS.len() * len];
        for x in (0..=u8::MAX).step_by(5) {
            let scalars: [u8; 5] = core::array::from_fn(|i| x.wrapping_add(i as u8));
            check_mul_add_rows::<Gf256>(accs, len, &data, &ROWS, &scalars);
            let scalars = scalars.map(|x| x & 0xf);
            check_mul_add_rows::<Gf16>(accs, len, &data, &ROWS, &scalars);
        }
        // More scalars than are prepared at once.
        let scalars: [u8; 20] = core::array::from_fn(|i| (i * 13) as u8 & 0xf);
        let row = &data[..9 * len];
        check_mul_add_rows::<Gf256>(&accs[..len], len, row, &[9], &scalars);
        check_mul_add_rows::<Gf16>(&accs[..len], len, row, &[9], &scalars);
    }
}

/// Covers lengths around every vector boundary, up to several passes of the
/// widest vectors, and one batch of scalars more than fits.
#[test]
fn mul_add_many_handles_every_length() {
    let bytes: Vec<u8> = (0..17 * 420)
        .map(|i| ((i * 167) >> 3) as u8 ^ 0x5c)
        .collect();
    for len in 0..=420 {
        for count in [1, 2, 16, 17] {
            let scalars = &bytes[7..][..count];
            check_mul_add_many::<Gf256>(&bytes[..len], &bytes[..count * len], scalars);
            let scalars: Vec<u8> = scalars.iter().map(|x| x & 0xf).collect();
            check_mul_add_many::<Gf16>(&bytes[..len], &bytes[..count * len], &scalars);
        }
    }
}

/// Covers lengths around every vector boundary.
#[test]
fn mul_add_triangle_handles_every_length() {
    let bytes: Vec<u8> = (0..18 * 19 / 2 * 100)
        .map(|i| ((i * 167) >> 3) as u8 ^ 0x5c)
        .collect();
    for len in 1..=100 {
        for n in [1, 2, 5, 16, 18] {
            let (accs, a) = (&bytes[3..][..n * len], &bytes[..n * (n + 1) / 2 * len]);
            let scalars = &bytes[7..][..n];
            check_mul_add_triangle::<Gf256>(accs, a, scalars);
            check_mul_add_triangle::<Plain>(accs, a, scalars);
            let acc = &accs[..len];
            check_mul_add_quadratic_form::<Gf256>(acc, a, scalars);
            check_mul_add_quadratic_form::<Plain>(acc, a, scalars);
            let mut got = acc.to_vec();
            Gf256::mul_add_quadratic_form(&mut got, a, scalars);
            let mut plain = acc.to_vec();
            Plain::mul_add_quadratic_form(&mut plain, a, scalars);
            assert_eq!(got, plain);
            let scalars: Vec<u8> = scalars.iter().map(|x| x & 0xf).collect();
            check_mul_add_triangle::<Gf16>(accs, a, &scalars);
            check_mul_add_quadratic_form::<Gf16>(&accs[..len], a, &scalars);
        }
    }
}

#[test]
fn mul_add_triangle_accepts_empty_matrices() {
    Gf256::mul_add_triangle(&mut [], &[], &[]);
    Gf256::mul_add_triangle(&mut [], &[], &[1, 2, 3]);
}

#[test]
#[should_panic = "assertion `left == right` failed"]
fn mul_add_triangle_rejects_wrong_lengths() {
    Gf256::mul_add_triangle(&mut [0; 8], &[1; 11], &[1, 2]);
}

#[test]
#[should_panic = "assertion `left == right` failed"]
fn mul_add_quadratic_form_rejects_wrong_lengths() {
    Gf256::mul_add_quadratic_form(&mut [0; 4], &[1; 11], &[1, 2]);
}

#[test]
#[should_panic = "assertion failed"]
fn mul_add_each_rejects_missing_vectors() {
    Gf256::mul_add_each(&mut [0; 11], 4, &[1; 4], &[1, 2, 3]);
}

#[test]
#[should_panic = "assertion failed"]
fn mul_add_each_rejects_overlapping_vectors() {
    Gf256::mul_add_each(&mut [0; 12], 3, &[1; 4], &[1, 2, 3]);
}

#[test]
#[should_panic = "assertion failed"]
fn mul_add_each_rejects_zero_strides() {
    Gf256::mul_add_each(&mut [0; 12], 0, &[], &[1, 2, 3]);
}

proptest! {
    #[test]
    fn mul_add_is_elementwise(
        pairs in proptest::collection::vec(any::<(u8, u8)>(), 0..100),
        scalar: u8,
    ) {
        let (acc, a): (Vec<u8>, Vec<u8>) = pairs.into_iter().unzip();
        check_mul_add::<Gf16>(&acc, &a, scalar & 0xf);
        check_mul_add::<Gf256>(&acc, &a, scalar);
    }

    #[test]
    fn mul_add_many_is_repeated_mul_add(
        acc in proptest::collection::vec(any::<u8>(), 0..100),
        scalars in proptest::collection::vec(any::<u8>(), 0..40),
        seed: [u8; 32],
        offset in 0usize..16,
    ) {
        // Unaligned, to cover all relative positions of the vectors.
        let a: Vec<u8> = (0..offset + acc.len() * scalars.len())
            .map(|i| seed[i % 32] ^ (i / 32 * 7) as u8)
            .collect();
        let a = &a[offset..];
        check_mul_add_many::<Gf256>(&acc, a, &scalars);
        let scalars: Vec<u8> = scalars.iter().map(|x| x & 0xf).collect();
        check_mul_add_many::<Gf16>(&acc, a, &scalars);
    }

    #[test]
    fn mul_add_each_is_repeated_mul_add(
        a in proptest::collection::vec(any::<u8>(), 0..100),
        scalars in proptest::collection::vec(any::<u8>(), 0..40),
        seed: [u8; 32],
        gap in 1usize..20,
        extra in 0usize..40,
        offset in 0usize..16,
    ) {
        // The last vector may end before its stride does.
        let stride = a.len() + gap;
        let len = (scalars.len() * stride).saturating_sub(gap) + extra;
        let accs: Vec<u8> = (0..offset + len).map(|i| seed[i % 32] ^ (i / 32 * 7) as u8).collect();
        check_mul_add_each::<Gf256>(&accs, offset, stride, &a, &scalars);
        let scalars: Vec<u8> = scalars.iter().map(|x| x & 0xf).collect();
        check_mul_add_each::<Gf16>(&accs, offset, stride, &a, &scalars);
    }

    #[test]
    fn packing_round_trips(elements in proptest::collection::vec(0u8..16, 0..50)) {
        prop_assert_eq!(&unpack::<Gf16>(&pack::<Gf16>(&elements), elements.len())[..], &elements);
        prop_assert_eq!(&pack::<Gf256>(&elements)[..], &elements);
    }

    /// Runs that start or end within a byte take a different path.
    #[test]
    fn add_run_is_elementwise(
        dst in proptest::collection::vec(any::<u8>(), 20),
        src in proptest::collection::vec(any::<u8>(), 20),
        dst_start in 0usize..20,
        src_start in 0usize..20,
        len in 0usize..=20,
    ) {
        let mut got = dst.clone();
        add_run::<Gf16>(&mut got, dst_start, &src, src_start, len);
        for i in 0..40 {
            let added = if (dst_start..dst_start + len).contains(&i) {
                get::<Gf16>(&src, i - dst_start + src_start)
            } else {
                0
            };
            prop_assert_eq!(get::<Gf16>(&got, i), get::<Gf16>(&dst, i) ^ added);
        }
    }
}
