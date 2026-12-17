use alloc::{vec, vec::Vec};

use super::*;
use crate::field::{Gf16, Gf256};
use proptest::prelude::*;

const N: usize = 6;

fn apply<F: BinaryField>(a_cols: &[u8], x: &[u8]) -> Vec<u8> {
    let col_len = a_cols.len() / N;
    let mut b = vec![0; col_len];
    for (col, &xi) in a_cols.chunks_exact(col_len).zip(x) {
        F::mul_add(&mut b, col, xi);
    }
    b
}

fn check<F: BinaryField>(a_cols: &[u8], x: &[u8]) {
    let b = apply::<F>(a_cols, x);
    match solve::<F>(a_cols, &b, N) {
        Some(got) => assert_eq!(&got[..], x),
        None => {
            // One column must be in the span of the others.
            let independent = (0..N).all(|c| {
                let mut rest = a_cols.to_vec();
                let len = a_cols.len() / N;
                let target = rest[c * len..(c + 1) * len].to_vec();
                rest[c * len..(c + 1) * len].fill(0);
                !in_span::<F>(&rest, &target)
            });
            assert!(!independent, "solver rejected an invertible matrix");
        }
    }
}

/// Independent elimination.
fn in_span<F: BinaryField>(cols: &[u8], target: &[u8]) -> bool {
    let len = cols.len() / N;
    let mut target = target.to_vec();
    let mut basis: Vec<(usize, Vec<u8>)> = Vec::new();
    let reduce = |v: &mut Vec<u8>, basis: &[(usize, Vec<u8>)]| {
        for (lead, b) in basis {
            let f = F::mul(field::get::<F>(v, *lead), F::inv(field::get::<F>(b, *lead)));
            F::mul_add(v, b, f);
        }
    };
    for col in cols.chunks_exact(len) {
        let mut v = col.to_vec();
        reduce(&mut v, &basis);
        if let Some(lead) = (0..N).find(|&i| field::get::<F>(&v, i) != 0) {
            basis.push((lead, v));
        }
    }
    reduce(&mut target, &basis);
    target.iter().all(|&b| b == 0)
}

/// Textbook elimination on unpacked elements.
fn reference<F: BinaryField>(mut rows: Vec<Vec<u8>>) -> Option<Vec<u8>> {
    let n = rows.len();
    for i in 0..n {
        let pivot = (i..n).find(|&r| rows[r][i] != 0)?;
        rows.swap(i, pivot);
        let inverse = F::inv(rows[i][i]);
        for x in &mut rows[i] {
            *x = F::mul(*x, inverse);
        }
        let pivot_row = rows[i].clone();
        for (r, row) in rows.iter_mut().enumerate() {
            let factor = row[i];
            if r != i {
                for (x, &p) in row.iter_mut().zip(&pivot_row) {
                    *x ^= F::mul(p, factor);
                }
            }
        }
    }
    Some(rows.iter().map(|row| row[n]).collect())
}

/// Compares with [`reference`] for rows of several blocks.
fn check_reference<F: BinaryField>(n: usize, entries: &[u8]) {
    let col_len = (n * F::BITS).div_ceil(8);
    let mut a = vec![0; n * col_len];
    let mut b = vec![0; col_len];
    let mut rows = vec![vec![0; n + 1]; n];
    for (r, row) in rows.iter_mut().enumerate() {
        for (c, x) in row.iter_mut().enumerate() {
            *x = entries[r * (n + 1) + c] & (0xff >> (8 - F::BITS));
            let col = if c < n {
                &mut a[c * col_len..]
            } else {
                &mut b[..]
            };
            field::add_at::<F>(col, r, *x);
        }
    }
    let got = solve::<F>(&a, &b, n).map(|x| x.to_vec());
    assert_eq!(got, reference::<F>(rows));
}

fn check_transpose<F: BinaryField>(count: usize, len: usize, entries: &[u8]) {
    let src_stride = field::packed_len::<F>(len);
    let out_stride = padded_len::<F>(count);
    let src = &entries[..count * src_stride];
    let mut out = vec![0; len * out_stride];
    transpose::<F>(src, src_stride, count, len, &mut out, out_stride);

    let mut want = vec![0; len * out_stride];
    for s in 0..count {
        for e in 0..len {
            let x = field::get::<F>(&src[s * src_stride..], e);
            field::add_at::<F>(&mut want[e * out_stride..], s, x);
        }
    }
    assert_eq!(out, want);
}

proptest! {
    #[test]
    fn transpose_swaps_indices(
        count in 1usize..40,
        half_len in 1usize..20,
        entries in proptest::collection::vec(any::<u8>(), 40 * 40),
    ) {
        check_transpose::<Gf256>(count, half_len, &entries);
        check_transpose::<Gf256>(count, 2 * half_len, &entries);
        check_transpose::<Gf16>(count, 2 * half_len, &entries);
        check_transpose::<Gf16>(count, 2 * half_len - 1, &entries);
    }

    #[test]
    fn matches_reference(
        n in 1usize..40,
        entries in proptest::collection::vec(any::<u8>(), 40 * 41),
        mask in proptest::sample::select(vec![1u8, 3, 0xff]),
    ) {
        let entries: Vec<u8> = entries.iter().map(|x| x & mask).collect();
        check_reference::<Gf256>(n, &entries);
        check_reference::<Gf16>(n, &entries);
    }

    #[test]
    fn solves_gf256(
        a in proptest::collection::vec(any::<u8>(), N * N),
        x in proptest::collection::vec(any::<u8>(), N),
    ) {
        check::<Gf256>(&a, &x);
    }

    // Sparse entries make zero pivots and singular matrices common.
    #[test]
    fn solves_sparse_gf256(
        a in proptest::collection::vec(0u8..2, N * N),
        x in proptest::collection::vec(any::<u8>(), N),
    ) {
        check::<Gf256>(&a, &x);
    }

    #[test]
    fn solve_many_matches_solve(
        a in proptest::collection::vec(any::<u8>(), N * N),
        bs in proptest::collection::vec(any::<u8>(), 3 * N),
    ) {
        let together = solve_many::<Gf256>(&a, &bs, N, 3);
        for (i, b) in bs.as_chunks::<N>().0.iter().enumerate() {
            let alone = solve::<Gf256>(&a, b, N);
            match (&together, &alone) {
                (Some(x), Some(y)) => prop_assert_eq!(&x[i * N..][..N], &y[..]),
                (None, None) => {}
                _ => prop_assert!(false, "disagreed on singularity"),
            }
        }
    }

    #[test]
    fn solves_gf16(
        a in proptest::collection::vec(any::<u8>(), N * N / 2),
        x in proptest::collection::vec(0u8..16, N),
    ) {
        check::<Gf16>(&a, &x);
    }
}
