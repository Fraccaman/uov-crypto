use alloc::{vec, vec::Vec};

use super::*;
use crate::field::{Gf16, Gf256};
use proptest::prelude::*;

const N: usize = 6;

/// [`super::solve`] for `rhs` packed right-hand sides after the columns `a`.
fn solve_many<F: BinaryField>(
    a: &[u8],
    b: &[u8],
    n: usize,
    rhs: usize,
    window: usize,
) -> Option<SecretBytes> {
    let mut system = [a, b].concat();
    system.resize(system_len::<F>(n, rhs), 0);
    super::solve::<F>(&mut system, n, window)
}

fn solve<F: BinaryField>(a: &[u8], b: &[u8], n: usize, window: usize) -> Option<SecretBytes> {
    solve_many::<F>(a, b, n, 1, window)
}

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
    match solve::<F>(a_cols, &b, N, N) {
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

/// Compares with [`reference`] for columns of several blocks.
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
    let got = solve::<F>(&a, &b, n, n).map(|x| x.to_vec());
    assert_eq!(got, reference::<F>(rows));
}

/// Fills a packed vector of `n` elements from a simple generator.
fn random_column<F: BinaryField>(state: &mut u64, n: usize) -> Vec<u8> {
    let mut col = vec![0; field::packed_len::<F>(n)];
    for i in 0..n {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        field::add_at::<F>(&mut col, i, (*state >> 56) as u8 & (0xff >> (8 - F::BITS)));
    }
    col
}

/// The columns of a random unit upper triangular matrix, in a random order.
fn permuted_triangular<F: BinaryField>(n: usize, state: &mut u64) -> Vec<Vec<u8>> {
    let mut cols: Vec<Vec<u8>> = (0..n)
        .map(|j| {
            let mut col = random_column::<F>(state, n);
            for i in j..n {
                let x = field::get::<F>(&col, i);
                field::add_at::<F>(&mut col, i, x ^ u8::from(i == j));
            }
            col
        })
        .collect();
    for j in (1..n).rev() {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        cols.swap(j, (*state >> 33) as usize % (j + 1));
    }
    cols
}

fn check_permuted<F: BinaryField>(n: usize, seed: u64, rhs: usize) {
    let state = &mut { seed };
    let a = permuted_triangular::<F>(n, state).concat();
    let xs: Vec<Vec<u8>> = (0..rhs)
        .map(|_| field::unpack::<F>(&random_column::<F>(state, n), n).to_vec())
        .collect();
    let bs: Vec<u8> = xs.iter().flat_map(|x| apply_n::<F>(&a, x, n)).collect();
    let got = solve_many::<F>(&a, &bs, n, rhs, n).expect("the matrix is invertible");
    assert_eq!(&got[..], xs.concat());
}

fn check_dependent<F: BinaryField>(n: usize, seed: u64) {
    let state = &mut { seed };
    let mut cols = permuted_triangular::<F>(n, state);
    // Replace a column by a combination of the others.
    let k = (*state >> 40) as usize % n;
    let coefficients = field::unpack::<F>(&random_column::<F>(state, n), n);
    let mut dependent = vec![0; cols[0].len()];
    for (j, col) in cols.iter().enumerate() {
        if j != k {
            F::mul_add(&mut dependent, col, coefficients[j]);
        }
    }
    cols[k] = dependent;
    let a = cols.concat();
    let b = random_column::<F>(state, n);
    assert_eq!(solve::<F>(&a, &b, n, n), None);
}

/// A solution found with any window is correct, and none is missed with the
/// full width.
fn check_window<F: BinaryField>(a: &[u8], b: &[u8], n: usize, window: usize) {
    let full = solve::<F>(a, b, n, n);
    let got = solve::<F>(a, b, n, window);
    if let Some(x) = &got {
        assert_eq!(apply_n::<F>(a, x, n), b);
    }
    if got.is_some() || window + 1 >= n {
        assert_eq!(got, full);
    }
}

/// The identity with columns `i` and `i + distance` swapped, so that only
/// the latter fixes the zero pivot `i`.
fn check_distance<F: BinaryField>(n: usize, i: usize, distance: usize, seed: u64) {
    let state = &mut { seed };
    let mut cols: Vec<Vec<u8>> = (0..n)
        .map(|j| {
            let mut col = vec![0; field::packed_len::<F>(n)];
            field::add_at::<F>(&mut col, j, 1);
            col
        })
        .collect();
    cols.swap(i, i + distance);
    let a = cols.concat();
    let x = field::unpack::<F>(&random_column::<F>(state, n), n);
    let b = apply_n::<F>(&a, &x, n);
    if distance > 1 {
        assert_eq!(solve::<F>(&a, &b, n, distance - 1), None);
    }
    assert_eq!(solve::<F>(&a, &b, n, distance), Some(x));
}

/// [`apply`] for any order.
fn apply_n<F: BinaryField>(a_cols: &[u8], x: &[u8], n: usize) -> Vec<u8> {
    let col_len = a_cols.len() / n;
    let mut b = vec![0; col_len];
    for (col, &xi) in a_cols.chunks_exact(col_len).zip(x) {
        F::mul_add(&mut b, col, xi);
    }
    b
}

proptest! {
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

    /// Orders around the block sizes of both fields, where columns end
    /// exactly on a block or just past one.
    #[test]
    fn matches_reference_around_blocks(
        n in proptest::sample::select(vec![15usize, 16, 17, 31, 32, 33, 47, 48, 49, 63, 64, 65]),
        entries in proptest::collection::vec(any::<u8>(), 65 * 66),
        mask in proptest::sample::select(vec![1u8, 0xff]),
    ) {
        let entries: Vec<u8> = entries.iter().map(|x| x & mask).collect();
        check_reference::<Gf256>(n, &entries);
        check_reference::<Gf16>(n, &entries);
    }

    /// Every pivot that a permutation moves is zero when reached.
    #[test]
    fn solves_permuted_triangular(
        n in 1usize..70,
        seed: u64,
        rhs in 1usize..4,
    ) {
        check_permuted::<Gf256>(n, seed, rhs);
        check_permuted::<Gf16>(n, seed, rhs);
    }

    #[test]
    fn rejects_dependent_columns(
        n in 2usize..70,
        seed: u64,
    ) {
        check_dependent::<Gf256>(n, seed);
        check_dependent::<Gf16>(n, seed);
    }

    /// Permutations and sparse entries make zero pivots common, which windows
    /// wider than the columns that remain must also fix.
    #[test]
    fn windowed_solutions_are_correct(
        n in 1usize..40,
        window in 1usize..45,
        seed: u64,
        entries in proptest::collection::vec(0u8..2, 40 * 40),
    ) {
        fn check<F: BinaryField>(n: usize, window: usize, seed: u64, entries: &[u8]) {
            let state = &mut { seed };
            let b = random_column::<F>(state, n);
            let permuted = permuted_triangular::<F>(n, state).concat();
            check_window::<F>(&permuted, &b, n, window);
            let sparse: Vec<u8> = entries
                .chunks_exact(n)
                .take(n)
                .flat_map(|col| field::pack::<F>(col).to_vec())
                .collect();
            check_window::<F>(&sparse, &b, n, window);
        }
        check::<Gf256>(n, window, seed, &entries);
        check::<Gf16>(n, window, seed, &entries);
    }

    #[test]
    fn window_reaches_its_width(
        (n, i, distance) in (2usize..70)
            .prop_flat_map(|n| (Just(n), 0..n - 1))
            .prop_flat_map(|(n, i)| (Just(n), Just(i), 1..n - i)),
        seed: u64,
    ) {
        check_distance::<Gf256>(n, i, distance, seed);
        check_distance::<Gf16>(n, i, distance, seed);
    }

    /// With the window of signing, no uniform matrix is rejected wrongly.
    #[test]
    fn signing_window_solves_random_systems(
        n in proptest::sample::select(vec![45usize, 64, 72, 96]),
        seed: u64,
    ) {
        fn check<F: BinaryField>(n: usize, seed: u64) {
            let state = &mut { seed };
            let a: Vec<u8> = (0..n).flat_map(|_| random_column::<F>(state, n)).collect();
            let b = random_column::<F>(state, n);
            let window = 64 / F::BITS;
            assert_eq!(solve::<F>(&a, &b, n, window), solve::<F>(&a, &b, n, n));
            check_window::<F>(&a, &b, n, window);
        }
        check::<Gf256>(n, seed);
        check::<Gf16>(n, seed);
    }

    /// The SIMD kernel, where there is one, agrees with the portable code.
    #[test]
    fn add_selected_kernels_agree(
        blocks in 1usize..9,
        selected in proptest::collection::vec(any::<bool>(), 0..20),
        seed: u64,
    ) {
        let len = blocks * BLOCK;
        let state = &mut { seed };
        let acc = random_column::<Gf256>(state, len);
        let rows: Vec<u8> = (0..selected.len()).flat_map(|_| random_column::<Gf256>(state, len)).collect();
        let masks: Vec<u8> = selected.iter().map(|&s| if s { 0xff } else { 0 }).collect();
        let mut want = acc.clone();
        add_selected(&mut want, &rows, &masks, 0);
        let mut got = acc.clone();
        if !field::add_selected(&mut got, &rows, &masks) {
            got = want.clone();
        }
        prop_assert_eq!(got, want);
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
        let together = solve_many::<Gf256>(&a, &bs, N, 3, N);
        for (i, b) in bs.as_chunks::<N>().0.iter().enumerate() {
            let alone = solve::<Gf256>(&a, b, N, N);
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
