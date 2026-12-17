//! Linear algebra.

#[cfg(test)]
mod tests;
mod transpose;

use core::hint::black_box;

use self::transpose::transpose;
use crate::{
    field::{self, BinaryField},
    secret::SecretBytes,
};

/// Row alignment in bytes. Rows are padded to it and processed from a multiple
/// of it, which avoids scalar tails.
const BLOCK: usize = 16;

/// Solves `A x = b` for a square `A` of order `n`, given as packed columns.
///
/// Returns the unpacked solution, or `None` if `A` is singular.
pub(crate) fn solve<F: BinaryField>(a_cols: &[u8], b: &[u8], n: usize) -> Option<SecretBytes> {
    solve_many::<F>(a_cols, b, n, 1)
}

/// Solves `A x = b` for `rhs` right-hand sides, given as packed columns, with
/// a single elimination.
///
/// Returns the concatenated unpacked solutions, or `None` if `A` is singular.
pub(crate) fn solve_many<F: BinaryField>(
    a_cols: &[u8],
    b_cols: &[u8],
    n: usize,
    rhs: usize,
) -> Option<SecretBytes> {
    let row_len = padded_len::<F>(n + rhs);
    let mut rows = augment::<F>(a_cols, b_cols, n, rhs, row_len);
    if !eliminate::<F>(&mut rows, n, row_len) {
        return None;
    }
    Some(back_substitute::<F>(&rows, n, rhs, row_len))
}

/// Bytes in a packed vector of `len` elements, rounded up to whole blocks.
fn padded_len<F: BinaryField>(len: usize) -> usize {
    field::packed_len::<F>(len).next_multiple_of(BLOCK)
}

/// Builds the augmented matrix `[A | B]` as packed rows.
fn augment<F: BinaryField>(
    a_cols: &[u8],
    b_cols: &[u8],
    n: usize,
    rhs: usize,
    row_len: usize,
) -> SecretBytes {
    let b_len = b_cols.len() / rhs;
    let mut rows = SecretBytes::zeros(n * row_len);
    transpose::<F>(a_cols, a_cols.len() / n, n, n, &mut rows, row_len);
    for (c, col) in b_cols.chunks_exact(b_len).enumerate() {
        for (r, row) in rows.chunks_exact_mut(row_len).enumerate() {
            field::add_at::<F>(row, n + c, field::get::<F>(col, r));
        }
    }
    rows
}

/// Brings `[A | B]` to row echelon form with a unit diagonal.
///
/// Returns whether `A` is invertible; if not, the rows are meaningless.
fn eliminate<F: BinaryField>(rows: &mut [u8], n: usize, row_len: usize) -> bool {
    let mut singular = 0;
    let mut unscaled = SecretBytes::zeros(row_len);
    let mut masks = SecretBytes::zeros(n);
    for i in 0..n {
        // Columns left of the pivot are already zero.
        let start = i * F::BITS / 8 / BLOCK * BLOCK;
        let (head, below) = rows.split_at_mut((i + 1) * row_len);
        let pivot_row = &mut head[i * row_len..];

        // Add rows to the pivot row until its pivot is nonzero. Selecting them
        // from the pivot column alone makes the additions independent.
        let masks = &mut masks[..n - i - 1];
        let mut seen = field::get::<F>(pivot_row, i);
        for (mask, row) in masks.iter_mut().zip(below.chunks_exact(row_len)) {
            *mask = zero_mask(seen);
            seen |= field::get::<F>(row, i);
        }
        singular |= zero_mask(seen);
        add_selected(pivot_row, below, masks, start);
        let pivot = field::get::<F>(pivot_row, i);

        // Scale the pivot to one: row += (pivot^-1 - 1) * row.
        unscaled[start..].copy_from_slice(&pivot_row[start..]);
        F::mul_add(
            &mut pivot_row[start..],
            &unscaled[start..],
            F::inv(pivot) ^ 1,
        );

        for row in below.chunks_exact_mut(row_len) {
            let factor = field::get::<F>(row, i);
            F::mul_add(&mut row[start..], &pivot_row[start..], factor);
        }
    }
    singular == 0
}

/// Solves the systems reduced by [`eliminate`], column by column.
///
/// Returns the concatenated unpacked solutions.
fn back_substitute<F: BinaryField>(
    rows: &[u8],
    n: usize,
    rhs: usize,
    row_len: usize,
) -> SecretBytes {
    // Unit diagonal entries are included, but only affect unknowns already
    // read.
    let col_len = padded_len::<F>(n);
    let mut upper = SecretBytes::zeros(n * col_len);
    transpose::<F>(rows, row_len, n, n, &mut upper, col_len);

    let mut solutions = SecretBytes::zeros(n * rhs);
    let mut rest = SecretBytes::zeros(col_len);
    for (c, x) in solutions.chunks_exact_mut(n).enumerate() {
        rest.fill(0);
        for (r, row) in rows.chunks_exact(row_len).enumerate() {
            field::add_at::<F>(&mut rest, r, field::get::<F>(row, n + c));
        }
        for (j, col) in upper.chunks_exact(col_len).enumerate().rev() {
            x[j] = field::get::<F>(&rest, j);
            F::mul_add(&mut rest, col, x[j]);
        }
    }
    solutions
}

/// `0xff` if `x` is zero, else 0.
#[inline(always)]
fn zero_mask(x: u8) -> u8 {
    black_box((u16::from(x).wrapping_sub(1) >> 8) as u8)
}

/// Adds the `rows` whose mask is `0xff`, rather than 0, to `acc`, from the
/// block boundary `start` on.
fn add_selected(acc: &mut [u8], rows: &[u8], masks: &[u8], start: usize) {
    /// Blocks summed in registers at a time.
    const GROUP: usize = 3;

    let row_len = acc.len();
    let mut at = start;
    while at + GROUP * BLOCK <= row_len {
        add_selected_blocks::<GROUP>(&mut acc[at..], rows, row_len, masks, at);
        at += GROUP * BLOCK;
    }
    while at < row_len {
        add_selected_blocks::<1>(&mut acc[at..], rows, row_len, masks, at);
        at += BLOCK;
    }
}

/// [`add_selected`] for the `N` blocks at byte `at` of `rows` and at the start
/// of `acc`.
#[inline(always)]
fn add_selected_blocks<const N: usize>(
    acc: &mut [u8],
    rows: &[u8],
    row_len: usize,
    masks: &[u8],
    at: usize,
) {
    let mut sums = [0u128; N];
    for (row, &mask) in rows.chunks_exact(row_len).zip(masks) {
        let mask = u128::from_ne_bytes([mask; BLOCK]);
        let (blocks, _) = row[at..][..N * BLOCK].as_chunks();
        for (sum, &x) in sums.iter_mut().zip(blocks) {
            *sum ^= u128::from_ne_bytes(x) & mask;
        }
    }
    let (acc, _) = acc.as_chunks_mut();
    for (r, sum) in acc.iter_mut().zip(sums) {
        *r = (u128::from_ne_bytes(*r) ^ sum).to_ne_bytes();
    }
}

#[cfg(kani)]
mod proofs {
    use super::*;

    /// Checks rows of four blocks from byte `START` on.
    fn check_add_selected<const START: usize>() {
        const LEN: usize = 4 * BLOCK;
        const ROWS: usize = 2;

        let before: [u8; LEN] = kani::any();
        let rows: [[u8; LEN]; ROWS] = kani::any();
        let selected: [bool; ROWS] = kani::any();

        let mut after = before;
        let masks = selected.map(|s| if s { 0xff } else { 0 });
        add_selected(&mut after, rows.as_flattened(), &masks, START);

        let i: usize = kani::any();
        kani::assume(i < LEN);
        let mut want = before[i];
        for (row, selected) in rows.iter().zip(selected) {
            if i >= START && selected {
                want ^= row[i];
            }
        }
        assert_eq!(after[i], want);
    }

    /// One group of blocks, then a single block.
    #[kani::proof]
    #[kani::unwind(17)]
    fn add_selected_adds_masked_rows() {
        check_add_selected::<0>();
    }

    /// Single blocks only.
    #[kani::proof]
    #[kani::unwind(17)]
    fn add_selected_keeps_bytes_before_start() {
        check_add_selected::<{ 2 * BLOCK }>();
    }
}
