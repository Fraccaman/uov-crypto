//! Linear algebra.

#[cfg(test)]
mod tests;

use core::hint::black_box;

use crate::{
    field::{self, BinaryField},
    secret::SecretBytes,
};

/// Column alignment in bytes. Columns are padded to it and updated from a
/// multiple of it, which avoids scalar tails.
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
    let col_len = padded_len::<F>(n);
    let mut cols = augment(a_cols, b_cols, n, rhs, col_len);
    let mut mixed = SecretBytes::zeros(n * n);
    if !eliminate::<F>(&mut cols, &mut mixed, n, col_len) {
        return None;
    }
    let (a_cols, b_cols) = cols.split_at_mut(n * col_len);
    Some(back_substitute::<F>(a_cols, b_cols, &mixed, n, col_len))
}

/// Bytes in a packed vector of `len` elements, rounded up to whole blocks.
fn padded_len<F: BinaryField>(len: usize) -> usize {
    field::packed_len::<F>(len).next_multiple_of(BLOCK)
}

/// Builds the augmented matrix `[A | B]` as packed columns of `col_len` bytes.
fn augment(a_cols: &[u8], b_cols: &[u8], n: usize, rhs: usize, col_len: usize) -> SecretBytes {
    let mut cols = SecretBytes::zeros((n + rhs) * col_len);
    let (a_out, b_out) = cols.split_at_mut(n * col_len);
    for (src, out, count) in [(a_cols, a_out, n), (b_cols, b_out, rhs)] {
        let len = src.len() / count;
        for (src, out) in src.chunks_exact(len).zip(out.chunks_exact_mut(col_len)) {
            out[..len].copy_from_slice(src);
        }
    }
    cols
}

/// Applies to `[A | B]` the row operations that reduce `A` to the identity,
/// block of rows by block of rows, working on columns.
///
/// Pivot `i` scales row `i` and clears column `i` in the other rows of its
/// block and in all rows below: every later column `j` gains `a_ij` times the
/// pivot column, with `a_ii` replaced by `a_ii + 1` and the whole scaled by
/// `1 / a_ii`. Rows above the block keep their entries, so that `A` becomes
/// block upper triangular with identity blocks on the diagonal.
///
/// A zero pivot is fixed by adding every later column up to the first with a
/// nonzero entry in row `i`, which substitutes `x_j = y_j + y_i` for those
/// columns `j`. Row `i` of `mixed` records them as `0xff` masks, for
/// [`back_substitute`] to undo.
///
/// Returns whether `A` is invertible; if not, the columns are meaningless.
fn eliminate<F: BinaryField>(cols: &mut [u8], mixed: &mut [u8], n: usize, col_len: usize) -> bool {
    let mut singular = 0;
    let mut scaled = SecretBytes::zeros(col_len);
    let mut row = SecretBytes::zeros(cols.len() / col_len);
    for (i, masks) in mixed.chunks_exact_mut(n).enumerate() {
        // Rows of earlier blocks are not updated.
        let start = i * F::BITS / 8 / BLOCK * BLOCK;
        let (head, later) = cols.split_at_mut((i + 1) * col_len);
        let pivot_col = &mut head[i * col_len..];

        let row = &mut row[i + 1..];
        for (x, col) in row.iter_mut().zip(later.chunks_exact(col_len)) {
            *x = field::get::<F>(col, i);
        }
        // Columns of `B` are never mixed in, so `A` is singular if no column
        // of `A` helps.
        let masks = &mut masks[i + 1..];
        let mut seen = field::get::<F>(pivot_col, i);
        for (mask, &x) in masks.iter_mut().zip(&*row) {
            *mask = seen;
            seen |= x;
        }
        zero_masks(masks);
        singular |= zero_mask(seen);

        // Inverting from the row alone does not wait for the columns.
        let pivot = masks
            .iter()
            .zip(&*row)
            .fold(field::get::<F>(pivot_col, i), |p, (mask, x)| p ^ (mask & x));
        let inverse = F::inv(pivot);
        if !field::add_selected(pivot_col, later, masks) {
            add_selected(pivot_col, later, masks, 0);
        }

        field::add_at::<F>(pivot_col, i, 1);
        let scaled = &mut scaled[start..];
        scaled.fill(0);
        F::mul_add(scaled, &pivot_col[start..], inverse);
        F::mul_add_each(&mut later[start..], col_len, scaled, row);
    }
    singular == 0
}

/// Solves the systems reduced by [`eliminate`], block by block from the last.
///
/// Returns the concatenated unpacked solutions.
fn back_substitute<F: BinaryField>(
    a_cols: &[u8],
    b_cols: &mut [u8],
    mixed: &[u8],
    n: usize,
    col_len: usize,
) -> SecretBytes {
    let per_block = BLOCK * 8 / F::BITS;
    let mut solutions = SecretBytes::zeros(n * (b_cols.len() / col_len));
    for (x, rest) in solutions
        .chunks_exact_mut(n)
        .zip(b_cols.chunks_exact_mut(col_len))
    {
        for (block, cols) in a_cols.chunks(per_block * col_len).enumerate().rev() {
            let first = block * per_block;
            let x = &mut x[first..];
            let count = x.len().min(per_block);
            for (k, x) in x[..count].iter_mut().enumerate() {
                *x = field::get::<F>(rest, first + k);
            }
            // Rows of this block and below are already read.
            if block > 0 {
                F::mul_add_many(rest, cols, &x[..count]);
            }
        }
        // The last substitution made is the first undone.
        for (i, masks) in mixed.chunks_exact(n).enumerate().rev() {
            let (head, later) = x.split_at_mut(i + 1);
            for (x, mask) in later.iter_mut().zip(&masks[i + 1..]) {
                *x ^= head[i] & mask;
            }
        }
    }
    solutions
}

/// `0xff` if `x` is zero, else 0.
#[inline(always)]
fn zero_mask(x: u8) -> u8 {
    black_box((u16::from(x).wrapping_sub(1) >> 8) as u8)
}

/// [`zero_mask`] of each byte.
fn zero_masks(xs: &mut [u8]) {
    // Vectorizable, unlike `zero_mask`, with the masks hidden as a whole.
    for x in black_box(&mut *xs) {
        *x = ((!*x & x.wrapping_sub(1)) as i8 >> 7) as u8;
    }
    black_box(xs);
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

    #[kani::proof]
    fn zero_masks_flag_zeros() {
        let before: [u8; 2] = kani::any();
        let mut after = before;
        zero_masks(&mut after);
        for (x, mask) in before.iter().zip(after) {
            assert_eq!(mask, if *x == 0 { 0xff } else { 0 });
        }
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
