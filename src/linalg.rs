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

/// Bytes of the buffer that [`solve`] works in, for `rhs` right-hand sides of
/// order `n`.
pub(crate) const fn system_len<F: BinaryField>(n: usize, rhs: usize) -> usize {
    (n + rhs) * padded_len::<F>(n)
}

/// Solves `A x = b` for a square `A` of order `n` and several right-hand sides
/// with a single elimination.
///
/// `system` is [`system_len`] bytes long and starts with the packed columns of
/// `A`, then of the right-hand sides. It is overwritten.
///
/// Returns the concatenated unpacked solutions, or `None` if a pivot is zero
/// and none of the next `window` columns, at least one, fixes it. With at most
/// `window` later columns left, `A` is then singular; with more, it may be
/// invertible.
///
/// When the elimination reaches a row of a uniform matrix over GF(q), its
/// remaining entries are still uniform, so the pivot and a window of later
/// columns are all zero with probability `q^-(window + 1)`. An invertible
/// matrix is thus rejected with a probability below
/// `(n - 1 - window) q^-(window + 1)`. Structured matrices need the full
/// width, `window >= n - 1`, which rejects none.
// Inlined for the constant lengths of signing, whose copies need no calls.
#[inline]
pub(crate) fn solve<F: BinaryField>(
    system: &mut [u8],
    n: usize,
    window: usize,
) -> Option<SecretBytes> {
    pad_columns(system, field::packed_len::<F>(n), padded_len::<F>(n));
    solve_padded::<F>(system, n, window)
}

/// [`solve`] for columns that are already padded.
fn solve_padded<F: BinaryField>(system: &mut [u8], n: usize, window: usize) -> Option<SecretBytes> {
    let window = window.clamp(1, n);
    let col_len = padded_len::<F>(n);
    let mut mixed = SecretBytes::zeros(n * window);
    if !eliminate::<F>(system, &mut mixed, n, col_len, window) {
        return None;
    }
    let (a_cols, b_cols) = system.split_at_mut(n * col_len);
    Some(back_substitute::<F>(
        a_cols, b_cols, &mixed, n, col_len, window,
    ))
}

/// Bytes in a packed vector of `len` elements, rounded up to whole blocks.
const fn padded_len<F: BinaryField>(len: usize) -> usize {
    field::packed_len::<F>(len).next_multiple_of(BLOCK)
}

/// Moves the columns of `len` bytes at the start of `cols` to multiples of
/// `col_len`. The padding is never read, so it keeps what was there.
#[inline]
fn pad_columns(cols: &mut [u8], len: usize, col_len: usize) {
    if len < col_len {
        // From the last, so that no column is overwritten before it moves.
        for i in (1..cols.len() / col_len).rev() {
            cols.copy_within(i * len..(i + 1) * len, i * col_len);
        }
    }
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
/// columns `j`. Only the next `window` columns are candidates, and all are read
/// whatever the pivot. Row `i` of `mixed` records those added as `0xff` masks,
/// for [`back_substitute`] to undo.
///
/// Returns whether every pivot was fixed; if not, the columns are meaningless.
fn eliminate<F: BinaryField>(
    cols: &mut [u8],
    mixed: &mut [u8],
    n: usize,
    col_len: usize,
    window: usize,
) -> bool {
    let mut singular = 0;
    let mut scaled = SecretBytes::zeros(col_len);
    let mut row = SecretBytes::zeros(cols.len() / col_len);
    for (i, masks) in mixed.chunks_exact_mut(window).enumerate() {
        // Rows of earlier blocks are not updated.
        let start = i * F::BITS / 8 / BLOCK * BLOCK;
        let (head, later) = cols.split_at_mut((i + 1) * col_len);
        let pivot_col = &mut head[i * col_len..];

        let row = &mut row[i + 1..];
        for (x, col) in row.iter_mut().zip(later.chunks_exact(col_len)) {
            *x = field::get::<F>(col, i);
        }
        // Columns of `B` are never mixed in, so near the end the window holds
        // only the columns of `A` that are left.
        let masks = &mut masks[..window.min(n - 1 - i)];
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
    window: usize,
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
        for (i, masks) in mixed.chunks_exact(window).enumerate().rev() {
            let (head, later) = x.split_at_mut(i + 1);
            for (x, mask) in later.iter_mut().zip(masks) {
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
