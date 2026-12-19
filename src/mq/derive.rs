//! Derivation of key material from the oil space and the public seed.

use alloc::{vec, vec::Vec};

use super::{triangle_rows, unpack_o};
use crate::{
    field::{self, BinaryField},
    parallel::for_each_chunk,
    params::{Layout, Params, Sizes},
    secret::SecretBytes,
};

/// Multiplied bytes above which a matrix product is split between threads.
/// Smaller ones, as for [`UovIp`](crate::UovIp) and [`UovIs`](crate::UovIs),
/// can get slower.
const PARALLEL_THRESHOLD: usize = 1 << 24;

/// Columns of `O` that a task of a matrix product multiplies by. Few enough for
/// their results to stay in cache.
const COLUMNS: usize = 8;

/// Bytes from one column of a product to the next, for columns of `len` bytes.
///
/// Padding aligns all columns alike, so that the kernels can align stores.
const fn padded(len: usize) -> usize {
    len.next_multiple_of(16)
}

/// The elements of a row of `O` in the columns of a task.
fn task_columns(o_row: &[u8], task: usize) -> &[u8] {
    let columns = &o_row[task * COLUMNS..];
    &columns[..columns.len().min(COLUMNS)]
}

/// Whether to split matrix products, which each multiply about `P1` by `M`
/// scalars.
const fn parallel<P: Params>() -> bool {
    P::P1_LEN * P::M >= PARALLEL_THRESHOLD
}

/// Derives `S = (P1 + P1^T) * O + P2` from the packed `o`.
pub(crate) fn derive_s<P: Params>(p1: &[u8], p2: Vec<u8>, o: &[u8]) -> SecretBytes {
    let o = unpack_o::<P>(o);
    let mut s = SecretBytes::from_vec(p2);
    add_p1_o::<P>(&mut s, p1, &o);
    add_p1t_o::<P>(&mut s, p1, &o);
    s
}

/// Derives `P3` from the packed `o`.
pub(crate) fn derive_p3<P: Params>(p1: &[u8], p2: Vec<u8>, o: &[u8]) -> Vec<u8> {
    let o = unpack_o::<P>(o);
    // Unlike P2, P1 * O + P2 reveals O.
    let mut f = SecretBytes::from_vec(p2);
    add_p1_o::<P>(&mut f, p1, &o);
    p3::<P>(&f, &o)
}

/// Computes both [`derive_s`] and [`derive_p3`], sharing their common work.
pub(crate) fn derive_s_and_p3<P: Params>(
    p1: &[u8],
    p2: Vec<u8>,
    o: &[u8],
) -> (SecretBytes, Vec<u8>) {
    let o = unpack_o::<P>(o);
    let mut s = SecretBytes::from_vec(p2);
    add_p1_o::<P>(&mut s, p1, &o);
    let p3 = p3::<P>(&s, &o);
    add_p1t_o::<P>(&mut s, p1, &o);
    (s, p3)
}

/// Recovers `P2` and `P3` from `S` and the packed `o`, inverting [`derive_s`].
pub(crate) fn recover_p2_and_p3<P: Params>(
    p1: &[u8],
    s: &[u8],
    o: &[u8],
) -> (SecretBytes, Vec<u8>) {
    let o = unpack_o::<P>(o);
    // Subtraction is addition in characteristic 2, so this is P1 * O + P2.
    let mut f = SecretBytes::copy_of(s);
    add_p1t_o::<P>(&mut f, p1, &o);
    let p3 = p3::<P>(&f, &o);
    add_p1_o::<P>(&mut f, p1, &o);
    (f, p3)
}

/// Adds to the row `out` of `M` m-vectors the products of the m-vectors in `a`
/// with as many rows of `O`.
///
/// One function for all products, compiled for the constant lengths of `P`.
#[inline(never)]
fn add_products<P: Params>(out: &mut [u8], a: &[u8], o_rows: &[u8]) {
    assert_eq!(out.len(), P::M * P::M_BYTES);
    field::mul_add_matrix::<P::Field>(out, P::M_BYTES, a, o_rows);
}

/// Turns `P2` into `P1 * O + P2` or back, for an `o` unpacked by rows.
fn add_p1_o<P: Params>(p2: &mut [u8], p1: &[u8], o: &[u8]) {
    let mb = P::M_BYTES;
    if field::sums_matrices::<P::Field>(mb) {
        for_each_chunk(p2, P::M * mb, parallel::<P>(), |j, out| {
            let row = &p1[p1_index::<P>(j, j) * mb..][..(P::V - j) * mb];
            add_products::<P>(out, row, &o[j * P::M..]);
        });
        return;
    }

    // P1 by columns, with entry (j, k) at k(k+1)/2 + j.
    let mut p1_cols = vec![0u8; P::P1_LEN];
    for (j, row) in triangle_rows(p1, P::V, mb).enumerate() {
        for (k, x) in (j..).zip(row.chunks_exact(mb)) {
            p1_cols[(k * (k + 1) / 2 + j) * mb..][..mb].copy_from_slice(x);
        }
    }

    let stride = padded(P::V * mb);
    let mut product = SecretBytes::zeros(P::M * stride);
    for_each_chunk(
        &mut product,
        COLUMNS * stride,
        parallel::<P>(),
        |task, out| {
            for (k, o_row) in o.chunks_exact(P::M).enumerate() {
                let col = &p1_cols[k * (k + 1) / 2 * mb..][..(k + 1) * mb];
                P::Field::mul_add_each(out, stride, col, task_columns(o_row, task));
            }
        },
    );
    add_transposed::<P>(p2, &product);
}

/// The position of entry `(j, k)` in `P1`, for `j <= k`.
const fn p1_index<P: Params>(j: usize, k: usize) -> usize {
    j * (2 * P::V - j - 1) / 2 + k
}

/// Turns `P1 * O + P2` into `S = (P1 + P1^T) * O + P2` or back.
fn add_p1t_o<P: Params>(f: &mut [u8], p1: &[u8], o: &[u8]) {
    let mb = P::M_BYTES;
    if field::sums_matrices::<P::Field>(mb) {
        for_each_chunk(f, P::M * mb, parallel::<P>(), |k, out| {
            let mut col = Vec::with_capacity((k + 1) * mb);
            for j in 0..=k {
                col.extend_from_slice(&p1[p1_index::<P>(j, k) * mb..][..mb]);
            }
            add_products::<P>(out, &col, &o[..(k + 1) * P::M]);
        });
        return;
    }

    let stride = padded(P::V * mb);
    let mut product = SecretBytes::zeros(P::M * stride);
    for_each_chunk(
        &mut product,
        COLUMNS * stride,
        parallel::<P>(),
        |task, out| {
            for (j, (row, o_row)) in triangle_rows(p1, P::V, mb)
                .zip(o.chunks_exact(P::M))
                .enumerate()
            {
                P::Field::mul_add_each(&mut out[j * mb..], stride, row, task_columns(o_row, task));
            }
        },
    );
    add_transposed::<P>(f, &product);
}

/// Adds the transpose of `src` (`M x V`, with [`padded`] rows) to `dst` (`V x M`).
fn add_transposed<P: Params>(dst: &mut [u8], src: &[u8]) {
    let mb = P::M_BYTES;
    let stride = padded(P::V * mb);
    for_each_chunk(dst, P::M * mb, parallel::<P>(), |j, dst_row| {
        for (i, x) in dst_row.chunks_exact_mut(mb).enumerate() {
            field::add(x, &src[i * stride + j * mb..][..mb]);
        }
    });
}

/// Computes `P3 = Upper(O^T * F)` from `F = P1 * O + P2`.
fn p3<P: Params>(f: &[u8], o: &[u8]) -> Vec<u8> {
    let mb = P::M_BYTES;
    let row_len = P::M * mb;
    let stride = padded(row_len);
    // O^T * F or its transpose, which give the same P3.
    let mut square = SecretBytes::zeros(P::M * stride);
    if field::sums_matrices::<P::Field>(mb) {
        for_each_chunk(&mut square, stride, parallel::<P>(), |b, out| {
            let mut col = SecretBytes::zeros(P::V * mb);
            for (x, f_row) in col.chunks_exact_mut(mb).zip(f.chunks_exact(row_len)) {
                x.copy_from_slice(&f_row[b * mb..][..mb]);
            }
            add_products::<P>(&mut out[..row_len], &col, o);
        });
    } else {
        for_each_chunk(
            &mut square,
            COLUMNS * stride,
            parallel::<P>(),
            |task, rows| {
                for (f_row, o_row) in f.chunks_exact(row_len).zip(o.chunks_exact(P::M)) {
                    P::Field::mul_add_each(rows, stride, f_row, task_columns(o_row, task));
                }
            },
        );
    }

    let mut p3 = Vec::with_capacity(P::P3_LEN);
    for a in 0..P::M {
        for b in a..P::M {
            let start = p3.len();
            p3.extend_from_slice(&square[a * stride + b * mb..][..mb]);
            if a != b {
                field::add(&mut p3[start..], &square[b * stride + a * mb..][..mb]);
            }
        }
    }
    p3
}

/// Computes column `i` of `S = (P1 + P1^T) O + P2` (`L_i` in the paper) from
/// the unpacked column `i` of `O`.
///
/// The diagonal of `P1 + P1^T` is zero in characteristic 2.
pub(crate) fn s_column<P: Params>(p1: &[u8], p2: &[u8], i: usize, o_col: &[u8]) -> SecretBytes {
    let mb = P::M_BYTES;
    let mut out = SecretBytes::zeros(P::V * mb);
    for (j, row) in triangle_rows(p1, P::V, mb).enumerate() {
        // Entry (j, k) of P1 contributes to rows j and k.
        let (out_j, out_later) = out[j * mb..].split_at_mut(mb);
        P::Field::mul_add_many(out_j, &row[mb..], &o_col[j + 1..]);
        P::Field::mul_add(out_later, &row[mb..], o_col[j]);
    }
    for j in 0..P::V {
        field::add(&mut out[j * mb..][..mb], &p2[(j * P::M + i) * mb..][..mb]);
    }
    out
}

/// Computes the m-vector `o_col^T * P2 * e_col` for an unpacked `o_col`.
pub(crate) fn p2_column_dot<P: Params>(p2: &[u8], col: usize, o_col: &[u8]) -> SecretBytes {
    let mb = P::M_BYTES;
    let mut out = SecretBytes::zeros(mb);
    for (j, &x) in o_col.iter().enumerate() {
        P::Field::mul_add(&mut out, &p2[(j * P::M + col) * mb..][..mb], x);
    }
    out
}
