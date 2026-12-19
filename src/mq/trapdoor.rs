//! The secret linear system solved by signing.

use super::triangle_rows;
use crate::{
    field::{self, BinaryField},
    linalg,
    params::{Layout, Params, Sizes},
    secret::SecretBytes,
};

/// Unpacks `O` from packed columns to rows.
pub(crate) fn unpack_o<P: Params>(o: &[u8]) -> SecretBytes {
    let mut rows = SecretBytes::zeros(P::V * P::M);
    for (i, col) in o.chunks_exact(P::V_BYTES).enumerate() {
        for j in 0..P::V {
            rows[j * P::M + i] = field::get::<P::Field>(col, j);
        }
    }
    rows
}

/// Computes `v^T * P1` as `V` m-vectors, for an unpacked `v`.
pub(crate) fn vinegar_p1<P: Params>(p1: &[u8], v: &[u8]) -> SecretBytes {
    let mb = P::M_BYTES;
    let mut out = SecretBytes::zeros(P::V * mb);
    for (j, (row, &vj)) in triangle_rows(p1, P::V, mb).zip(v).enumerate() {
        P::Field::mul_add(&mut out[j * mb..], row, vj);
    }
    out
}

/// Computes the m-vector `v^T * P1 * v` for an unpacked `v`.
pub(crate) fn vinegar_p1_vinegar<P: Params>(p1: &[u8], v: &[u8]) -> SecretBytes {
    let mut out = SecretBytes::zeros(P::M_BYTES);
    P::Field::mul_add_quadratic_form(&mut out, p1, v);
    out
}

/// Computes `v^T * S` as `M` packed columns, followed by zeros: the room that
/// [`linalg::solve`] needs.
pub(crate) fn vinegar_s<P: Params>(s: &[u8], v: &[u8]) -> SecretBytes {
    let mut out = SecretBytes::zeros(linalg::system_len::<P::Field>(P::M, 1));
    P::Field::mul_add_many(&mut out[..P::M * P::M_BYTES], s, v);
    out
}

/// Computes [`vinegar_s`] from `v^T * P1` without `S`, which is far cheaper for
/// a single signature.
pub(crate) fn vinegar_s_implicit<P: Params>(
    p1: &[u8],
    p2: &[u8],
    o: &[u8],
    v: &[u8],
    v_p1: &[u8],
) -> SecretBytes {
    let mb = P::M_BYTES;
    // v^T * (P1 + P1^T)
    let mut product = SecretBytes::copy_of(v_p1);
    P::Field::mul_add_triangle(&mut product, p1, v);

    let mut out = vinegar_s::<P>(p2, v);
    let mut o_col = SecretBytes::zeros(P::V);
    for (i, out) in out.chunks_exact_mut(mb).take(P::M).enumerate() {
        for (x, o_row) in o_col.iter_mut().zip(o.chunks_exact(P::M)) {
            *x = o_row[i];
        }
        P::Field::mul_add_many(out, &product, &o_col);
    }
    out
}

/// Inner product of a vector of m-vectors with `v`.
pub(crate) fn dot<P: Params>(m_vectors: &[u8], v: &[u8]) -> SecretBytes {
    let mut out = SecretBytes::zeros(P::M_BYTES);
    P::Field::mul_add_many(&mut out, m_vectors, v);
    out
}
