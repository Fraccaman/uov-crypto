//! The multivariate quadratic map and its trapdoor.
//!
//! A system of `M` quadratic forms is one matrix whose entries are packed
//! vectors of `M` elements, one per form ("m-vectors"). `P1` is upper
//! triangular and stored by rows without the zeros. `P2` and `S` are `V x M`
//! and stored by rows; `O` is `V x M`. Hot loops multiply long contiguous runs
//! by one scalar.
//!
//! Throughout, `mb` is `P::M_BYTES`, the length of an m-vector.

mod derive;
mod public;
#[cfg(test)]
mod tests;
mod trapdoor;

pub(crate) use self::{
    derive::{derive_p3, derive_s, derive_s_and_p3, p2_column_dot, recover_p2_and_p3, s_column},
    public::evaluate_public,
    trapdoor::{dot, unpack_o, vinegar_p1, vinegar_p1_vinegar, vinegar_s, vinegar_s_implicit},
};

/// Rows of an upper-triangular matrix of m-vectors.
fn triangle_rows(mut data: &[u8], order: usize, m_bytes: usize) -> impl Iterator<Item = &[u8]> {
    (0..order).map(move |i| {
        let (row, rest) = data.split_at((order - i) * m_bytes);
        data = rest;
        row
    })
}
