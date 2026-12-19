//! Evaluation of the public map.

use alloc::{vec, vec::Vec};

use super::triangle_rows;
use crate::{
    field::{self, BinaryField},
    params::{Layout, Params, Sizes},
};

/// Adds each coefficient to the bucket of its monomial's value, `si * sj`.
///
/// Each coefficient then costs one XOR, and each bucket one multiplication.
///
/// Only for public inputs.
fn add_monomials<P: Params>(buckets: &mut [u8], coefficients: &[u8], si: u8, sj: &[u8]) {
    if si == 0 {
        return;
    }
    // Unpacked vectors are valid packed ones, with zeros in between.
    let mut values = [0u8; 64];
    // Constant lengths let the compiler unroll the XOR, which dominates
    // verification.
    for (sj, coefficients) in sj.chunks(64).zip(coefficients.chunks(64 * P::M_BYTES)) {
        let values = &mut values[..sj.len()];
        values.fill(0);
        P::Field::mul_add(values, sj, si);
        for (&value, x) in values.iter().zip(coefficients.chunks_exact(P::M_BYTES)) {
            let bucket = &mut buckets[usize::from(value) * P::M_BYTES..][..P::M_BYTES];
            field::add(bucket, x);
        }
    }
}

/// Evaluates the public map at the unpacked `s`.
///
/// Only for public inputs.
pub(crate) fn evaluate_public<P: Params>(pk: &[u8], s: &[u8]) -> Vec<u8> {
    let mb = P::M_BYTES;
    let (p1, rest) = pk.split_at(P::P1_LEN);
    let (p2, p3) = rest.split_at(P::P2_LEN);
    let (sv, so) = s.split_at(P::V);

    // Products keep sums in registers, while buckets cost a scattered store per
    // coefficient. With table lookups, products still lose for long m-vectors.
    // The bound is empirical, between the 1.3 MB of `UovIII`, where products
    // are 6% faster, and the 3.2 MB of `UovV`, where they are 11% slower, on an
    // Apple M3 Max. Carry-less products win for all: for `UovV` on the same
    // machine, by 24%, or 40% with `asm`. Measure again if multiplication
    // changes. GFNI on x86 keeps this rule only because no CPU with it was at
    // hand: its products are likely to win, as carry-less ones do.
    if !field::CARRY_LESS && P::EXPANDED_VERIFYING_KEY_LEN > 2 << 20 {
        return evaluate_in_buckets::<P>(p1, p2, p3, sv, so, mb);
    }

    // The products of the matrix with `s`.
    let mut products = vec![0u8; P::N * mb];
    let p1_rows = triangle_rows(p1, P::V, mb);
    let p2_rows = p2.chunks_exact(P::M * mb);
    let p3_rows = triangle_rows(p3, P::M, mb);
    if P::Field::mul_add_rows(&mut products[..P::V * mb], mb, p1_rows, sv)
        && P::Field::mul_add_rows(&mut products, mb, p2_rows.chain(p3_rows), so)
    {
        let mut out = vec![0u8; mb];
        P::Field::mul_add_many(&mut out, &products, s);
        return out;
    }
    evaluate_in_buckets::<P>(p1, p2, p3, sv, so, mb)
}

/// Evaluates the public map by sorting coefficients into buckets.
fn evaluate_in_buckets<P: Params>(
    p1: &[u8],
    p2: &[u8],
    p3: &[u8],
    sv: &[u8],
    so: &[u8],
    mb: usize,
) -> Vec<u8> {
    let mut buckets = vec![0u8; mb << P::Field::BITS];
    let mut accumulate =
        |coefficients: &[u8], si, sj: &[u8]| add_monomials::<P>(&mut buckets, coefficients, si, sj);

    for (i, row) in triangle_rows(p1, P::V, mb).enumerate() {
        accumulate(row, sv[i], &sv[i..]);
    }
    for (row, &si) in p2.chunks_exact(P::M * mb).zip(sv) {
        accumulate(row, si, so);
    }
    for (i, row) in triangle_rows(p3, P::M, mb).enumerate() {
        accumulate(row, so[i], &so[i..]);
    }

    let values: Vec<u8> = (0..=u8::MAX).take(1 << P::Field::BITS).collect();
    let mut out = vec![0u8; mb];
    P::Field::mul_add_many(&mut out, &buckets, &values);
    out
}
