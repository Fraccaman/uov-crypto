//! Removal and restoration of the prescribed elements of `P3`.

use alloc::{boxed::Box, vec, vec::Vec};

use crate::{
    field,
    params::{Layout, Params, Sizes, prescribed_in_column},
};

/// A run of `P3` elements that are all prescribed or all stored.
struct Run {
    /// Index of the first element in `P3`.
    start: usize,
    len: usize,
    /// Index of the first target in `R`, if prescribed.
    target: Option<usize>,
}

/// Visits the runs of `P3` in storage order. Each entry has at most two, the
/// prescribed one first.
///
/// A visitor, because an iterator with nested `flat_map`s is measurably
/// slower.
fn for_each_run<P: Params>(mut visit: impl FnMut(Run)) {
    let m = P::M;
    // Start of each column's targets in R.
    let offsets: Vec<usize> = (0..m)
        .scan(0, |sum, column| {
            let offset = *sum;
            *sum += prescribed_in_column(column, m, P::V);
            Some(offset)
        })
        .collect();

    let mut start = 0;
    for a in 0..m {
        for (b, &offset) in offsets.iter().enumerate().skip(a) {
            // Diagonal entries are quadratic in the unknown, so never
            // prescribed.
            let prescribed = if a == b {
                0
            } else {
                prescribed_in_column(b, m, P::V)
                    .saturating_sub(a * m)
                    .min(m)
            };
            if prescribed > 0 {
                visit(Run {
                    start,
                    len: prescribed,
                    target: Some(offset + a * m),
                });
            }
            if prescribed < m {
                visit(Run {
                    start: start + prescribed,
                    len: m - prescribed,
                    target: None,
                });
            }
            start += m;
        }
    }
}

/// Removes the prescribed elements of `P3`.
pub(super) fn strip<P: Params>(p3: &[u8]) -> Box<[u8]> {
    let mut out = vec![0u8; P::COMPRESSED_P3_LEN].into_boxed_slice();
    let mut kept = 0;
    for_each_run::<P>(|Run { start, len, target }| {
        if target.is_none() {
            field::add_run::<P::Field>(&mut out, kept, p3, start, len);
            kept += len;
        }
    });
    debug_assert_eq!(kept, P::P3_ELEMENTS - P::PRESCRIBED);
    out
}

/// Writes the full `P3` to `out`, which must be zero.
pub(super) fn restore<P: Params>(stripped: &[u8], r: &[u8], out: &mut [u8]) {
    let mut kept = 0;
    for_each_run::<P>(|Run { start, len, target }| {
        if let Some(target) = target {
            field::add_run::<P::Field>(out, start, r, target, len);
        } else {
            field::add_run::<P::Field>(out, start, stripped, kept, len);
            kept += len;
        }
    });
}

/// Whether the prescribed elements of `P3` equal their targets.
pub(super) fn prescribes_targets<P: Params>(p3: &[u8], r: &[u8]) -> bool {
    let mut ok = true;
    for_each_run::<P>(|Run { start, len, target }| {
        if let Some(target) = target {
            ok &= (0..len).all(|k| {
                field::get::<P::Field>(p3, start + k) == field::get::<P::Field>(r, target + k)
            });
        }
    });
    ok
}
