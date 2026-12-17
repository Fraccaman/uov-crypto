//! Sums of rows selected by masks, which pivoting uses.

use fearless_simd::{Level, Simd, SimdBase, u8x16};

/// Bytes in a vector.
const BLOCK: usize = 16;

/// Blocks summed in registers at a time.
const GROUP: usize = 6;

/// Adds the `rows` whose mask is `0xff`, rather than 0, to `acc`. Rows are as
/// long as `acc`, which is a multiple of 16 bytes.
///
/// Returns `false`, leaving `acc` unchanged, without a supported instruction
/// set.
#[inline(always)]
pub(in crate::field) fn add_selected(acc: &mut [u8], rows: &[u8], masks: &[u8]) -> bool {
    assert!(acc.len().is_multiple_of(BLOCK));
    #[cfg(feature = "std")]
    let level = Level::new();
    #[cfg(not(feature = "std"))]
    let level = Level::baseline();
    #[cfg(target_arch = "aarch64")]
    if let Some(simd) = level.as_neon() {
        run(simd, acc, rows, masks);
        return true;
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if let Some(simd) = level.as_avx2() {
            run(simd, acc, rows, masks);
            return true;
        }
        if let Some(simd) = level.as_sse4_2() {
            run(simd, acc, rows, masks);
            return true;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if let Some(simd) = level.as_wasm_simd128() {
        run(simd, acc, rows, masks);
        return true;
    }
    false
}

#[inline(always)]
fn run<S: Simd>(simd: S, acc: &mut [u8], rows: &[u8], masks: &[u8]) {
    simd.vectorize(
        #[inline(always)]
        || {
            let mut at = 0;
            while at + GROUP * BLOCK <= acc.len() {
                kernel::<S, GROUP>(simd, acc, rows, masks, at);
                at += GROUP * BLOCK;
            }
            match (acc.len() - at) / BLOCK {
                5 => kernel::<S, 5>(simd, acc, rows, masks, at),
                4 => kernel::<S, 4>(simd, acc, rows, masks, at),
                3 => kernel::<S, 3>(simd, acc, rows, masks, at),
                2 => kernel::<S, 2>(simd, acc, rows, masks, at),
                1 => kernel::<S, 1>(simd, acc, rows, masks, at),
                _ => {}
            }
        },
    );
}

/// Sums the `N` blocks at byte `at` of the selected rows into `acc`.
#[inline(always)]
fn kernel<S: Simd, const N: usize>(simd: S, acc: &mut [u8], rows: &[u8], masks: &[u8], at: usize) {
    let len = acc.len();
    let mut sums = [u8x16::splat(simd, 0); N];
    for (row, &mask) in rows.chunks_exact(len).zip(masks) {
        let row = &row[at..][..N * BLOCK];
        for (k, sum) in sums.iter_mut().enumerate() {
            *sum ^= u8x16::from_slice(simd, &row[k * BLOCK..][..BLOCK]) & mask;
        }
    }
    let acc = &mut acc[at..][..N * BLOCK];
    for (k, sum) in sums.into_iter().enumerate() {
        let acc = &mut acc[k * BLOCK..][..BLOCK];
        (u8x16::from_slice(simd, acc) ^ sum).store_slice(acc);
    }
}

/// Proofs for the scalar fallback, whose vectors are one block wide.
#[cfg(kani)]
mod proofs {
    use fearless_simd::Fallback;

    use super::*;

    /// Checks two rows of `BLOCKS` blocks.
    fn check_run<const BLOCKS: usize>() {
        let before: [[u8; BLOCK]; BLOCKS] = kani::any();
        let rows: [[[u8; BLOCK]; BLOCKS]; 2] = kani::any();
        let selected: [bool; 2] = kani::any();

        let mut after = before;
        let masks = selected.map(|s| if s { 0xff } else { 0 });
        let flat_rows = rows.as_flattened().as_flattened();
        run(Fallback::new(), after.as_flattened_mut(), flat_rows, &masks);

        let i: usize = kani::any();
        kani::assume(i < BLOCK * BLOCKS);
        let mut want = before.as_flattened()[i];
        for (row, selected) in rows.iter().zip(selected) {
            if selected {
                want ^= row.as_flattened()[i];
            }
        }
        assert_eq!(after.as_flattened()[i], want);
    }

    /// One block, the narrowest kernel.
    #[kani::proof]
    #[kani::unwind(17)]
    fn add_selected_kernel_adds_masked_rows() {
        check_run::<1>();
    }

    /// A full group, then a narrower kernel.
    #[kani::proof]
    #[kani::unwind(17)]
    fn add_selected_kernel_adds_masked_rows_in_groups() {
        check_run::<{ GROUP + 1 }>();
    }
}
