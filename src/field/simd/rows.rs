//! Products of rows of packed vectors with the same scalars.
//!
//! The scalars are prepared once for all rows, and the sum of a row stays in
//! registers until it is complete.

use alloc::vec::Vec;

use fearless_simd::{Level, Simd, SimdBase, SimdInt, u8x16};

use super::BATCH;
use crate::field::bit_mask;

/// Bytes in a shuffle table and in the narrowest vector.
const BLOCK: usize = 16;

/// Registers for the sum of a row. SSE4.2 and AVX2 have 16 in all, and need
/// some for tables and temporaries.
pub(super) const MAX_SUMS: usize = 8;

/// Multiplication by scalars that are prepared in advance.
///
/// Carry-less products implement this too, in the sibling module `pmull`.
pub(super) trait Multiplier<S: Simd, V>: Copy {
    /// A scalar in the form that is stored.
    type Prepared;

    /// A sum of products, which need not be reduced.
    type Sum: Copy;

    fn load(simd: S, prepared: &Self::Prepared) -> Self;

    /// A sum that starts as `x`.
    fn start(x: V) -> Self::Sum;

    /// Adds the product of `x` with the scalar.
    fn add(self, sum: Self::Sum, x: V) -> Self::Sum;

    fn finish(sum: Self::Sum) -> V;
}

/// Products of a scalar with every low and every high nibble of a byte.
#[derive(Clone, Copy)]
struct Nibbles<V> {
    lo: V,
    hi: V,
}

impl<S, V> Multiplier<S, V> for Nibbles<V>
where
    S: Simd,
    V: SimdInt<S, Element = u8, ByteVector = V, Block = u8x16<S>>,
{
    type Prepared = Nibbles<[u8; BLOCK]>;
    type Sum = V;

    #[inline(always)]
    fn load(simd: S, prepared: &Self::Prepared) -> Self {
        Self {
            lo: V::block_splat(u8x16::from_slice(simd, &prepared.lo)),
            hi: V::block_splat(u8x16::from_slice(simd, &prepared.hi)),
        }
    }

    #[inline(always)]
    fn start(x: V) -> V {
        x
    }

    #[inline(always)]
    fn add(self, sum: V, x: V) -> V {
        // Indices stay below 16, where all platforms agree.
        sum ^ self.lo.swizzle_dyn_within_blocks(x & 0x0f)
            ^ self.hi.swizzle_dyn_within_blocks(x >> 4)
    }

    #[inline(always)]
    fn finish(sum: V) -> V {
        sum
    }
}

/// Tables for each scalar, given the products of scalars with each bit of a
/// byte.
fn nibble_tables(
    scalars: &[u8],
    bits: impl Fn([u8; BATCH]) -> [[u8; BATCH]; 8],
) -> Vec<Nibbles<[u8; BLOCK]>> {
    let mut tables = Vec::with_capacity(scalars.len());
    for scalars in scalars.chunks(BATCH) {
        let mut batch = [0; BATCH];
        batch[..scalars.len()].copy_from_slice(scalars);
        let bits = bits(batch);
        let (low, high) = bits.split_at(4);
        tables.extend((0..scalars.len()).map(|i| Nibbles {
            lo: span(low, i),
            hi: span(high, i),
        }));
    }
    tables
}

/// All 16 XOR combinations of the products of scalar `i`, ordered by index
/// bits.
#[inline(always)]
fn span(products: &[[u8; BATCH]], i: usize) -> [u8; BLOCK] {
    let mut table = [0; BLOCK];
    for (k, products) in products.iter().enumerate() {
        for (index, x) in table.iter_mut().enumerate() {
            *x ^= products[i] & bit_mask(index as u8 >> k);
        }
    }
    table
}

#[inline(always)]
fn level() -> Level {
    #[cfg(feature = "std")]
    return Level::new();
    #[cfg(not(feature = "std"))]
    Level::baseline()
}

/// Adds to each vector of `len` bytes in `accs` the products of the vectors in
/// its row with the last scalars, as many as the row has vectors. `bits` maps
/// scalars to their products with each bit of a byte.
///
/// Returns `false`, leaving `accs` unchanged, without a supported instruction
/// set, or if vectors do not fit in the registers.
///
/// Copies of the scalars are not wiped, so they must be public.
#[inline(always)]
pub(in crate::field) fn mul_add_rows<'a>(
    accs: &mut [u8],
    len: usize,
    rows: impl Iterator<Item = &'a [u8]>,
    scalars: &[u8],
    bits: impl Fn([u8; BATCH]) -> [[u8; BATCH]; 8],
) -> bool {
    if !(BLOCK..=MAX_SUMS * BLOCK).contains(&len) {
        return false;
    }
    let level = level();
    #[cfg(target_arch = "aarch64")]
    if let Some(simd) = level.as_neon() {
        run_nibbles(simd, accs, len, rows, scalars, bits);
        return true;
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if let Some(simd) = level.as_avx2() {
            run_nibbles(simd, accs, len, rows, scalars, bits);
            return true;
        }
        if let Some(simd) = level.as_sse4_2() {
            run_nibbles(simd, accs, len, rows, scalars, bits);
            return true;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if let Some(simd) = level.as_wasm_simd128() {
        run_nibbles(simd, accs, len, rows, scalars, bits);
        return true;
    }
    false
}

#[inline(always)]
fn run_nibbles<'a, S: Simd>(
    simd: S,
    accs: &mut [u8],
    len: usize,
    rows: impl Iterator<Item = &'a [u8]>,
    scalars: &[u8],
    bits: impl Fn([u8; BATCH]) -> [[u8; BATCH]; 8],
) {
    let tables = nibble_tables(scalars, bits);
    if len >= S::u8s::LEN {
        run::<S, S::u8s, Nibbles<_>>(simd, accs, len, rows, &tables);
    } else {
        run::<S, u8x16<S>, Nibbles<_>>(simd, accs, len, rows, &tables);
    }
}

/// Dispatches on the number of registers that a vector of `len` bytes takes.
#[inline(always)]
pub(super) fn run<'a, S, V, M>(
    simd: S,
    accs: &mut [u8],
    len: usize,
    rows: impl Iterator<Item = &'a [u8]>,
    scalars: &[M::Prepared],
) where
    S: Simd,
    V: SimdInt<S, Element = u8>,
    M: Multiplier<S, V>,
{
    simd.vectorize(
        #[inline(always)]
        || {
            macro_rules! dispatch {
                ($($sums:literal)*) => {
                    match len.div_ceil(V::LEN) {
                        $($sums => {
                            for (acc, row) in accs.chunks_exact_mut(len).zip(rows) {
                                let first = scalars.len() - row.len() / len;
                                kernel::<S, V, M, $sums>(simd, acc, row, &scalars[first..]);
                            }
                        })*
                        _ => unreachable!("vectors fit in `MAX_SUMS` registers"),
                    }
                };
            }
            dispatch!(1 2 3 4 5 6 7 8);
        },
    );
}

/// Adds the products of the vectors in `row` with their scalars to `acc`, which
/// takes `N` registers. The last one may overlap the one before.
#[inline(always)]
fn kernel<S, V, M, const N: usize>(simd: S, acc: &mut [u8], row: &[u8], scalars: &[M::Prepared])
where
    S: Simd,
    V: SimdInt<S, Element = u8>,
    M: Multiplier<S, V>,
{
    let len = acc.len();
    let start = |n: usize| (n * V::LEN).min(len - V::LEN);

    // All loads precede all stores, so overlapping bytes get the same sum twice.
    let mut sums = [M::start(V::splat(simd, 0)); N];
    for (n, sum) in sums.iter_mut().enumerate() {
        *sum = M::start(V::from_slice(simd, &acc[start(n)..][..V::LEN]));
    }
    for (a, scalar) in row.chunks_exact(len).zip(scalars) {
        let scalar = M::load(simd, scalar);
        for (n, sum) in sums.iter_mut().enumerate() {
            *sum = scalar.add(*sum, V::from_slice(simd, &a[start(n)..][..V::LEN]));
        }
    }
    for (n, sum) in sums.into_iter().enumerate() {
        M::finish(sum).store_slice(&mut acc[start(n)..][..V::LEN]);
    }
}

/// Proofs for the scalar fallback, whose vectors are one block wide.
///
/// Lengths are fixed, because proofs for all at once take too long.
#[cfg(kani)]
mod proofs {
    use fearless_simd::Fallback;

    use super::*;

    /// Vectors per row.
    const COUNT: usize = 2;

    fn any_below(end: usize) -> usize {
        let x = kani::any();
        kani::assume(x < end);
        x
    }

    #[kani::proof]
    #[kani::unwind(17)]
    fn nibble_tables_multiply() {
        let products: [[u8; BATCH]; 8] = kani::any();
        let i = any_below(BATCH);
        let (low, high) = products.split_at(4);
        let prepared = Nibbles {
            lo: span(low, i),
            hi: span(high, i),
        };

        let simd = Fallback::new();
        let (sum, x): ([u8; BLOCK], [u8; BLOCK]) = (kani::any(), kani::any());
        let scalar = Nibbles::<u8x16<Fallback>>::load(simd, &prepared);
        let mut got = [0; BLOCK];
        scalar
            .add(u8x16::from_slice(simd, &sum), u8x16::from_slice(simd, &x))
            .store_slice(&mut got);

        let j = any_below(BLOCK);
        let want = (0..8).fold(sum[j], |r, k| r ^ (products[k][i] & bit_mask(x[j] >> k)));
        assert_eq!(got[j], want);
    }

    /// Stands in for multiplication, which the kernel only needs to be
    /// bytewise. Symbolic execution of table lookups takes too long.
    #[derive(Clone, Copy)]
    struct And(u8);

    impl Multiplier<Fallback, u8x16<Fallback>> for And {
        type Prepared = u8;
        type Sum = u8x16<Fallback>;

        fn load(_: Fallback, prepared: &u8) -> Self {
            Self(*prepared)
        }

        fn start(x: u8x16<Fallback>) -> Self::Sum {
            x
        }

        fn add(self, sum: Self::Sum, x: u8x16<Fallback>) -> Self::Sum {
            sum ^ (x & self.0)
        }

        fn finish(sum: Self::Sum) -> u8x16<Fallback> {
            sum
        }
    }

    /// Checks [`kernel`] for vectors of `LEN` bytes in `N` registers.
    fn check_kernel<const LEN: usize, const N: usize>() {
        let before: [u8; LEN] = kani::any();
        let row: [[u8; LEN]; COUNT] = kani::any();
        let scalars: [u8; COUNT] = kani::any();

        let mut after = before;
        kernel::<_, _, And, N>(Fallback::new(), &mut after, row.as_flattened(), &scalars);

        let i = any_below(LEN);
        let want = (0..COUNT).fold(before[i], |r, j| r ^ (row[j][i] & scalars[j]));
        assert_eq!(after[i], want);
    }

    #[kani::proof]
    #[kani::unwind(17)]
    fn kernel_is_bytewise_for_a_block() {
        check_kernel::<16, 1>();
    }

    #[kani::proof]
    #[kani::unwind(17)]
    fn kernel_is_bytewise_for_overlapping_blocks() {
        check_kernel::<19, 2>();
    }
}
