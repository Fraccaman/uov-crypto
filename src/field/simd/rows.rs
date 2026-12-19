//! Products of rows of packed vectors with the same scalars, with table
//! lookups or, through [`Multiplier`], the instructions of sibling modules, such
//! as `gfni`. Only `pmull` has its own kernel.
//!
//! The scalars are prepared once for all rows, and the sum of a row stays in
//! registers until it is complete.

use alloc::vec;

use fearless_simd::{Simd, SimdBase, SimdInt, u8x16};

use super::{
    BATCH, BLOCK,
    shuffle::{self, Table},
};

/// Registers for the sum of a row. SSE4.2 and AVX2 have 16 in all, and need
/// some for tables and temporaries.
pub(super) const MAX_SUMS: usize = 8;

/// Multiplication by scalars that are prepared in advance: by table lookups
/// here, and by other instructions in sibling modules, such as `gfni`.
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

/// Products of a scalar with every low and every high nibble of a byte, as
/// [`shuffle`] looks them up.
#[derive(Clone, Copy)]
pub(super) struct Nibbles<V> {
    pub(super) lo: V,
    pub(super) hi: V,
}

impl<S, V> Multiplier<S, V> for Nibbles<V>
where
    S: Simd,
    V: SimdInt<S, Element = u8, ByteVector = V, Block = u8x16<S>>,
{
    type Prepared = Table;
    type Sum = V;

    #[inline(always)]
    fn load(simd: S, [lo, hi]: &Table) -> Self {
        Self {
            lo: V::block_splat(u8x16::from_slice(simd, lo)),
            hi: V::block_splat(u8x16::from_slice(simd, hi)),
        }
    }

    #[inline(always)]
    fn start(x: V) -> V {
        x
    }

    #[inline(always)]
    fn add(self, sum: V, x: V) -> V {
        sum ^ shuffle::product(x, self.lo, self.hi)
    }

    #[inline(always)]
    fn finish(sum: V) -> V {
        sum
    }
}

/// Adds to `acc` the product of `a` with the scalar of `m`, in vectors `V`,
/// which `acc` fills at least once.
///
/// If the length is not a multiple of theirs, the last vector overlaps the one
/// before, rather than a copy of the rest as in [`shuffle`]. It gets its sum
/// before any store, so that no load waits for one, and overlapping bytes get
/// the same sum twice.
///
/// The kernels with single products, `pmull` and `gfni`, share it.
#[cfg(all(
    any(target_arch = "aarch64", target_arch = "x86", target_arch = "x86_64"),
    not(kani)
))]
#[inline(always)]
pub(super) fn add_overlapping<S, V, M>(simd: S, acc: &mut [u8], a: &[u8], m: M)
where
    S: Simd,
    V: SimdInt<S, Element = u8>,
    M: Multiplier<S, V, Sum = V>,
{
    let len = acc.len();
    let start = len - V::LEN;
    // Not `bool::then`, whose closure would not get the target features.
    let last = if len.is_multiple_of(V::LEN) {
        None
    } else {
        let x = V::from_slice(simd, &a[start..]);
        Some(m.add(V::from_slice(simd, &acc[start..]), x))
    };
    for (r, x) in acc.chunks_exact_mut(V::LEN).zip(a.chunks_exact(V::LEN)) {
        let x = V::from_slice(simd, x);
        m.add(V::from_slice(simd, r), x).store_slice(r);
    }
    if let Some(last) = last {
        last.store_slice(&mut acc[start..]);
    }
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
pub(super) fn mul_add_rows<'a>(
    accs: &mut [u8],
    len: usize,
    rows: impl Iterator<Item = &'a [u8]>,
    scalars: &[u8],
    bits: impl Fn([u8; BATCH]) -> [[u8; BATCH]; 8],
) -> bool {
    if !(BLOCK..=MAX_SUMS * BLOCK).contains(&len) {
        return false;
    }
    with_constant_time_shuffle!(|simd| run_nibbles(simd, accs, len, rows, scalars, bits))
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
    let mut tables = vec![Table::default(); scalars.len()];
    shuffle::store_all_tables(simd, &mut tables, scalars, bits);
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
    use crate::field::bit_mask;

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
        let simd = Fallback::new();
        let [(lo, hi)] = shuffle::tables::<_, 1>(simd, &products, i);
        let mut prepared = Table::default();
        lo.store_slice(&mut prepared[0]);
        hi.store_slice(&mut prepared[1]);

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
