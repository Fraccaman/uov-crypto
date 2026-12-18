//! Split-nibble multiplication with in-register table lookups.
//!
//! Multiplication by a fixed scalar is linear, so the product of a byte is the
//! XOR of two lookups, one per nibble, in 16-byte tables. Only NEON, AVX2,
//! SSE4.2 and WebAssembly SIMD 128 are supported.

use fearless_simd::{Level, Simd, SimdBase, SimdInt, u8x16};

use super::BATCH;
use crate::{field::bit_mask, secret::SecretBytes};

/// Bytes in a shuffle table and in the narrowest vector.
const BLOCK: usize = 16;

/// Vectors of an accumulator that are summed in registers at a time, limited by
/// the 16 registers of AVX2.
const SUMS: usize = 6;

/// Scalars that one vector is multiplied by per pass, limited likewise. NEON
/// has twice the registers of AVX2.
const EACH_GROUP: usize = if cfg!(target_arch = "aarch64") { 8 } else { 4 };

/// Byte `i` of mask `k` is `0xff` if bit `k` of `i` is set.
const INDEX_BITS: [[u8; BLOCK]; 4] = {
    let mut masks = [[0; BLOCK]; 4];
    let mut i = 0;
    while i < 4 * BLOCK {
        masks[i / BLOCK][i % BLOCK] = bit_mask((i % BLOCK) as u8 >> (i / BLOCK));
        i += 1;
    }
    masks
};

/// The `BLOCK` bytes from index `n` on select the last `n` bytes of a block.
pub(super) const TAIL_MASK: [u8; 2 * BLOCK] = {
    let mut mask = [0; 2 * BLOCK];
    let mut i = BLOCK;
    while i < 2 * BLOCK {
        mask[i] = 0xff;
        i += 1;
    }
    mask
};

/// Bytes of `acc` before the first block boundary, or 0 if `acc` is shorter
/// than a block.
///
/// Kernels handle these separately to align the rest, because stores that
/// straddle cache lines are slow.
#[inline(always)]
fn unaligned_head(acc: &[u8]) -> usize {
    if acc.len() < BLOCK {
        return 0;
    }
    // The offset may be `usize::MAX`, in theory.
    let head = acc.as_ptr().align_offset(BLOCK);
    if head < BLOCK { head } else { 0 }
}

/// Selects the first `n` bytes of a block.
#[inline(always)]
fn head_mask<S: Simd>(simd: S, n: usize) -> u8x16<S> {
    !u8x16::from_slice(simd, &TAIL_MASK[BLOCK - n..][..BLOCK])
}

/// All 16 XOR combinations of `basis`, ordered by index bits.
#[inline(always)]
fn span<S: Simd>(simd: S, basis: impl Iterator<Item = u8>) -> u8x16<S> {
    let mut table = u8x16::splat(simd, 0);
    for (mask, x) in INDEX_BITS.iter().zip(basis) {
        table ^= u8x16::from_slice(simd, mask) & x;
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

/// Evaluates `$body` with `$simd` bound to the best supported instruction set.
/// Yields whether there is one.
macro_rules! with_constant_time_shuffle {
    (|$simd:ident| $body:expr) => {
        'dispatch: {
            let level = level();
            #[cfg(target_arch = "aarch64")]
            if let Some($simd) = level.as_neon() {
                $body;
                break 'dispatch true;
            }
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            {
                if let Some($simd) = level.as_avx2() {
                    $body;
                    break 'dispatch true;
                }
                if let Some($simd) = level.as_sse4_2() {
                    $body;
                    break 'dispatch true;
                }
            }
            // Engines compile swizzles to PSHUFB or TBL, which take constant
            // time.
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            if let Some($simd) = level.as_wasm_simd128() {
                $body;
                break 'dispatch true;
            }
            false
        }
    };
}

/// Adds to `acc` the product of `a` with a scalar, given as its products with
/// each bit of a byte.
///
/// Returns `false`, leaving `acc` unchanged, without a supported instruction
/// set.
#[inline(always)]
pub(in crate::field) fn mul_add(acc: &mut [u8], a: &[u8], bits: impl FnOnce() -> [u8; 8]) -> bool {
    with_constant_time_shuffle!(|simd| run(simd, acc, a, &bits()))
}

/// Adds to `acc` the product of each vector in `a` with its scalar. `bits`
/// maps scalars to their products with each bit of a byte.
///
/// Returns `false` under the same conditions as [`mul_add`].
#[inline(always)]
pub(in crate::field) fn mul_add_many(
    acc: &mut [u8],
    a: &[u8],
    scalars: &[u8],
    bits: impl Fn([u8; BATCH]) -> [[u8; BATCH]; 8],
) -> bool {
    with_constant_time_shuffle!(|simd| run_many(simd, acc, a, scalars, bits))
}

/// Adds to each vector in `accs` the sum of products of a row of the upper
/// triangular matrix `a` with `scalars`. `bits` is as for [`mul_add_many`].
///
/// Returns `false` under the same conditions as [`mul_add`].
#[inline(always)]
pub(in crate::field) fn mul_add_triangle(
    accs: &mut [u8],
    a: &[u8],
    scalars: &[u8],
    bits: impl Fn([u8; BATCH]) -> [[u8; BATCH]; 8],
) -> bool {
    with_constant_time_shuffle!(|simd| run_triangle(simd, accs, a, scalars, bits))
}

/// Adds to each vector in `accs`, `stride` bytes apart, the product of `a` with
/// its scalar. `bits` is as for [`mul_add_many`].
///
/// Returns `false` under the same conditions as [`mul_add`].
#[inline(always)]
pub(in crate::field) fn mul_add_each(
    accs: &mut [u8],
    stride: usize,
    a: &[u8],
    scalars: &[u8],
    bits: impl Fn([u8; BATCH]) -> [[u8; BATCH]; 8],
) -> bool {
    with_constant_time_shuffle!(|simd| run_each(simd, accs, stride, a, scalars, bits))
}

#[inline(always)]
fn run_each<S: Simd>(
    simd: S,
    accs: &mut [u8],
    stride: usize,
    a: &[u8],
    scalars: &[u8],
    bits: impl Fn([u8; BATCH]) -> [[u8; BATCH]; 8],
) {
    if a.is_empty() {
        return;
    }
    simd.vectorize(
        #[inline(always)]
        || {
            for (accs, scalars) in accs.chunks_mut(BATCH * stride).zip(scalars.chunks(BATCH)) {
                let mut batch = [0; BATCH];
                batch[..scalars.len()].copy_from_slice(scalars);
                let bits = bits(batch);

                let mut accs = accs.chunks_mut(stride);
                let mut i = 0;
                while i + EACH_GROUP <= scalars.len() {
                    kernel_each::<S, EACH_GROUP>(simd, &mut accs, a, &bits, i);
                    i += EACH_GROUP;
                }
                while i < scalars.len() {
                    kernel_each::<S, 1>(simd, &mut accs, a, &bits, i);
                    i += 1;
                }
            }
        },
    );
}

/// Adds the products of `a` with `G` scalars, which start at index `first` of
/// `bits`, to the next `G` vectors. The products share the nibbles of `a`.
#[inline(always)]
fn kernel_each<'a, S: Simd, const G: usize>(
    simd: S,
    accs: &mut impl Iterator<Item = &'a mut [u8]>,
    a: &[u8],
    bits: &[[u8; BATCH]; 8],
    first: usize,
) {
    let tables = tables::<S, G>(simd, bits, first);
    add_each(simd, accs, a, tables);
}

/// Adds the products of `a` with `G` scalars, given as their nibble products
/// like those of [`tables`], to the next `G` vectors.
#[inline(always)]
pub(super) fn add_each<'a, S: Simd, const G: usize>(
    simd: S,
    accs: &mut impl Iterator<Item = &'a mut [u8]>,
    a: &[u8],
    tables: [(u8x16<S>, u8x16<S>); G],
) {
    let len = a.len();
    let mut accs: [&mut [u8]; G] = core::array::from_fn(|_| {
        let acc = accs.next().expect("there is a vector per scalar");
        &mut acc[..len]
    });

    let width = S::u8s::LEN;
    let mut at = 0;
    // With a stride that is a multiple of `BLOCK`, all are aligned alike.
    let head = unaligned_head(accs[0]);
    if head > 0 {
        let x = u8x16::from_slice(simd, &a[..BLOCK]) & head_mask(simd, head);
        let (x_lo, x_hi) = (x & 0x0f, x >> 4);
        for (acc, (lo, hi)) in accs.iter_mut().zip(tables) {
            let acc = &mut acc[..BLOCK];
            let r = u8x16::from_slice(simd, acc);
            (r ^ lookup(x_lo, x_hi, lo, hi)).store_slice(acc);
        }
        at = head;
    }
    if width > BLOCK {
        let wide = widen(simd, tables);
        while at + width <= len {
            let x = S::u8s::from_slice(simd, &a[at..][..width]);
            let (x_lo, x_hi) = (x & 0x0f, x >> 4);
            for (acc, (lo, hi)) in accs.iter_mut().zip(wide) {
                let acc = &mut acc[at..][..width];
                let r = S::u8s::from_slice(simd, acc);
                (r ^ lookup(x_lo, x_hi, lo, hi)).store_slice(acc);
            }
            at += width;
        }
    }
    while at + BLOCK <= len {
        let x = u8x16::from_slice(simd, &a[at..][..BLOCK]);
        let (x_lo, x_hi) = (x & 0x0f, x >> 4);
        for (acc, (lo, hi)) in accs.iter_mut().zip(tables) {
            let acc = &mut acc[at..][..BLOCK];
            let r = u8x16::from_slice(simd, acc);
            (r ^ lookup(x_lo, x_hi, lo, hi)).store_slice(acc);
        }
        at += BLOCK;
    }

    let rest = len - at;
    if rest == 0 {
        return;
    }
    if len >= BLOCK {
        // Redo the last block, with the bytes already done zeroed in `a`.
        let start = len - BLOCK;
        let mask = u8x16::from_slice(simd, &TAIL_MASK[rest..][..BLOCK]);
        let x = u8x16::from_slice(simd, &a[start..][..BLOCK]) & mask;
        let (x_lo, x_hi) = (x & 0x0f, x >> 4);
        for (acc, (lo, hi)) in accs.iter_mut().zip(tables) {
            let acc = &mut acc[start..][..BLOCK];
            let r = u8x16::from_slice(simd, acc);
            (r ^ lookup(x_lo, x_hi, lo, hi)).store_slice(acc);
        }
    } else {
        let mut x = [0; BLOCK];
        x[..rest].copy_from_slice(a);
        for (acc, (lo, hi)) in accs.iter_mut().zip(tables) {
            let mut r = [0; BLOCK];
            r[..rest].copy_from_slice(acc);
            step(simd, &mut r, &x, lo, hi);
            acc.copy_from_slice(&r[..rest]);
        }
    }
}

/// Nibble products of the `G` scalars from index `first` of `bits`.
#[inline(always)]
fn tables<S: Simd, const G: usize>(
    simd: S,
    bits: &[[u8; BATCH]; 8],
    first: usize,
) -> [(u8x16<S>, u8x16<S>); G] {
    // Not `array::from_fn`, whose closures are not reliably inlined.
    let mut tables = [(u8x16::splat(simd, 0), u8x16::splat(simd, 0)); G];
    for (g, (lo, hi)) in tables.iter_mut().enumerate() {
        let (low, high) = bits.split_at(4);
        *lo = span(simd, low.iter().map(|m| m[first + g]));
        *hi = span(simd, high.iter().map(|m| m[first + g]));
    }
    tables
}

/// Repeats tables in every block of the widest vectors.
#[inline(always)]
fn widen<S: Simd, const G: usize>(
    simd: S,
    tables: [(u8x16<S>, u8x16<S>); G],
) -> [(S::u8s, S::u8s); G] {
    let mut wide = [(S::u8s::splat(simd, 0), S::u8s::splat(simd, 0)); G];
    for (wide, (lo, hi)) in wide.iter_mut().zip(tables) {
        *wide = (S::u8s::block_splat(lo), S::u8s::block_splat(hi));
    }
    wide
}

/// The nibble products of a scalar, as the bytes of the results of [`tables`].
type Table = [[u8; BLOCK]; 2];

/// Stores the tables of up to [`BATCH`] scalars.
#[inline(always)]
fn store_tables<S: Simd>(
    simd: S,
    out: &mut [Table],
    scalars: &[u8],
    bits: impl Fn([u8; BATCH]) -> [[u8; BATCH]; 8],
) {
    let mut batch = [0; BATCH];
    batch[..scalars.len()].copy_from_slice(scalars);
    let bits = bits(batch);
    for (i, [lo, hi]) in out[..scalars.len()].iter_mut().enumerate() {
        let [table] = tables::<S, 1>(simd, &bits, i);
        table.0.store_slice(lo);
        table.1.store_slice(hi);
    }
}

#[inline(always)]
fn run_many<S: Simd>(
    simd: S,
    acc: &mut [u8],
    a: &[u8],
    scalars: &[u8],
    bits: impl Fn([u8; BATCH]) -> [[u8; BATCH]; 8],
) {
    let len = acc.len();
    if len == 0 {
        return;
    }
    simd.vectorize(
        #[inline(always)]
        || {
            // More vectors at a time are hardly faster, and need more cache.
            let mut tables = [[[0; BLOCK]; 2]; BATCH];
            for (a, scalars) in a.chunks(BATCH * len).zip(scalars.chunks(BATCH)) {
                store_tables(simd, &mut tables, scalars, &bits);
                kernel_many(simd, acc, a, &tables[..scalars.len()]);
            }
        },
    );
}

#[inline(always)]
fn run_triangle<S: Simd>(
    simd: S,
    accs: &mut [u8],
    a: &[u8],
    scalars: &[u8],
    bits: impl Fn([u8; BATCH]) -> [[u8; BATCH]; 8],
) {
    if accs.is_empty() {
        return;
    }
    let len = accs.len() / scalars.len();
    let mut tables = SecretBytes::zeros(scalars.len() * size_of::<Table>());
    let (tables, _) = tables.as_chunks_mut().0.as_chunks_mut();
    simd.vectorize(
        #[inline(always)]
        || {
            for (tables, scalars) in tables.chunks_mut(BATCH).zip(scalars.chunks(BATCH)) {
                store_tables(simd, tables, scalars, &bits);
            }
        },
    );
    kernel_triangle(simd, accs, len, a, tables);
}

/// [`kernel_many`] for each vector of `len` bytes in `accs`, with a row of the
/// triangle `a`.
#[inline(always)]
fn kernel_triangle<S: Simd>(simd: S, accs: &mut [u8], len: usize, mut a: &[u8], tables: &[Table]) {
    simd.vectorize(
        #[inline(always)]
        || {
            for (i, acc) in accs.chunks_exact_mut(len).enumerate() {
                let tables = &tables[i..];
                let (row, rest) = a.split_at(tables.len() * len);
                sum_rows(simd, acc, row, tables);
                a = rest;
            }
        },
    );
}

/// [`sum_rows`], compiled once for all fields.
#[inline(always)]
fn kernel_many<S: Simd>(simd: S, acc: &mut [u8], a: &[u8], tables: &[Table]) {
    simd.vectorize(
        #[inline(always)]
        || sum_rows(simd, acc, a, tables),
    );
}

/// Adds to `acc` the product of each vector in `a` with its scalar.
#[inline(always)]
fn sum_rows<S: Simd>(simd: S, acc: &mut [u8], a: &[u8], tables: &[Table]) {
    let len = acc.len();
    if len >= S::u8s::LEN {
        sum_vectors::<S, S::u8s>(simd, acc, a, tables);
    } else if len >= BLOCK {
        sum_vectors::<S, u8x16<S>>(simd, acc, a, tables);
    } else {
        let mut r = [0; BLOCK];
        r[..len].copy_from_slice(acc);
        for (a, [lo, hi]) in a.chunks_exact(len).zip(tables) {
            let mut x = [0; BLOCK];
            x[..len].copy_from_slice(a);
            let [lo, hi] = [lo, hi].map(|t| u8x16::from_slice(simd, t));
            step(simd, &mut r, &x, lo, hi);
        }
        acc.copy_from_slice(&r[..len]);
    }
}

/// [`sum_rows`] for an `acc` of at least one vector `V`.
#[inline(always)]
fn sum_vectors<S: Simd, V>(simd: S, acc: &mut [u8], a: &[u8], tables: &[Table])
where
    V: SimdInt<S, Element = u8, ByteVector = V, Block = u8x16<S>>,
{
    let len = acc.len();
    let mut at = 0;
    while len - at > SUMS * V::LEN {
        // Leave at least one vector.
        if len - at >= (SUMS + 1) * V::LEN {
            sum_columns::<S, V, SUMS>(simd, acc, a, at, SUMS * V::LEN, tables);
            at += SUMS * V::LEN;
        } else {
            sum_columns::<S, V, { SUMS - 1 }>(simd, acc, a, at, (SUMS - 1) * V::LEN, tables);
            at += (SUMS - 1) * V::LEN;
        }
    }
    let rest = len - at;
    match rest.div_ceil(V::LEN) {
        1 => sum_columns::<S, V, 1>(simd, acc, a, at, rest, tables),
        2 => sum_columns::<S, V, 2>(simd, acc, a, at, rest, tables),
        3 => sum_columns::<S, V, 3>(simd, acc, a, at, rest, tables),
        4 => sum_columns::<S, V, 4>(simd, acc, a, at, rest, tables),
        5 => sum_columns::<S, V, 5>(simd, acc, a, at, rest, tables),
        _ => sum_columns::<S, V, SUMS>(simd, acc, a, at, rest, tables),
    }
}

/// [`sum_rows`] for the `width` bytes from `at` on, which `W` vectors just
/// cover. The last two overlap if `width` is not a multiple of theirs.
#[inline(always)]
fn sum_columns<S: Simd, V, const W: usize>(
    simd: S,
    acc: &mut [u8],
    a: &[u8],
    at: usize,
    width: usize,
    tables: &[Table],
) where
    V: SimdInt<S, Element = u8, ByteVector = V, Block = u8x16<S>>,
{
    let len = acc.len();
    let acc = &mut acc[at..][..width];
    let start = |w| {
        if w + 1 < W {
            w * V::LEN
        } else {
            width - V::LEN
        }
    };

    let mut sums = [V::splat(simd, 0); W];
    for (w, sum) in sums.iter_mut().enumerate() {
        *sum = V::from_slice(simd, &acc[start(w)..][..V::LEN]);
    }
    for (a, [lo, hi]) in a.chunks_exact(len).zip(tables) {
        let a = &a[at..][..width];
        let lo = V::block_splat(u8x16::from_slice(simd, lo));
        let hi = V::block_splat(u8x16::from_slice(simd, hi));
        for (w, sum) in sums.iter_mut().enumerate() {
            *sum ^= product(V::from_slice(simd, &a[start(w)..][..V::LEN]), lo, hi);
        }
    }
    // Where vectors overlap, they have the same sums.
    for (w, sum) in sums.iter().enumerate() {
        sum.store_slice(&mut acc[start(w)..][..V::LEN]);
    }
}

#[inline(always)]
fn run<S: Simd>(simd: S, acc: &mut [u8], a: &[u8], bits: &[u8; 8]) {
    simd.vectorize(
        #[inline(always)]
        || kernel(simd, acc, a, bits),
    );
}

#[inline(always)]
fn kernel<S: Simd>(simd: S, acc: &mut [u8], a: &[u8], bits: &[u8; 8]) {
    let (lo, hi) = (
        span(simd, bits[..4].iter().copied()),
        span(simd, bits[4..].iter().copied()),
    );
    add_product(simd, acc, a, lo, hi);
}

/// Adds to `acc` the product of `a` with the scalar whose nibble products are
/// `lo` and `hi`, like those of [`tables`].
#[inline(always)]
pub(super) fn add_product<S: Simd>(simd: S, acc: &mut [u8], a: &[u8], lo: u8x16<S>, hi: u8x16<S>) {
    let width = S::u8s::LEN;
    let (lo_wide, hi_wide) = (S::u8s::block_splat(lo), S::u8s::block_splat(hi));
    let mut acc = acc.chunks_exact_mut(width);
    let mut a = a.chunks_exact(width);
    for (r, x) in (&mut acc).zip(&mut a) {
        step(simd, r, x, lo_wide, hi_wide);
    }

    // Wider vectors can leave whole blocks.
    let (acc_blocks, acc) = acc.into_remainder().as_chunks_mut::<BLOCK>();
    let (a_blocks, a) = a.remainder().as_chunks::<BLOCK>();
    for (r, x) in acc_blocks.iter_mut().zip(a_blocks) {
        step(simd, r, x, lo, hi);
    }

    if !a.is_empty() {
        let (mut r, mut x) = ([0; BLOCK], [0; BLOCK]);
        r[..acc.len()].copy_from_slice(acc);
        x[..a.len()].copy_from_slice(a);
        step(simd, &mut r, &x, lo, hi);
        acc.copy_from_slice(&r[..acc.len()]);
    }
}

/// Multiplies by the scalar with nibble products `lo` and `hi`. Indices stay
/// below 16, where all platforms agree.
#[inline(always)]
pub(super) fn product<S: Simd, V: SimdInt<S, Element = u8, ByteVector = V>>(
    x: V,
    lo: V,
    hi: V,
) -> V {
    lookup(x & 0x0f, x >> 4, lo, hi)
}

/// [`product`] for a vector split into its low and high nibbles.
#[inline(always)]
fn lookup<S: Simd, V: SimdInt<S, Element = u8, ByteVector = V>>(
    x_lo: V,
    x_hi: V,
    lo: V,
    hi: V,
) -> V {
    lo.swizzle_dyn_within_blocks(x_lo) ^ hi.swizzle_dyn_within_blocks(x_hi)
}

#[inline(always)]
fn step<S: Simd, V: SimdInt<S, Element = u8, ByteVector = V>>(
    simd: S,
    acc: &mut [u8],
    a: &[u8],
    lo: V,
    hi: V,
) {
    let x = V::from_slice(simd, a);
    (V::from_slice(simd, acc) ^ product(x, lo, hi)).store_slice(acc);
}

/// Proofs for the scalar fallback, whose vectors are one block wide. They cover
/// heads and tails, but neither wider vectors nor actual instructions.
///
/// Lengths and offsets are fixed, because proofs for all at once take too long.
#[cfg(kani)]
mod proofs {
    use fearless_simd::Fallback;

    use super::*;

    /// Vectors per kernel call.
    const G: usize = 2;

    /// Index of the first scalar of a kernel call.
    const FIRST: usize = 3;

    fn any_below(end: usize) -> usize {
        let x = kani::any();
        kani::assume(x < end);
        x
    }

    /// The product of `x` with the scalar whose products with each bit of a
    /// byte are `bits`.
    fn reference(bits: [u8; 8], x: u8) -> u8 {
        (0..8).fold(0, |r, k| r ^ (bits[k] & bit_mask(x >> k)))
    }

    /// Checks [`kernel`] for vectors of `LEN` bytes.
    fn check_kernel<const LEN: usize>() {
        let before: [u8; LEN] = kani::any();
        let a: [u8; LEN] = kani::any();
        let bits: [u8; 8] = kani::any();

        let mut after = before;
        kernel(Fallback::new(), &mut after, &a, &bits);

        let i = any_below(LEN);
        assert_eq!(after[i], before[i] ^ reference(bits, a[i]));
    }

    /// The products that [`kernel_each`] computes, for any scalars.
    #[kani::proof]
    #[kani::unwind(17)]
    fn lookup_in_tables_multiplies() {
        let bits: [[u8; BATCH]; 8] = kani::any();
        let x: [u8; BLOCK] = kani::any();

        let simd = Fallback::new();
        let g = any_below(G);
        let (lo, hi) = tables::<_, G>(simd, &bits, FIRST)[g];
        let mut got = [0; BLOCK];
        product(u8x16::from_slice(simd, &x), lo, hi).store_slice(&mut got);

        let i = any_below(BLOCK);
        assert_eq!(got[i], reference(bits.map(|m| m[FIRST + g]), x[i]));
    }

    /// The products that [`kernel_many`] and [`kernel_triangle`] compute, for
    /// any scalars. There are fewer than fit in a batch.
    #[kani::proof]
    #[kani::unwind(17)]
    fn lookup_in_stored_tables_multiplies() {
        let bits: [[u8; BATCH]; 8] = kani::any();
        let x: [u8; BLOCK] = kani::any();

        let simd = Fallback::new();
        let mut stored = [[[0; BLOCK]; 2]; BATCH];
        store_tables(simd, &mut stored, &[0; G], |_| bits);
        let g = any_below(G);
        let [lo, hi] = stored[g].map(|t| u8x16::from_slice(simd, &t));
        let mut got = [0; BLOCK];
        product(u8x16::from_slice(simd, &x), lo, hi).store_slice(&mut got);

        let i = any_below(BLOCK);
        assert_eq!(got[i], reference(bits.map(|m| m[g]), x[i]));
    }

    // Symbolic execution of several table lookups takes too long. The kernels
    // only need products to be bytewise and to map 0 to 0, so proofs of their
    // indexing replace them by simpler ones that still depend on the scalar.

    fn simple_tables<S: Simd, const G: usize>(
        simd: S,
        bits: &[[u8; BATCH]; 8],
        first: usize,
    ) -> [(u8x16<S>, u8x16<S>); G] {
        let mut tables = [(u8x16::splat(simd, 0), u8x16::splat(simd, 0)); G];
        for (g, table) in tables.iter_mut().enumerate() {
            let [lo, hi] = [0, 4].map(|k| u8x16::splat(simd, bits[k][first + g]));
            *table = (lo, hi);
        }
        tables
    }

    fn simple_lookup<S: Simd, V: SimdInt<S, Element = u8, ByteVector = V>>(
        x_lo: V,
        x_hi: V,
        lo: V,
        hi: V,
    ) -> V {
        (x_lo & lo) ^ (x_hi & hi)
    }

    /// The product of `x` with scalar `FIRST + g` under these replacements.
    fn simple_product(bits: &[[u8; BATCH]; 8], g: usize, x: u8) -> u8 {
        (x & 0xf & bits[0][FIRST + g]) ^ ((x >> 4) & bits[4][FIRST + g])
    }

    /// [`simple_tables`] as stored, with the two bytes that make up each.
    fn any_simple_stored_tables<const N: usize>() -> ([Table; N], [[u8; 2]; N]) {
        let bytes: [[u8; 2]; N] = kani::any();
        (bytes.map(|pair| pair.map(|x| [x; BLOCK])), bytes)
    }

    /// The product of `x` with a scalar from [`any_simple_stored_tables`].
    fn simple_stored_product([lo, hi]: [u8; 2], x: u8) -> u8 {
        (x & 0xf & lo) ^ ((x >> 4) & hi)
    }

    /// Checks [`kernel_many`] for vectors of `LEN` bytes.
    fn check_kernel_many<const LEN: usize>() {
        let before: [u8; LEN] = kani::any();
        let a: [[u8; LEN]; G] = kani::any();
        let (tables, scalars) = any_simple_stored_tables::<G>();

        let mut after = before;
        kernel_many(Fallback::new(), &mut after, a.as_flattened(), &tables);

        let i = any_below(LEN);
        let want = (0..G).fold(before[i], |r, g| {
            r ^ simple_stored_product(scalars[g], a[g][i])
        });
        assert_eq!(after[i], want);
    }

    /// Checks [`kernel_triangle`] for two rows of vectors of `LEN` bytes.
    fn check_kernel_triangle<const LEN: usize>() {
        let before: [[u8; LEN]; 2] = kani::any();
        let a: [[u8; LEN]; 3] = kani::any();
        let (tables, scalars) = any_simple_stored_tables::<2>();

        let mut after = before;
        let accs = after.as_flattened_mut();
        kernel_triangle(Fallback::new(), accs, LEN, a.as_flattened(), &tables);

        let i = any_below(LEN);
        let product = |g: usize, entry: usize| simple_stored_product(scalars[g], a[entry][i]);
        assert_eq!(after[0][i], before[0][i] ^ product(0, 0) ^ product(1, 1));
        assert_eq!(after[1][i], before[1][i] ^ product(1, 2));
    }

    /// Checks [`kernel_each`] for vectors of `LEN` bytes. Bytes around the
    /// vectors must not change.
    fn check_kernel_each<const LEN: usize>() {
        const START: usize = 2;
        const STRIDE: usize = 20;
        const TOTAL: usize = START + G * STRIDE;

        let before: [u8; TOTAL] = kani::any();
        let a: [u8; LEN] = kani::any();
        let bits: [[u8; BATCH]; 8] = kani::any();

        let mut after = before;
        let mut accs = after[START..].chunks_mut(STRIDE);
        kernel_each::<_, G>(Fallback::new(), &mut accs, &a, &bits, FIRST);

        let i = any_below(TOTAL);
        let want = (0..G).fold(before[i], |r, g| {
            let start = START + g * STRIDE;
            if (start..start + LEN).contains(&i) {
                r ^ simple_product(&bits, g, a[i - start])
            } else {
                r
            }
        });
        assert_eq!(after[i], want);
    }

    /// What [`kernel_each`] relies on, whatever the address.
    #[kani::proof]
    fn unaligned_head_is_within_first_block() {
        let buffer = [0; 3 * BLOCK];
        let (start, len) = (any_below(BLOCK), any_below(2 * BLOCK + 1));
        let head = unaligned_head(&buffer[start..][..len]);
        assert!(head < BLOCK && (head == 0 || len >= BLOCK));
    }

    macro_rules! proofs {
        ($($name:ident: $len:literal;)*) => {$(
            mod $name {
                use super::*;

                #[kani::proof]
                #[kani::unwind(21)]
                fn kernel_is_bytewise() {
                    check_kernel::<$len>();
                }

                #[kani::proof]
                #[kani::unwind(21)]
                #[kani::stub(lookup, simple_lookup)]
                fn kernel_many_is_bytewise() {
                    check_kernel_many::<$len>();
                }

                #[kani::proof]
                #[kani::unwind(21)]
                #[kani::stub(lookup, simple_lookup)]
                fn kernel_triangle_is_bytewise() {
                    check_kernel_triangle::<$len>();
                }
            }
        )*};
    }

    proofs! {
        short: 3;
        block: 16;
        block_and_tail: 19;
    }

    /// Two passes over the accumulator, the second with overlapping vectors.
    #[kani::proof]
    #[kani::unwind(21)]
    #[kani::stub(lookup, simple_lookup)]
    fn kernel_many_is_bytewise_in_passes() {
        check_kernel_many::<{ SUMS * BLOCK + 3 }>();
    }

    /// Proofs for a given result of [`unaligned_head`]. Kani does not resolve
    /// addresses, which would make the number of blocks appear unbounded.
    macro_rules! proofs_with_head {
        ($($name:ident: $len:literal, $head:literal;)*) => {$(
            mod $name {
                use super::*;

                fn head(_: &[u8]) -> usize {
                    $head
                }

                #[kani::proof]
                #[kani::unwind(21)]
                #[kani::stub(unaligned_head, head)]
                #[kani::stub(tables, simple_tables)]
                #[kani::stub(lookup, simple_lookup)]
                fn kernel_each_is_bytewise() {
                    check_kernel_each::<$len>();
                }
            }
        )*};
    }

    proofs_with_head! {
        each_short: 3, 0;
        each_block: 16, 0;
        each_block_and_tail: 19, 0;
        each_head_and_tail: 16, 5;
        each_head_block_and_tail: 19, 1;
        each_head_and_block: 19, 3;
        each_head_and_long_tail: 19, 4;
    }
}
