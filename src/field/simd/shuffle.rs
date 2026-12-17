//! Split-nibble multiplication with in-register table lookups.
//!
//! Multiplication by a fixed scalar is linear, so the product of a byte is the
//! XOR of two lookups, one per nibble, in 16-byte tables. Only NEON, AVX2 and
//! SSE4.2 are supported.

use fearless_simd::{Level, Simd, SimdBase, SimdInt, u8x16};

use super::BATCH;
use crate::field::bit_mask;

/// Bytes in a shuffle table and in the narrowest vector.
const BLOCK: usize = 16;

/// Scalars accumulated per pass over `acc`, limited by the registers for their
/// tables.
const GROUP: usize = 4;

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
const TAIL_MASK: [u8; 2 * BLOCK] = {
    let mut mask = [0; 2 * BLOCK];
    let mut i = BLOCK;
    while i < 2 * BLOCK {
        mask[i] = 0xff;
        i += 1;
    }
    mask
};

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
            for (a, scalars) in a.chunks(BATCH * len).zip(scalars.chunks(BATCH)) {
                let mut batch = [0; BATCH];
                batch[..scalars.len()].copy_from_slice(scalars);
                let bits = bits(batch);

                let mut groups = a.chunks_exact(GROUP * len);
                let mut i = 0;
                for a in &mut groups {
                    kernel_many::<S, GROUP>(simd, acc, a, &bits, i);
                    i += GROUP;
                }
                for a in groups.remainder().chunks_exact(len) {
                    kernel_many::<S, 1>(simd, acc, a, &bits, i);
                    i += 1;
                }
            }
        },
    );
}

/// Adds the products of the blocks at byte `at` of each vector.
#[inline(always)]
fn accumulate<S: Simd, A: AsRef<[u8]>, const G: usize>(
    simd: S,
    mut acc: u8x16<S>,
    a: &[A; G],
    at: usize,
    tables: [(u8x16<S>, u8x16<S>); G],
) -> u8x16<S> {
    for (a, (lo, hi)) in a.iter().zip(tables) {
        acc ^= product(u8x16::from_slice(simd, &a.as_ref()[at..][..BLOCK]), lo, hi);
    }
    acc
}

/// Accumulates `G` vectors, whose scalars start at index `first` of `bits`.
#[inline(always)]
fn kernel_many<S: Simd, const G: usize>(
    simd: S,
    acc: &mut [u8],
    a: &[u8],
    bits: &[[u8; BATCH]; 8],
    first: usize,
) {
    let len = acc.len();
    let a: [&[u8]; G] = core::array::from_fn(|g| &a[g * len..][..len]);
    // Not `array::from_fn`, whose closures are not reliably inlined.
    let mut tables = [(u8x16::splat(simd, 0), u8x16::splat(simd, 0)); G];
    for (g, (lo, hi)) in tables.iter_mut().enumerate() {
        let (low, high) = bits.split_at(4);
        *lo = span(simd, low.iter().map(|m| m[first + g]));
        *hi = span(simd, high.iter().map(|m| m[first + g]));
    }

    let width = S::u8s::LEN;
    let mut at = 0;
    if width > BLOCK {
        let mut wide = [(S::u8s::splat(simd, 0), S::u8s::splat(simd, 0)); G];
        for (wide, (lo, hi)) in wide.iter_mut().zip(tables) {
            *wide = (S::u8s::block_splat(lo), S::u8s::block_splat(hi));
        }
        while at + width <= len {
            let acc = &mut acc[at..][..width];
            let mut r = S::u8s::from_slice(simd, acc);
            for (a, (lo, hi)) in a.iter().zip(wide) {
                r ^= product(S::u8s::from_slice(simd, &a[at..][..width]), lo, hi);
            }
            r.store_slice(acc);
            at += width;
        }
    }
    while at + BLOCK <= len {
        let acc = &mut acc[at..][..BLOCK];
        let r = u8x16::from_slice(simd, acc);
        accumulate(simd, r, &a, at, tables).store_slice(acc);
        at += BLOCK;
    }

    let rest = len - at;
    if rest == 0 {
        return;
    }
    if len >= BLOCK {
        // Redo the last block, masking out the bytes already done.
        let start = len - BLOCK;
        let zero = u8x16::splat(simd, 0);
        let x = accumulate(simd, zero, &a, start, tables);
        let mask = u8x16::from_slice(simd, &TAIL_MASK[rest..][..BLOCK]);
        let acc = &mut acc[start..][..BLOCK];
        (u8x16::from_slice(simd, acc) ^ (x & mask)).store_slice(acc);
    } else {
        let mut r = [0; BLOCK];
        r[..rest].copy_from_slice(acc);
        let padded: [[u8; BLOCK]; G] = core::array::from_fn(|g| {
            let mut x = [0; BLOCK];
            x[..rest].copy_from_slice(a[g]);
            x
        });
        accumulate(simd, u8x16::from_slice(simd, &r), &padded, 0, tables).store_slice(&mut r);
        acc.copy_from_slice(&r[..rest]);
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
fn product<S: Simd, V: SimdInt<S, Element = u8, ByteVector = V>>(x: V, lo: V, hi: V) -> V {
    lo.swizzle_dyn_within_blocks(x & 0x0f) ^ hi.swizzle_dyn_within_blocks(x >> 4)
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
