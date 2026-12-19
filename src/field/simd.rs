//! SIMD kernels for [`Gf16`] and [`Gf256`], and the one place that chooses
//! among them.
//!
//! The backends, in the order that the dispatchers below try them:
//!
//! - `pmull`: carry-less products (PMULL) for GF(256), on AArch64.
//! - `pmul`: carry-less products (PMUL) for GF(16), mostly to build tables for
//!   `shuffle` and `rows`, on AArch64.
//! - `gfni`: the Galois field instructions of x86 (GFNI), which fearless_simd
//!   enables only with its `Avx512` level; `affine` builds their matrices.
//! - Table lookups in 16-byte tables, generic over the NEON, AVX2, SSE4.2 and
//!   WebAssembly SIMD 128 levels of fearless_simd: `shuffle` multiplies
//!   vectors by scalars, `rows` multiplies rows of vectors by the same
//!   scalars, and `select` sums rows selected by masks.
//!
//! A backend declines, by returning `false` with its output unchanged, if
//! the CPU lacks its instructions or it does not handle the lengths. If all
//! decline, the caller uses portable code. Where a backend does not exist, a
//! stub that always declines stands in for it.
//!
//! [`Gf16`]: super::Gf16
//! [`Gf256`]: super::Gf256

use super::{BinaryField, check_triangle, quadratic_form};
use crate::secret::SecretBytes;

/// Items for targets with table kernels: those where fearless_simd has NEON,
/// AVX2, SSE4.2 or WebAssembly SIMD 128, as Cargo.toml lists them.
macro_rules! with_tables {
    ($($item:item)*) => {$(
        #[cfg(all(
            feature = "simd",
            any(
                target_arch = "aarch64",
                target_arch = "x86",
                target_arch = "x86_64",
                all(target_arch = "wasm32", target_feature = "simd128")
            )
        ))]
        $item
    )*};
}

/// Items for the other targets.
macro_rules! without_tables {
    ($($item:item)*) => {$(
        #[cfg(not(all(
            feature = "simd",
            any(
                target_arch = "aarch64",
                target_arch = "x86",
                target_arch = "x86_64",
                all(target_arch = "wasm32", target_feature = "simd128")
            )
        )))]
        $item
    )*};
}

with_tables! {
    use fearless_simd::Level;

    /// Bytes in a shuffle table and in the narrowest vector.
    const BLOCK: usize = 16;

    /// The instruction sets that the CPU supports: detected at run time with
    /// `std`, else those enabled at compile time.
    #[inline(always)]
    fn level() -> Level {
        #[cfg(feature = "std")]
        return Level::new();
        #[cfg(not(feature = "std"))]
        Level::baseline()
    }

    /// Evaluates `$body` with `$simd` bound to the best instruction set with
    /// constant-time byte shuffles: NEON, AVX2, SSE4.2 or WebAssembly SIMD 128.
    /// Yields whether there is one.
    macro_rules! with_constant_time_shuffle {
        (|$simd:ident| $body:expr) => {
            'dispatch: {
                let level = $crate::field::simd::level();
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
}

// Plain integer code, tested on every target.
#[cfg(any(
    test,
    all(
        feature = "simd",
        any(target_arch = "x86", target_arch = "x86_64"),
        not(kani)
    )
))]
mod affine;
#[cfg(all(
    feature = "simd",
    any(target_arch = "x86", target_arch = "x86_64"),
    not(kani)
))]
mod gfni;
#[cfg(all(feature = "simd", target_arch = "aarch64", not(kani)))]
mod pmul;
#[cfg(all(feature = "simd", target_arch = "aarch64", not(kani)))]
mod pmull;

with_tables! {
    mod rows;
    mod select;
    mod shuffle;
}

without_tables! {
    use self::unsupported::{self as rows, self as select, self as shuffle};
}

/// Scalars whose bit products are computed together.
const BATCH: usize = 16;

/// What the kernels need to know about a field beyond [`BinaryField`]. Only
/// [`Gf16`](super::Gf16) and [`Gf256`](super::Gf256) implement it.
pub(super) trait Field: BinaryField + gfni::Gfni {
    /// Whether `pmull` multiplies in the field, which it does modulo the
    /// polynomial of GF(256).
    const PMULL: bool;

    /// Whether `pmul` multiplies in the field, which it does modulo the
    /// polynomial of GF(16).
    const PMUL: bool;

    /// The products of `scalar` with each bit of a byte, from the least
    /// significant, for table lookups.
    fn bit_products(scalar: u8) -> [u8; 8];

    /// [`bit_products`](Self::bit_products) of several scalars: entry `[k][i]`
    /// is the product of `scalars[i]` with bit `k`.
    fn bit_products_of_each<const N: usize>(scalars: [u8; N]) -> [[u8; N]; 8];
}

/// Whether [`Gf256`](super::Gf256) multiplies with carry-less products, rather
/// than table lookups, in [`BinaryField::mul_add_rows`]. GFNI, which x86
/// detects at run time, does not count.
pub(crate) const CARRY_LESS: bool = pmull::SUPPORTED;

/// [`BinaryField::mul_add`], or `false` if every backend declines.
#[inline(always)]
pub(super) fn mul_add<F: Field>(acc: &mut [u8], a: &[u8], scalar: u8) -> bool {
    (F::PMULL && pmull::mul_add(acc, a, scalar))
        || (F::PMUL && pmul::mul_add(acc, a, scalar))
        || gfni::mul_add::<F>(acc, a, scalar)
        || shuffle::mul_add(acc, a, || F::bit_products(scalar))
}

/// [`BinaryField::mul_add_many`], or `false` if every backend declines.
#[inline(always)]
pub(super) fn mul_add_many<F: Field>(acc: &mut [u8], a: &[u8], scalars: &[u8]) -> bool {
    (F::PMULL && pmull::mul_add_many(acc, a, scalars))
        || (F::PMUL && pmul::mul_add_many(acc, a, scalars))
        || gfni::mul_add_many::<F>(acc, a, scalars)
        || shuffle::mul_add_many(acc, a, scalars, F::bit_products_of_each)
}

/// [`BinaryField::mul_add_triangle`], or `false` if every backend declines.
#[inline(always)]
pub(super) fn mul_add_triangle<F: Field>(accs: &mut [u8], a: &[u8], scalars: &[u8]) -> bool {
    (F::PMULL && pmull::mul_add_triangle(accs, a, scalars))
        || (F::PMUL && pmul::mul_add_triangle(accs, a, scalars))
        || gfni::mul_add_triangle::<F>(accs, a, scalars)
        || shuffle::mul_add_triangle(accs, a, scalars, F::bit_products_of_each)
}

/// [`BinaryField::mul_add_each`], or `false` if every backend declines.
#[inline(always)]
pub(super) fn mul_add_each<F: Field>(
    accs: &mut [u8],
    stride: usize,
    a: &[u8],
    scalars: &[u8],
) -> bool {
    (F::PMULL && pmull::mul_add_each(accs, stride, a, scalars))
        || (F::PMUL && pmul::mul_add_each(accs, stride, a, scalars))
        || gfni::mul_add_each::<F>(accs, stride, a, scalars)
        || shuffle::mul_add_each(accs, stride, a, scalars, F::bit_products_of_each)
}

/// Whether [`mul_add_matrix`] beats [`BinaryField::mul_add_each`] for vectors of
/// `len` bytes over [`Gf256`](super::Gf256).
///
/// The bounds are for deriving keys on an Apple M3 Max. With `asm`, all lengths
/// tried from 32 bytes on gain, and those of 24 and 16 lose 5%. Without, the 45
/// bytes of `UovIp` gain 3 to 16%, and the 72 of `UovIII` lose 12%. Other CPUs,
/// which were not measured, use it only with `asm`.
#[inline(always)]
pub(super) const fn sums_matrices(len: usize) -> bool {
    pmull::SUPPORTED
        && if cfg!(feature = "asm") {
            len >= 32
        } else {
            cfg!(target_vendor = "apple") && len >= 45 && len <= 48
        }
}

/// [`mul_add_matrix`](super::mul_add_matrix) for [`Gf256`](super::Gf256), or
/// `false` if no backend has it.
pub(super) use self::pmull::mul_add_matrix;

/// [`BinaryField::mul_add_rows`].
///
/// The rows can only be taken once, so the first backend that runs decides
/// alone: `pmull` or `pmul` for their field, which replace `rows`, then GFNI
/// if the CPU has it. All decline the same lengths.
#[inline(always)]
pub(super) fn mul_add_rows<'a, F: Field>(
    accs: &mut [u8],
    len: usize,
    rows: impl Iterator<Item = &'a [u8]>,
    scalars: &[u8],
) -> bool {
    if F::PMULL && CARRY_LESS {
        return pmull::mul_add_rows(accs, len, rows, scalars);
    }
    if F::PMUL && pmul::SUPPORTED {
        return pmul::mul_add_rows(accs, len, rows, scalars);
    }
    if gfni::available() {
        return gfni::mul_add_rows::<F>(accs, len, rows, scalars);
    }
    rows::mul_add_rows(accs, len, rows, scalars, F::bit_products_of_each)
}

/// [`BinaryField::mul_add_quadratic_form`], which never declines.
#[inline(always)]
pub(super) fn mul_add_quadratic_form<F: Field>(acc: &mut [u8], a: &[u8], x: &[u8]) {
    // Carry-less products of the triangle beat products by rows whatever the
    // overrun that `quadratic_form` weighs: by 11% for `UovIp` and 9% for
    // `UovIII` on an Apple M3 Max.
    if F::PMULL && CARRY_LESS {
        let len = acc.len();
        check_triangle(x.len() * len, a, x);
        let mut products = SecretBytes::zeros(x.len() * len);
        if pmull::mul_add_triangle(&mut products, a, x) {
            F::mul_add_many(acc, &products, x);
            return;
        }
    }
    // With GFNI, products by rows store every product, and the triangle wastes
    // the overrun: an estimate finds them even, so the rule of
    // `quadratic_form` stays, unmeasured.
    quadratic_form::<F>(acc, a, x, |a_x| mul_add_triangle::<F>(a_x, a, x));
}

/// Adds the `rows` whose mask is `0xff`, rather than 0, to `acc`, or returns
/// `false` without table lookups.
pub(super) use self::select::add_selected;

/// Stands in for `pmul` too, whose functions have the same signatures.
#[cfg(not(all(feature = "simd", target_arch = "aarch64", not(kani))))]
use self::pmull as pmul;

/// Stands in for `pmull` off aarch64 or without the `simd` feature, and under
/// Kani, which does not model the instructions.
#[cfg(not(all(feature = "simd", target_arch = "aarch64", not(kani))))]
mod pmull {
    pub(super) const SUPPORTED: bool = false;

    #[inline(always)]
    pub(super) fn mul_add(_: &mut [u8], _: &[u8], _: u8) -> bool {
        false
    }

    #[inline(always)]
    pub(super) fn mul_add_many(_: &mut [u8], _: &[u8], _: &[u8]) -> bool {
        false
    }

    #[inline(always)]
    pub(super) fn mul_add_triangle(_: &mut [u8], _: &[u8], _: &[u8]) -> bool {
        false
    }

    #[inline(always)]
    pub(super) fn mul_add_each(_: &mut [u8], _: usize, _: &[u8], _: &[u8]) -> bool {
        false
    }

    #[inline(always)]
    pub(in crate::field) fn mul_add_matrix(_: &mut [u8], _: usize, _: &[u8], _: &[u8]) -> bool {
        false
    }

    #[inline(always)]
    pub(super) fn mul_add_rows<'a>(
        _: &mut [u8],
        _: usize,
        _: impl Iterator<Item = &'a [u8]>,
        _: &[u8],
    ) -> bool {
        false
    }
}

/// Stands in for `gfni` off x86 or without the `simd` feature, and under
/// Kani, which does not model the instructions.
#[cfg(not(all(
    feature = "simd",
    any(target_arch = "x86", target_arch = "x86_64"),
    not(kani)
)))]
mod gfni {
    /// Fields that GFNI multiplies.
    pub(in crate::field) trait Gfni {}

    impl Gfni for crate::field::Gf16 {}
    impl Gfni for crate::field::Gf256 {}

    #[inline(always)]
    pub(super) fn available() -> bool {
        false
    }

    #[inline(always)]
    pub(super) fn mul_add<F: Gfni>(_: &mut [u8], _: &[u8], _: u8) -> bool {
        false
    }

    #[inline(always)]
    pub(super) fn mul_add_many<F: Gfni>(_: &mut [u8], _: &[u8], _: &[u8]) -> bool {
        false
    }

    #[inline(always)]
    pub(super) fn mul_add_triangle<F: Gfni>(_: &mut [u8], _: &[u8], _: &[u8]) -> bool {
        false
    }

    #[inline(always)]
    pub(super) fn mul_add_each<F: Gfni>(_: &mut [u8], _: usize, _: &[u8], _: &[u8]) -> bool {
        false
    }

    #[inline(always)]
    pub(super) fn mul_add_rows<'a, F: Gfni>(
        _: &mut [u8],
        _: usize,
        _: impl Iterator<Item = &'a [u8]>,
        _: &[u8],
    ) -> bool {
        false
    }
}

#[cfg(not(all(
    feature = "simd",
    any(
        target_arch = "aarch64",
        target_arch = "x86",
        target_arch = "x86_64",
        all(target_arch = "wasm32", target_feature = "simd128")
    )
)))]
/// Stands in for `rows`, `select` and `shuffle` on targets without table
/// lookups.
mod unsupported {
    use super::BATCH;

    #[inline(always)]
    pub(in crate::field) fn add_selected(_: &mut [u8], _: &[u8], _: &[u8]) -> bool {
        false
    }

    #[inline(always)]
    pub(super) fn mul_add(_: &mut [u8], _: &[u8], _: impl FnOnce() -> [u8; 8]) -> bool {
        false
    }

    #[inline(always)]
    pub(super) fn mul_add_many(
        _: &mut [u8],
        _: &[u8],
        _: &[u8],
        _: impl Fn([u8; BATCH]) -> [[u8; BATCH]; 8],
    ) -> bool {
        false
    }

    #[inline(always)]
    pub(super) fn mul_add_triangle(
        _: &mut [u8],
        _: &[u8],
        _: &[u8],
        _: impl Fn([u8; BATCH]) -> [[u8; BATCH]; 8],
    ) -> bool {
        false
    }

    #[inline(always)]
    pub(super) fn mul_add_each(
        _: &mut [u8],
        _: usize,
        _: &[u8],
        _: &[u8],
        _: impl Fn([u8; BATCH]) -> [[u8; BATCH]; 8],
    ) -> bool {
        false
    }

    #[inline(always)]
    pub(super) fn mul_add_rows<'a>(
        _: &mut [u8],
        _: usize,
        _: impl Iterator<Item = &'a [u8]>,
        _: &[u8],
        _: impl Fn([u8; BATCH]) -> [[u8; BATCH]; 8],
    ) -> bool {
        false
    }
}
