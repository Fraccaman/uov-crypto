//! Accelerated kernels, or stubs on targets without them: NEON, AVX2, SSE4.2
//! and WebAssembly SIMD 128.
//!
//! Kernels return whether they did the work. If not, `acc` is unchanged and
//! the caller must use portable code.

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
pub(super) mod gfni;
#[cfg(all(feature = "simd", target_arch = "aarch64", not(kani)))]
pub(super) mod pmull;
#[cfg(all(
    feature = "simd",
    any(
        target_arch = "aarch64",
        target_arch = "x86",
        target_arch = "x86_64",
        all(target_arch = "wasm32", target_feature = "simd128")
    )
))]
mod rows;
#[cfg(all(
    feature = "simd",
    any(
        target_arch = "aarch64",
        target_arch = "x86",
        target_arch = "x86_64",
        all(target_arch = "wasm32", target_feature = "simd128")
    )
))]
mod select;
#[cfg(all(
    feature = "simd",
    any(
        target_arch = "aarch64",
        target_arch = "x86",
        target_arch = "x86_64",
        all(target_arch = "wasm32", target_feature = "simd128")
    )
))]
mod shuffle;

#[cfg(all(
    feature = "simd",
    any(
        target_arch = "aarch64",
        target_arch = "x86",
        target_arch = "x86_64",
        all(target_arch = "wasm32", target_feature = "simd128")
    )
))]
pub(super) use self::rows::mul_add_rows;
#[cfg(all(
    feature = "simd",
    any(
        target_arch = "aarch64",
        target_arch = "x86",
        target_arch = "x86_64",
        all(target_arch = "wasm32", target_feature = "simd128")
    )
))]
pub(super) use self::select::add_selected;
#[cfg(all(
    feature = "simd",
    any(
        target_arch = "aarch64",
        target_arch = "x86",
        target_arch = "x86_64",
        all(target_arch = "wasm32", target_feature = "simd128")
    )
))]
pub(super) use self::shuffle::{mul_add, mul_add_each, mul_add_many, mul_add_triangle};

#[cfg(not(all(
    feature = "simd",
    any(
        target_arch = "aarch64",
        target_arch = "x86",
        target_arch = "x86_64",
        all(target_arch = "wasm32", target_feature = "simd128")
    )
)))]
pub(super) use self::unsupported::{
    add_selected, mul_add, mul_add_each, mul_add_many, mul_add_rows, mul_add_triangle,
};

/// GF(256) kernels with carry-less products, which only aarch64 has. Kani does
/// not model the instructions.
#[cfg(not(all(feature = "simd", target_arch = "aarch64", not(kani))))]
pub(super) mod pmull {
    pub(in crate::field) const SUPPORTED: bool = false;

    #[inline(always)]
    pub(in crate::field) fn mul_add(_: &mut [u8], _: &[u8], _: u8) -> bool {
        false
    }

    #[inline(always)]
    pub(in crate::field) fn mul_add_many(_: &mut [u8], _: &[u8], _: &[u8]) -> bool {
        false
    }

    #[inline(always)]
    pub(in crate::field) fn mul_add_triangle(_: &mut [u8], _: &[u8], _: &[u8]) -> bool {
        false
    }

    #[inline(always)]
    pub(in crate::field) fn mul_add_each(_: &mut [u8], _: usize, _: &[u8], _: &[u8]) -> bool {
        false
    }

    #[inline(always)]
    pub(in crate::field) fn mul_add_rows<'a>(
        _: &mut [u8],
        _: usize,
        _: impl Iterator<Item = &'a [u8]>,
        _: &[u8],
    ) -> bool {
        false
    }
}

/// GF(256) and GF(16) kernels with GFNI, which only x86 has, and only with
/// AVX-512 as fearless_simd enables it. Kani does not model the instructions.
#[cfg(not(all(
    feature = "simd",
    any(target_arch = "x86", target_arch = "x86_64"),
    not(kani)
)))]
pub(super) mod gfni {
    /// Fields that GFNI multiplies.
    pub(in crate::field) trait Gfni {}

    impl Gfni for crate::field::Gf16 {}
    impl Gfni for crate::field::Gf256 {}

    #[inline(always)]
    pub(in crate::field) fn available() -> bool {
        false
    }

    #[inline(always)]
    pub(in crate::field) fn mul_add<F: Gfni>(_: &mut [u8], _: &[u8], _: u8) -> bool {
        false
    }

    #[inline(always)]
    pub(in crate::field) fn mul_add_many<F: Gfni>(_: &mut [u8], _: &[u8], _: &[u8]) -> bool {
        false
    }

    #[inline(always)]
    pub(in crate::field) fn mul_add_triangle<F: Gfni>(_: &mut [u8], _: &[u8], _: &[u8]) -> bool {
        false
    }

    #[inline(always)]
    pub(in crate::field) fn mul_add_each<F: Gfni>(
        _: &mut [u8],
        _: usize,
        _: &[u8],
        _: &[u8],
    ) -> bool {
        false
    }

    #[inline(always)]
    pub(in crate::field) fn mul_add_rows<'a, F: Gfni>(
        _: &mut [u8],
        _: usize,
        _: impl Iterator<Item = &'a [u8]>,
        _: &[u8],
    ) -> bool {
        false
    }
}

/// Scalars whose bit products are computed together.
const BATCH: usize = 16;

#[cfg(not(all(
    feature = "simd",
    any(
        target_arch = "aarch64",
        target_arch = "x86",
        target_arch = "x86_64",
        all(target_arch = "wasm32", target_feature = "simd128")
    )
)))]
mod unsupported {
    use super::BATCH;

    #[inline(always)]
    pub(in crate::field) fn add_selected(_: &mut [u8], _: &[u8], _: &[u8]) -> bool {
        false
    }

    #[inline(always)]
    pub(in crate::field) fn mul_add(_: &mut [u8], _: &[u8], _: impl FnOnce() -> [u8; 8]) -> bool {
        false
    }

    #[inline(always)]
    pub(in crate::field) fn mul_add_many(
        _: &mut [u8],
        _: &[u8],
        _: &[u8],
        _: impl Fn([u8; BATCH]) -> [[u8; BATCH]; 8],
    ) -> bool {
        false
    }

    #[inline(always)]
    pub(in crate::field) fn mul_add_triangle(
        _: &mut [u8],
        _: &[u8],
        _: &[u8],
        _: impl Fn([u8; BATCH]) -> [[u8; BATCH]; 8],
    ) -> bool {
        false
    }

    #[inline(always)]
    pub(in crate::field) fn mul_add_each(
        _: &mut [u8],
        _: usize,
        _: &[u8],
        _: &[u8],
        _: impl Fn([u8; BATCH]) -> [[u8; BATCH]; 8],
    ) -> bool {
        false
    }

    #[inline(always)]
    pub(in crate::field) fn mul_add_rows<'a>(
        _: &mut [u8],
        _: usize,
        _: impl Iterator<Item = &'a [u8]>,
        _: &[u8],
        _: impl Fn([u8; BATCH]) -> [[u8; BATCH]; 8],
    ) -> bool {
        false
    }
}
