//! Data parallelism.

/// Calls `f` with the index and contents of each `len`-byte chunk of `data`;
/// the last may be shorter.
///
/// Uses several threads if `worthwhile` and the `parallel` feature is enabled.
pub(crate) fn for_each_chunk(
    data: &mut [u8],
    len: usize,
    worthwhile: bool,
    f: impl Fn(usize, &mut [u8]) + Send + Sync,
) {
    #[cfg(feature = "parallel")]
    if worthwhile {
        use rayon::prelude::*;

        // One chunk per task, so that slow cores do not delay an even split.
        data.par_chunks_mut(len)
            .enumerate()
            .with_max_len(1)
            .for_each(|(i, chunk)| f(i, chunk));
        return;
    }
    #[cfg(not(feature = "parallel"))]
    let _ = worthwhile;

    for (i, chunk) in data.chunks_mut(len).enumerate() {
        f(i, chunk);
    }
}
