# uov-crypto

Generic, modular [UOV] (Unbalanced Oil and Vinegar) signatures in safe Rust.

- All four parameter sets and all three key formats of the NIST round-3
  submission, byte-compatible with the [reference implementation][pqov].
- Optional [compressed public keys][compression], 3.4%–6.9% smaller, with the same signatures, signing and verification.
- The field, dimensions, hash and public-key expander are all pluggable.
- Implements the RustCrypto [`signature`] traits.
- `no_std` without default features (requires `alloc`).
- No `unsafe` code: `#![forbid(unsafe_code)]`, unless the `asm` feature is on.

> **Warning:** This crate has not been audited. UOV is a candidate in NIST's
> standardization process and its parameters may still change.

## Parameter sets

Sizes in bytes. A compact signing key is always 32 bytes.

| Type     | Level | Field   | Signature | Compact verifying key | Expanded verifying key | Expanded signing key |
|----------|------:|---------|----------:|----------------------:|-----------------------:|---------------------:|
| `UovIp`  |     1 | GF(256) |       135 |                46,591 |                321,300 |              278,087 |
| `UovIs`  |     1 | GF(16)  |        96 |                66,576 |                412,160 |              348,704 |
| `UovIII` |     3 | GF(256) |       209 |               189,232 |              1,347,912 |            1,167,440 |
| `UovV`   |     5 | GF(256) |       275 |               446,992 |              3,232,320 |            2,801,024 |

## Key formats

The variants in the specification differ only in which keys are stored
expanded, so here they are types rather than separate schemes. Signatures are
interchangeable between them.

| Variant   | Signing key          | Verifying key          |
|-----------|----------------------|------------------------|
| classic   | `ExpandedSigningKey` | `ExpandedVerifyingKey` |
| pkc       | `ExpandedSigningKey` | `CompactVerifyingKey`  |
| pkc+skc   | `CompactSigningKey`  | `CompactVerifyingKey`  |

## Compressed public keys

`CompressedSigningKey` and `CompressedVerifyingKey` implement the key
generation of [Beullens, *Compressing UOV/MAYO Public Keys for Free*][compression].
The public seed expands not only `P1` and `P2` but also `N` targets, and key generation picks the oil space column by column so that the first `min((j - 1) m, v)` coordinates of column `j` of `P3` hit those targets. Those coordinates are then recomputed rather than stored.

The scheme is **not** the round-3 one, and its keys are not interchangeable with the compact ones: a compressed verifying key cannot verify under `CompactVerifyingKey`, though the signatures themselves are the same objects.
Signing and verification run the same algorithms; only key generation and the key encodings change.

| Type     | Verifying key | Compressed | Saved | Compressed signing key |
|----------|--------------:|-----------:|------:|-----------------------:|
| `UovIp`  |        46,591 |     43,364 |  6.9% |                  3,362 |
| `UovIs`  |        66,576 |     63,568 |  4.5% |                  3,104 |
| `UovIII` |       189,232 |    180,690 |  4.5% |                  8,744 |
| `UovV`   |       446,992 |    431,574 |  3.4% |                 15,680 |

The secret key grows because it stores the oil space: recovering it from the seed means redoing the linear algebra of key generation. Key generation is also slower — on the portable build by 25% (`UovIp`), 23% (`UovIs`), 12% (`UovIII`) and 7% (`UovV`), measured as seed to key pair; the paper reports 6%–11% against a vectorized baseline, which spends proportionally less of its time outside the solves.

## Features

`simd` and `std` are on by default. For `no_std` targets, turn default features off, and `simd` back on if it helps there:

```toml
uov-crypto = { version = "0.1", default-features = false, features = ["simd"] }
```

- `simd`: multiplies with byte shuffles, through [`fearless_simd`]. Uses the
  instruction sets enabled at compile time, so it works without `std`. On
  AArch64, GF(256) also sums carry-less products (PMULL). On x86 CPUs with
  AVX-512 and GFNI (Intel Xeon from Ice Lake on, AMD Zen 4 and later),
  multiplication uses the GFNI instructions instead of shuffles. CPUs with GFNI
  but not AVX-512, such as Intel Alder Lake and Raptor Lake, keep the shuffles,
  because `fearless_simd` enables GFNI only with its AVX-512 level. On
  WebAssembly, build with `-C target-feature=+simd128` to use SIMD 128.
- `std`: with `simd`, also detects SSE4.2, AVX2 and AVX-512 with GFNI at run time on x86. Not needed on AArch64, where NEON is always on.
- `asm`: on AArch64, adds carry-less products with inline assembly, in an order
  and with registers that let Apple cores fuse each PMULL with the addition
  after it. Key generation, signing and verification over GF(256) get faster;
  results do not change. Its one `unsafe` block uses only registers, and
  `#![deny(unsafe_code)]` covers the rest of the crate. Implies `simd`, and does
  nothing on other architectures.
- `parallel`: expands large signing keys, and derives their verifying keys, on several threads with [`rayon`]. Implies `std`.

Work in `parallel` runs on the current `rayon` thread pool; use `ThreadPool::install` to limit the threads.

## Benchmarks

Median times on an Apple M3 Max (NEON) with Rust 1.100, for 32-byte messages. Run `cargo bench` to reproduce them.

Default features, one thread, in microseconds:

| Operation                     | `UovIp` | `UovIs` | `UovIII` | `UovV` |
|-------------------------------|--------:|--------:|---------:|-------:|
| Key generation                |     279 |     419 |    1,390 |  4,237 |
| Key generation (compressed)   |     377 |     655 |    1,706 |  5,063 |
| Key expansion                 |     398 |     588 |    1,956 |  6,174 |
| Signing (expanded key)        |    11.4 |    20.1 |     35.5 |   75.5 |
| Signing (compact key)         |    45.9 |    74.9 |      160 |    355 |
| Signing (compressed key)      |    42.2 |    72.4 |      152 |    340 |
| Verification (expanded key)   |     7.0 |    10.0 |     27.3 |   58.8 |
| Verification (compact key)    |    29.5 |    37.4 |      110 |    247 |
| Verification (compressed key) |    34.4 |    43.2 |      116 |    264 |

Key generation goes from a fresh seed to the key pair. Key expansion derives the expanded signing key and the compact verifying key from a compact signing key; it pays off after 11 to 22 signatures.

Speedup from `simd` over the portable build (`default-features = false`):

| Operation                     | `UovIp` | `UovIs` | `UovIII` | `UovV` |
|-------------------------------|--------:|--------:|---------:|-------:|
| Key generation                |    4.9x |    3.2x |     6.4x |   6.6x |
| Key expansion                 |    5.1x |    3.2x |     6.5x |   6.5x |
| Signing (expanded key)        |    3.7x |    1.7x |     4.4x |   4.7x |
| Signing (compact key)         |    3.2x |    1.5x |     3.0x |   2.5x |
| Verification (expanded key)   |    2.4x |    1.2x |     1.5x |   1.2x |

Key expansion with `parallel`, in microseconds:

| Threads | `UovIp` | `UovIs` | `UovIII` | `UovV` |
|---------|--------:|--------:|---------:|-------:|
| 1       |     397 |     597 |    2,044 |  6,587 |
| 8       |     394 |     598 |      903 |  1,800 |
| Speedup |    1.0x |    1.0x |     2.3x |   3.7x |

`UovIp` and `UovIs` keys are too small to gain from threads and stay on the calling one, as do signing and verification with expanded keys.

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT) at your option.

[compression]: https://eprint.iacr.org/2026/3081
[UOV]: https://csrc.nist.gov/projects/pqc-dig-sig/round-3-additional-signatures
[pqov]: https://github.com/pqov/pqov
[`fearless_simd`]: https://docs.rs/fearless_simd
[`rayon`]: https://docs.rs/rayon
[`signature`]: https://docs.rs/signature
