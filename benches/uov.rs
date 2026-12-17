use std::{convert::Infallible, hint::black_box};

use criterion::{Criterion, criterion_group, criterion_main};
use uov_crypto::{
    CompactSigningKey, CompressedSigningKey, Params, UovIII, UovIp, UovIs, UovV,
    shake::{
        Shake256, Shake256Reader,
        digest::{ExtendableOutput, XofReader},
    },
    signature::{
        RandomizedSigner, Verifier,
        rand_core::{TryCryptoRng, TryRng},
    },
};

/// A generator with a fixed seed. Key generation and signing retry on some
/// random inputs, so runs are only comparable when they draw the same ones.
/// Each benchmark starts its own, so that it does not depend on the others.
struct FixedRng(Shake256Reader);

impl FixedRng {
    fn new() -> Self {
        Self(Shake256::default().finalize_xof())
    }
}

impl TryRng for FixedRng {
    type Error = Infallible;

    fn try_next_u32(&mut self) -> Result<u32, Infallible> {
        let mut bytes = [0; 4];
        self.0.read(&mut bytes);
        Ok(u32::from_le_bytes(bytes))
    }

    fn try_next_u64(&mut self) -> Result<u64, Infallible> {
        let mut bytes = [0; 8];
        self.0.read(&mut bytes);
        Ok(u64::from_le_bytes(bytes))
    }

    fn try_fill_bytes(&mut self, dst: &mut [u8]) -> Result<(), Infallible> {
        self.0.read(dst);
        Ok(())
    }
}

impl TryCryptoRng for FixedRng {}

fn bench<P: Params>(c: &mut Criterion) {
    let rng = &mut FixedRng::new();
    let compact_key = CompactSigningKey::<P>::generate(rng);
    let (key, compact_verifying_key) = compact_key.expand_keypair();
    let verifying_key = compact_verifying_key.expand();
    let msg = [0x5a; 32];
    let signature = key.sign_with_rng(rng, &msg);

    let (compressed_key, compressed_verifying_key) =
        CompressedSigningKey::<P>::generate_keypair(rng);
    let compressed_signature = compressed_key.sign_with_rng(rng, &msg);

    let mut group = c.benchmark_group(P::NAME);
    group.sample_size(20);
    group.bench_function("keygen", |b| b.iter(|| compact_key.expand_keypair()));
    // Seed to key pair, as measured in the paper.
    let rng = &mut FixedRng::new();
    group.bench_function("keygen/public", |b| {
        b.iter(|| CompactSigningKey::<P>::generate(rng).verifying_key());
    });
    let rng = &mut FixedRng::new();
    group.bench_function("keygen/public/compressed", |b| {
        b.iter(|| CompressedSigningKey::<P>::generate_keypair(rng));
    });
    let rng = &mut FixedRng::new();
    group.bench_function("sign/compressed", |b| {
        b.iter(|| compressed_key.sign_with_rng(rng, black_box(&msg)));
    });
    group.bench_function("verify/compressed", |b| {
        b.iter(|| {
            compressed_verifying_key.verify(black_box(&msg), black_box(&compressed_signature))
        });
    });
    let rng = &mut FixedRng::new();
    group.bench_function("sign", |b| {
        b.iter(|| key.sign_with_rng(rng, black_box(&msg)));
    });
    let rng = &mut FixedRng::new();
    group.bench_function("sign/compact", |b| {
        b.iter(|| compact_key.sign_with_rng(rng, black_box(&msg)));
    });
    group.bench_function("verify", |b| {
        b.iter(|| verifying_key.verify(black_box(&msg), &signature));
    });
    group.bench_function("verify/compact", |b| {
        b.iter(|| compact_verifying_key.verify(black_box(&msg), &signature));
    });
}

criterion_group!(
    benches,
    bench::<UovIp>,
    bench::<UovIs>,
    bench::<UovIII>,
    bench::<UovV>
);
criterion_main!(benches);
