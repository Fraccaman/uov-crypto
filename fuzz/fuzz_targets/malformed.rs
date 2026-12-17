//! Feeds arbitrary encodings to every type, which must not panic.

#![no_main]

use arbitrary::Arbitrary;
use libfuzzer_sys::fuzz_target;
use uov_crypto::{
    CompactSigningKey, CompactVerifyingKey, CompressedSigningKey, CompressedVerifyingKey,
    ExpandedSigningKey, ExpandedVerifyingKey, Params, Signature, Sizes,
    signature::{RandomizedSigner, Verifier},
};
use uov_crypto_fuzz::{
    SeededRng,
    params::{ToyGf4, ToyGf16, ToyGf256},
    stretch,
};

#[derive(Arbitrary, Debug)]
enum ParameterSet {
    Gf4,
    Gf16,
    Gf256,
}

#[derive(Arbitrary, Debug)]
struct Input<'a> {
    params: ParameterSet,
    message: &'a [u8],
    signature: &'a [u8],
    key: &'a [u8],
}

/// Decodes `data` as is, which must fail unless the length is right, and
/// stretched to the right length, which must succeed.
fn decode<T, E>(data: &[u8], len: usize, from_bytes: impl Fn(&[u8]) -> Result<T, E>) -> T {
    assert_eq!(from_bytes(data).is_ok(), data.len() == len);
    match from_bytes(&stretch(data, len)) {
        Ok(decoded) => decoded,
        Err(_) => panic!("encodings of the right length are accepted"),
    }
}

fn check<P: Params>(input: &Input<'_>) {
    let &Input {
        message,
        signature,
        key,
        ..
    } = input;

    let signature = decode(signature, P::SIGNATURE_LEN, Signature::<P>::from_bytes);
    let expanded = decode(
        key,
        P::EXPANDED_VERIFYING_KEY_LEN,
        ExpandedVerifyingKey::<P>::from_bytes,
    );
    let _ = expanded.verify(message, &signature);
    let compact = decode(
        key,
        P::COMPACT_VERIFYING_KEY_LEN,
        CompactVerifyingKey::<P>::from_bytes,
    );
    let _ = compact.verify(message, &signature);
    let compressed = decode(
        key,
        P::COMPRESSED_VERIFYING_KEY_LEN,
        CompressedVerifyingKey::<P>::from_bytes,
    );
    let _ = compressed.verify(message, &signature);

    // Signing with a corrupted key may fail or give an invalid signature.
    let rng = &mut SeededRng::new(message);
    let expanded = decode(
        key,
        P::EXPANDED_SIGNING_KEY_LEN,
        ExpandedSigningKey::<P>::from_bytes,
    );
    let _ = expanded.try_sign_with_rng(rng, message);
    let _ = expanded.verifying_key();
    let _ = expanded.to_compact();
    let compressed = decode(
        key,
        P::COMPRESSED_SIGNING_KEY_LEN,
        CompressedSigningKey::<P>::from_bytes,
    );
    let _ = compressed.try_sign_with_rng(rng, message);
    let _ = compressed.verifying_key();
    let _ = compressed.expand_keypair();
    decode(key, P::SECRET_SEED_LEN, CompactSigningKey::<P>::from_bytes);
}

fuzz_target!(|input: Input<'_>| {
    match input.params {
        ParameterSet::Gf4 => check::<ToyGf4>(&input),
        ParameterSet::Gf16 => check::<ToyGf16>(&input),
        ParameterSet::Gf256 => check::<ToyGf256>(&input),
    }
});
