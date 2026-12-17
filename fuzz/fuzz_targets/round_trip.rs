//! Checks that all forms of a key agree, and that their signatures verify.

#![no_main]

use arbitrary::Arbitrary;
use libfuzzer_sys::fuzz_target;
use uov_crypto::{
    CompactSigningKey, CompressedSigningKey, Params, Signature, Sizes,
    signature::{MultipartVerifier, RandomizedMultipartSigner, Verifier},
};
use uov_crypto_fuzz::{
    SeededRng,
    params::{ToyGf4, ToyGf16, ToyGf256},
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
    seed: [u8; 32],
    rng_seed: [u8; 8],
    message: Vec<&'a [u8]>,
    flipped_byte: u16,
    flipped_bit: u8,
}

/// Signs with both forms of a key, which must give the same signature.
fn sign<P: Params>(
    input: &Input<'_>,
    small: &impl RandomizedMultipartSigner<Signature<P>>,
    expanded: &impl RandomizedMultipartSigner<Signature<P>>,
) -> Signature<P> {
    let signature =
        small.multipart_sign_with_rng(&mut SeededRng::new(&input.rng_seed), &input.message);
    let other =
        expanded.multipart_sign_with_rng(&mut SeededRng::new(&input.rng_seed), &input.message);
    assert_eq!(signature, other);
    signature
}

/// Returns the signature with one bit flipped.
fn tamper<P: Params>(input: &Input<'_>, signature: &Signature<P>) -> Signature<P> {
    let mut bytes = signature.as_bytes().to_vec();
    bytes[usize::from(input.flipped_byte) % P::SIGNATURE_LEN] ^= 1 << (input.flipped_bit % 8);
    Signature::from_bytes(&bytes).unwrap()
}

/// `wide_target` states that forgeries by chance are implausible.
fn check<P: Params>(input: &Input<'_>, wide_target: bool) {
    let message = input.message.concat();

    let compact = CompactSigningKey::<P>::from_bytes(&input.seed).unwrap();
    let (expanded, verifying_key) = compact.expand_keypair();
    let expanded_verifying_key = verifying_key.expand();
    assert_eq!(compact.expand().to_bytes(), expanded.to_bytes());
    assert_eq!(compact.verifying_key(), verifying_key);
    assert_eq!(expanded.verifying_key(), expanded_verifying_key);
    let signature = sign(input, &compact, &expanded);
    verifying_key
        .multipart_verify(&input.message, &signature)
        .unwrap();
    expanded_verifying_key.verify(&message, &signature).unwrap();
    if wide_target {
        let tampered = tamper(input, &signature);
        assert!(expanded_verifying_key.verify(&message, &tampered).is_err());
    }

    let Ok(compressed) = CompressedSigningKey::<P>::from_seed(&input.seed) else {
        return;
    };
    let (expanded, verifying_key) = compressed.expand_keypair();
    let expanded_verifying_key = verifying_key.expand();
    assert_eq!(compressed.expand().to_bytes(), expanded.to_bytes());
    assert_eq!(compressed.verifying_key(), verifying_key);
    assert_eq!(expanded.verifying_key(), expanded_verifying_key);
    let signature = sign(input, &compressed, &expanded);
    verifying_key
        .multipart_verify(&input.message, &signature)
        .unwrap();
    expanded_verifying_key.verify(&message, &signature).unwrap();
}

fuzz_target!(|input: Input<'_>| {
    match input.params {
        ParameterSet::Gf4 => check::<ToyGf4>(&input, false),
        ParameterSet::Gf16 => check::<ToyGf16>(&input, false),
        ParameterSet::Gf256 => check::<ToyGf256>(&input, true),
    }
});
