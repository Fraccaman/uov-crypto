//! Checks that all forms of a key agree, and that their signatures verify.

#![no_main]

use arbitrary::Arbitrary;
use libfuzzer_sys::fuzz_target;
use uov_crypto::{
    CompactSigningKey, CompactVerifyingKey, CompressedSigningKey, CompressedVerifyingKey,
    ExpandedSigningKey, ExpandedVerifyingKey, Params, Signature, Sizes,
    signature::{MultipartVerifier, RandomizedMultipartSigner, Verifier},
};
use uov_crypto_fuzz::{
    SeededRng,
    params::{ToyGf4, ToyGf16, ToyGf256, ToyWide},
};

#[derive(Arbitrary, Debug)]
enum ParameterSet {
    Gf4,
    Gf16,
    Gf256,
    Wide,
}

#[derive(Arbitrary, Debug)]
struct Input<'a> {
    params: ParameterSet,
    seed: [u8; 32],
    rng_seed: [u8; 8],
    message: Vec<&'a [u8]>,
    flipped_byte: u16,
    flipped_bit: u8,
    /// Appended to the message to change it.
    suffix: u8,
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

/// Checks that both forms of a verifying key accept the signature, and with
/// `wide_target`, reject a tampered signature and a changed message.
fn verify<P: Params>(
    input: &Input<'_>,
    signature: &Signature<P>,
    small: &impl MultipartVerifier<Signature<P>>,
    expanded: &ExpandedVerifyingKey<P>,
    wide_target: bool,
) {
    let message = input.message.concat();
    small.multipart_verify(&input.message, signature).unwrap();
    expanded.verify(&message, signature).unwrap();
    if wide_target {
        let tampered = tamper(input, signature);
        assert!(small.multipart_verify(&input.message, &tampered).is_err());
        assert!(expanded.verify(&message, &tampered).is_err());
        let changed = [&*message, &[input.suffix]].concat();
        assert!(small.multipart_verify(&[&changed], signature).is_err());
        assert!(expanded.verify(&changed, signature).is_err());
    }
}

/// Checks that every encoding decodes to an equal value.
fn reencode<P: Params>(
    signature: &Signature<P>,
    expanded: &ExpandedSigningKey<P>,
    expanded_verifying_key: &ExpandedVerifyingKey<P>,
) {
    let decoded = Signature::<P>::from_bytes(signature.as_bytes()).unwrap();
    assert_eq!(&decoded, signature);
    let decoded = ExpandedSigningKey::<P>::from_bytes(&expanded.to_bytes()).unwrap();
    assert_eq!(decoded.to_bytes(), expanded.to_bytes());
    let decoded = ExpandedVerifyingKey::<P>::from_bytes(expanded_verifying_key.as_bytes());
    assert_eq!(&decoded.unwrap(), expanded_verifying_key);
}

/// `wide_target` states that forgeries by chance are implausible.
fn check<P: Params>(input: &Input<'_>, wide_target: bool) {
    let compact = CompactSigningKey::<P>::from_bytes(&input.seed).unwrap();
    assert_eq!(&*compact.to_bytes(), &input.seed);
    let (expanded, verifying_key) = compact.expand_keypair();
    let expanded_verifying_key = verifying_key.expand();
    assert_eq!(compact.expand().to_bytes(), expanded.to_bytes());
    assert_eq!(compact.verifying_key(), verifying_key);
    assert_eq!(expanded.verifying_key(), expanded_verifying_key);
    assert_eq!(
        expanded.to_compact().map(|k| k.to_bytes()),
        Some(compact.to_bytes())
    );
    let decoded = CompactVerifyingKey::<P>::from_bytes(verifying_key.as_bytes()).unwrap();
    assert_eq!(decoded, verifying_key);
    let signature = sign(input, &compact, &expanded);
    reencode(&signature, &expanded, &expanded_verifying_key);
    verify(
        input,
        &signature,
        &verifying_key,
        &expanded_verifying_key,
        wide_target,
    );

    let Ok(compressed) = CompressedSigningKey::<P>::from_seed(&input.seed) else {
        return;
    };
    assert_eq!(compressed.seed(), &input.seed);
    let decoded = CompressedSigningKey::<P>::from_bytes(&compressed.to_bytes()).unwrap();
    assert_eq!(decoded.to_bytes(), compressed.to_bytes());
    let (expanded, verifying_key) = compressed.expand_keypair();
    let expanded_verifying_key = verifying_key.expand();
    assert_eq!(compressed.expand().to_bytes(), expanded.to_bytes());
    assert_eq!(compressed.verifying_key(), verifying_key);
    assert_eq!(expanded.verifying_key(), expanded_verifying_key);
    // The oil space comes from key generation, not from the seed.
    assert!(expanded.to_compact().is_none());
    let decoded = CompressedVerifyingKey::<P>::from_bytes(verifying_key.as_bytes()).unwrap();
    assert_eq!(decoded, verifying_key);
    let signature = sign(input, &compressed, &expanded);
    reencode(&signature, &expanded, &expanded_verifying_key);
    verify(
        input,
        &signature,
        &verifying_key,
        &expanded_verifying_key,
        wide_target,
    );
}

fuzz_target!(|input: Input<'_>| {
    match input.params {
        ParameterSet::Gf4 => check::<ToyGf4>(&input, false),
        ParameterSet::Gf16 => check::<ToyGf16>(&input, false),
        ParameterSet::Gf256 => check::<ToyGf256>(&input, true),
        // Its target has only 16 bits.
        ParameterSet::Wide => check::<ToyWide>(&input, false),
    }
});
