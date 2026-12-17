//! The public API, including parameter sets defined outside the crate.

mod common;

use std::error::Error;

use common::{ToyGf4, ToyGf16, ToyGf256, ToyWide};
use getrandom::{SysRng, rand_core::UnwrapErr};
use uov_crypto::{
    CompactSigningKey, CompactVerifyingKey, CompressedSigningKey, ExpandedSigningKey,
    ExpandedVerifyingKey, GenerateError, InvalidLength, Params, SeedError, Signature, Sizes, UovIp,
    UovIs,
    field::BinaryField,
    signature::{
        Keypair, MultipartVerifier, RandomizedMultipartSigner, RandomizedSigner, SignatureEncoding,
        Verifier,
        rand_core::{TryCryptoRng, TryRng},
    },
};

fn round_trip<P: Params>() {
    let rng = &mut UnwrapErr(SysRng);
    let csk = CompactSigningKey::<P>::generate(rng);
    let esk = ExpandedSigningKey::<P>::from_bytes(&csk.expand().to_bytes()).unwrap();
    let cpk = CompactVerifyingKey::<P>::from_bytes(csk.verifying_key().as_bytes()).unwrap();
    let epk = ExpandedVerifyingKey::<P>::from_bytes(cpk.expand().as_bytes()).unwrap();
    assert_eq!(esk.to_compact().unwrap().to_bytes(), csk.to_bytes());
    assert_eq!(esk.verifying_key(), epk);

    for signature in [
        esk.sign_with_rng(rng, b"message"),
        csk.sign_with_rng(rng, b"message"),
        esk.multipart_sign_with_rng(rng, &[b"mess", b"", b"age"]),
    ] {
        assert_eq!(signature.as_bytes().len(), P::SIGNATURE_LEN);
        assert_eq!(&*signature.to_bytes(), signature.as_bytes());
        epk.verify(b"message", &signature).unwrap();
        cpk.verify(b"message", &signature).unwrap();
        epk.multipart_verify(&[b"m", b"essage"], &signature)
            .unwrap();
        // Some toys have a 16-bit target, which wrong messages can hit by chance.
        if P::M * P::Field::BITS > 16 {
            assert!(epk.verify(b"massage", &signature).is_err());
        }
    }
}

#[test]
fn nist_parameters_round_trip() {
    round_trip::<UovIp>();
    round_trip::<UovIs>();
}

#[test]
fn custom_parameters_round_trip() {
    // Small fields often give singular systems, which exercises the retry
    // loop.
    for _ in 0..50 {
        round_trip::<ToyGf4>();
        round_trip::<ToyGf16>();
        round_trip::<ToyGf256>();
        round_trip::<ToyWide>();
    }
}

#[test]
fn every_signature_byte_matters() {
    let rng = &mut UnwrapErr(SysRng);
    let csk = CompactSigningKey::<UovIs>::generate(rng);
    let epk = csk.verifying_key().expand();
    let good = csk.sign_with_rng(rng, b"message");
    for i in 0..UovIs::SIGNATURE_LEN {
        let mut bytes = good.as_bytes().to_vec();
        bytes[i] ^= 0x10;
        let bad = Signature::from_bytes(&bytes).unwrap();
        assert!(epk.verify(b"message", &bad).is_err(), "byte {i}");
    }
}

#[test]
fn other_keys_are_rejected() {
    let rng = &mut UnwrapErr(SysRng);
    let signature = CompactSigningKey::<UovIp>::generate(rng).sign_with_rng(rng, b"message");
    let other = CompactSigningKey::<UovIp>::generate(rng).verifying_key();
    assert!(other.verify(b"message", &signature).is_err());
}

#[test]
fn signing_is_randomized() {
    let rng = &mut UnwrapErr(SysRng);
    let key = CompactSigningKey::<UovIp>::generate(rng).expand();
    assert_ne!(
        key.sign_with_rng(rng, b"message"),
        key.sign_with_rng(rng, b"message")
    );
}

#[test]
fn wrong_lengths_are_rejected() {
    fn check<T>(decode: impl Fn(&[u8]) -> Result<T, InvalidLength>, expected: usize) {
        for actual in [0, expected - 1, expected + 1] {
            let error = decode(&vec![0; actual]).err();
            assert_eq!(error, Some(InvalidLength { expected, actual }));
        }
    }
    check(
        CompactSigningKey::<UovIp>::from_bytes,
        UovIp::SECRET_SEED_LEN,
    );
    check(
        ExpandedSigningKey::<UovIp>::from_bytes,
        UovIp::EXPANDED_SIGNING_KEY_LEN,
    );
    check(
        ExpandedVerifyingKey::<UovIp>::from_bytes,
        UovIp::EXPANDED_VERIFYING_KEY_LEN,
    );
    check(
        CompactVerifyingKey::<UovIp>::from_bytes,
        UovIp::COMPACT_VERIFYING_KEY_LEN,
    );
    check(Signature::<UovIp>::from_bytes, UovIp::SIGNATURE_LEN);
}

#[test]
fn debug_hides_secrets() {
    let key = CompactSigningKey::<UovIp>::from_bytes(&[0xab; 32]).unwrap();
    assert_eq!(format!("{key:?}"), "CompactSigningKey<uov-Ip> { .. }");
    assert_eq!(
        format!("{:?}", key.expand()),
        "ExpandedSigningKey<uov-Ip> { .. }"
    );
    let encoded = key.expand().to_bytes();
    assert_eq!(format!("{encoded:?}"), "SecretBytes { .. }");
}

#[test]
fn debug_shows_signatures() {
    let mut bytes = vec![0; UovIs::SIGNATURE_LEN];
    bytes[0] = 0x0a;
    let signature = Signature::<UovIs>::from_bytes(&bytes).unwrap();
    let zeros = "00".repeat(bytes.len() - 1);
    assert_eq!(
        format!("{signature:?}"),
        format!("Signature<uov-Is>(0a{zeros})")
    );
}

#[test]
fn standard_conversions_match_the_named_methods() {
    let key = CompactSigningKey::<UovIp>::try_from(&[7; 32][..]).unwrap();
    let verifying_key = key.verifying_key();
    assert_eq!(verifying_key.as_ref(), verifying_key.as_bytes());
    assert_eq!(
        CompactVerifyingKey::try_from(verifying_key.as_ref()).unwrap(),
        verifying_key
    );
    assert!(CompactSigningKey::<UovIp>::try_from(&[7; 31][..]).is_err());
}

#[test]
fn secret_bytes_compare_by_content() {
    let encode = |seed| {
        let key = CompactSigningKey::<UovIp>::from_bytes(&[seed; 32]).unwrap();
        key.expand().to_bytes()
    };
    let bytes = encode(1);
    assert_eq!(bytes, encode(1));
    assert_eq!(bytes, bytes.clone());
    assert_eq!(bytes.as_ref(), &bytes[..]);
    assert_ne!(bytes, encode(2));

    for i in [0, bytes.len() - 1] {
        let mut changed = bytes.clone();
        changed[i] ^= 1;
        assert_ne!(bytes, changed, "byte {i}");
    }

    // Equal differences must not cancel out.
    let mut changed = bytes.clone();
    changed[0] ^= 1;
    changed[1] ^= 1;
    assert_ne!(bytes, changed);
}

#[test]
fn all_signing_keys_are_keypairs() {
    fn check<K>(key: &K)
    where
        K: Keypair + RandomizedSigner<Signature<UovIp>>,
        K::VerifyingKey: Verifier<Signature<UovIp>>,
    {
        let signature = key.try_sign_with_rng(&mut SysRng, b"message").unwrap();
        key.verifying_key().verify(b"message", &signature).unwrap();
    }
    let compact = CompactSigningKey::<UovIp>::try_generate(&mut SysRng).unwrap();
    check(&compact);
    check(&compact.expand());
    let compressed = CompressedSigningKey::<UovIp>::try_generate(&mut SysRng).unwrap();
    check(&compressed);
    check(&compressed.expand());
}

#[derive(Debug, PartialEq)]
struct Broken;

impl std::fmt::Display for Broken {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("broken")
    }
}

impl Error for Broken {}

/// Repeats one byte, or fails without one.
struct ConstantRng(Option<u8>);

impl TryRng for ConstantRng {
    type Error = Broken;

    fn try_next_u32(&mut self) -> Result<u32, Broken> {
        unimplemented!("key generation only draws bytes")
    }

    fn try_next_u64(&mut self) -> Result<u64, Broken> {
        unimplemented!("key generation only draws bytes")
    }

    fn try_fill_bytes(&mut self, dst: &mut [u8]) -> Result<(), Broken> {
        dst.fill(self.0.ok_or(Broken)?);
        Ok(())
    }
}

impl TryCryptoRng for ConstantRng {}

#[test]
fn generator_failures_are_reported() {
    let rng = &mut ConstantRng(None);
    let error = CompactSigningKey::<UovIp>::try_generate(rng).unwrap_err();
    assert_eq!(error, Broken);
    let error = CompressedSigningKey::<UovIp>::try_generate(rng).unwrap_err();
    assert_eq!(error, GenerateError::Rng(Broken));
    let error = CompressedSigningKey::<UovIp>::try_generate_keypair(rng).unwrap_err();
    assert_eq!(error, GenerateError::Rng(Broken));
}

#[test]
fn repeated_rejection_is_reported() {
    let rejected = (0..=255)
        .find(|&i| CompressedSigningKey::<ToyGf16>::from_seed(&[i; 32]).is_err())
        .expect("some seed is rejected");
    let rng = &mut ConstantRng(Some(rejected));
    let error = CompressedSigningKey::<ToyGf16>::try_generate(rng).unwrap_err();
    assert_eq!(error, GenerateError::AttemptsExhausted);
}

#[test]
fn errors_describe_the_problem() {
    let length = InvalidLength {
        expected: 32,
        actual: 31,
    };
    assert_eq!(
        length.to_string(),
        "invalid length: expected 32 bytes, got 31"
    );
    assert_eq!(
        SeedError::InvalidLength(length).to_string(),
        length.to_string()
    );
    assert_eq!(
        SeedError::Rejected.to_string(),
        "seed rejected by key generation"
    );

    let rng = GenerateError::Rng(Broken);
    assert_eq!(rng.to_string(), "the random generator failed");
    assert_eq!(rng.source().unwrap().to_string(), "broken");
    let exhausted = GenerateError::<Broken>::AttemptsExhausted;
    assert!(exhausted.to_string().contains("every seed was rejected"));
    assert!(exhausted.source().is_none());
}
