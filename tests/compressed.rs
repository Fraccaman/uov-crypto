//! Compressed keys (ePrint 2026/3081).

mod common;

use std::convert::Infallible;

use common::{ToyGf4, ToyGf16, ToyGf256, ToyWide};
use getrandom::{SysRng, rand_core::UnwrapErr};
use sha2::{Digest, Sha256};
use uov_crypto::{
    CompactSigningKey, CompressedSigningKey, CompressedVerifyingKey, ExpandedSigningKey,
    InvalidLength, Params, SeedError, Sizes, UovIII, UovIp, UovIs, UovV,
    field::BinaryField,
    signature::{
        RandomizedSigner, Verifier,
        rand_core::{TryCryptoRng, TryRng},
    },
};

/// Table 1 of the paper, including the seed.
#[test]
fn public_keys_match_the_paper() {
    fn check<P: Params>(original: usize, compressed: usize) {
        assert_eq!(P::COMPACT_VERIFYING_KEY_LEN, original, "{}", P::NAME);
        assert_eq!(P::COMPRESSED_VERIFYING_KEY_LEN, compressed, "{}", P::NAME);
    }
    check::<UovIs>(66576, 63568);
    check::<UovIp>(46591, 43364);
    check::<UovIII>(189232, 180690);
    check::<UovV>(446992, 431574);
}

#[test]
fn secret_key_sizes() {
    assert_eq!(UovIs::COMPRESSED_SIGNING_KEY_LEN, 3104);
    assert_eq!(UovIp::COMPRESSED_SIGNING_KEY_LEN, 3362);
    assert_eq!(UovIII::COMPRESSED_SIGNING_KEY_LEN, 8744);
    assert_eq!(UovV::COMPRESSED_SIGNING_KEY_LEN, 15680);
}

fn round_trip<P: Params>() {
    let rng = &mut UnwrapErr(SysRng);
    let key = CompressedSigningKey::<P>::generate(rng);
    let (expanded, verifying_key) = key.expand_keypair();
    assert_eq!(key.to_bytes().len(), P::COMPRESSED_SIGNING_KEY_LEN);
    assert_eq!(
        verifying_key.as_bytes().len(),
        P::COMPRESSED_VERIFYING_KEY_LEN
    );
    assert_eq!(verifying_key, key.verifying_key());
    assert_eq!(expanded.verifying_key(), verifying_key.expand());

    let msg = b"compressed";
    for signature in [
        key.sign_with_rng(rng, msg),
        expanded.sign_with_rng(rng, msg),
    ] {
        verifying_key.verify(msg, &signature).unwrap();
        verifying_key.expand().verify(msg, &signature).unwrap();
        // Some toys have a 16-bit target, which wrong messages can hit by chance.
        if P::M * P::Field::BITS > 16 {
            assert!(verifying_key.verify(b"other", &signature).is_err());
        }
    }
}

#[test]
fn nist_parameters_round_trip() {
    round_trip::<UovIs>();
    round_trip::<UovIp>();
    round_trip::<UovIII>();
    round_trip::<UovV>();
}

#[test]
fn custom_parameters_round_trip() {
    for _ in 0..4 {
        round_trip::<ToyGf4>();
        round_trip::<ToyGf16>();
        round_trip::<ToyGf256>();
        round_trip::<ToyWide>();
    }
}

#[test]
fn key_generation_is_domain_separated() {
    let rng = &mut UnwrapErr(SysRng);
    let compressed = CompressedSigningKey::<UovIp>::generate(rng);
    let compact = CompactSigningKey::<UovIp>::from_bytes(compressed.seed()).unwrap();
    assert_ne!(
        &compact.verifying_key().as_bytes()[..UovIp::PUBLIC_SEED_LEN],
        &compressed.verifying_key().as_bytes()[..UovIp::PUBLIC_SEED_LEN],
    );
}

#[test]
fn encodings_round_trip() {
    let rng = &mut UnwrapErr(SysRng);
    let key = CompressedSigningKey::<UovIs>::generate(rng);
    let decoded = CompressedSigningKey::<UovIs>::from_bytes(&key.to_bytes()).unwrap();
    assert_eq!(decoded.to_bytes(), key.to_bytes());

    let verifying_key = key.verifying_key();
    let decoded = CompressedVerifyingKey::<UovIs>::from_bytes(verifying_key.as_bytes()).unwrap();
    assert_eq!(decoded, verifying_key);

    let msg = b"encoded";
    let signature = decoded_signs(&key, msg);
    decoded.verify(msg, &signature).unwrap();
}

fn decoded_signs<P: Params>(key: &CompressedSigningKey<P>, msg: &[u8]) -> uov_crypto::Signature<P> {
    key.sign_with_rng(&mut UnwrapErr(SysRng), msg)
}

#[test]
fn seeds_are_deterministic() {
    let seed = (0u8..)
        .map(|i| [i; 32])
        .find(|seed| CompressedSigningKey::<UovIp>::from_seed(seed).is_ok())
        .expect("some seed is accepted");
    let first = CompressedSigningKey::<UovIp>::from_seed(&seed).unwrap();
    let second = CompressedSigningKey::<UovIp>::from_seed(&seed).unwrap();
    assert_eq!(first.to_bytes(), second.to_bytes());
}

#[test]
fn seed_errors_are_distinguished() {
    let error = CompressedSigningKey::<UovIs>::from_seed(&[0; 31]).unwrap_err();
    let length = InvalidLength {
        expected: 32,
        actual: 31,
    };
    assert_eq!(error, SeedError::InvalidLength(length));

    let error = (0u8..=255)
        .find_map(|i| CompressedSigningKey::<UovIs>::from_seed(&[i; 32]).err())
        .expect("some seed is rejected");
    assert_eq!(error, SeedError::Rejected);
}

/// The seed would give an unrelated compact key, also after re-encoding.
#[test]
fn compressed_keys_have_no_compact_form() {
    fn check<P: Params>() {
        let key = CompressedSigningKey::<P>::generate(&mut UnwrapErr(SysRng)).expand();
        assert!(key.to_compact().is_none());
        let decoded = ExpandedSigningKey::<P>::from_bytes(&key.to_bytes()).unwrap();
        assert!(decoded.to_compact().is_none());
    }
    check::<UovIp>();
    check::<UovIs>();
}

/// Decoding only checks the length, so deriving keys must not panic.
#[test]
fn corrupted_keys_do_not_panic() {
    fn check<P: Params>() {
        let key = CompressedSigningKey::<P>::generate(&mut UnwrapErr(SysRng));
        let mut bytes = key.to_bytes().to_vec();
        *bytes.last_mut().unwrap() ^= 1;
        let corrupted = CompressedSigningKey::<P>::from_bytes(&bytes).unwrap();
        let (_, verifying_key) = corrupted.expand_keypair();
        assert_eq!(corrupted.verifying_key(), verifying_key);
        assert_ne!(key.verifying_key(), verifying_key);
    }
    check::<UovIp>();
    check::<UovIs>();
}

/// A counter, for reproducible signatures. Insecure.
struct CountingRng(u8);

impl TryRng for CountingRng {
    type Error = Infallible;

    fn try_next_u32(&mut self) -> Result<u32, Infallible> {
        unimplemented!("signing only draws bytes")
    }

    fn try_next_u64(&mut self) -> Result<u64, Infallible> {
        unimplemented!("signing only draws bytes")
    }

    fn try_fill_bytes(&mut self, dst: &mut [u8]) -> Result<(), Infallible> {
        for byte in dst {
            *byte = self.0;
            self.0 = self.0.wrapping_add(1);
        }
        Ok(())
    }
}

impl TryCryptoRng for CountingRng {}

/// Pins outputs and rejected seeds, as there are no published test vectors.
#[test]
fn outputs_are_stable() {
    fn digest<P: Params>() -> String {
        let mut hash = Sha256::new();
        for i in 0u8..16 {
            let Ok(key) = CompressedSigningKey::<P>::from_seed(&[i; 32]) else {
                hash.update([0]);
                continue;
            };
            let (signing_key, verifying_key) = key.expand_keypair();
            let signature = key.sign_with_rng(&mut CountingRng(i), &[i; 40]);
            hash.update([1]);
            hash.update(key.to_bytes());
            hash.update(signing_key.to_bytes());
            hash.update(verifying_key.as_bytes());
            hash.update(verifying_key.expand().as_bytes());
            hash.update(signature.as_bytes());
        }
        hash.finalize().iter().map(|b| format!("{b:02x}")).collect()
    }
    assert_eq!(
        [
            digest::<UovIs>(),
            digest::<UovIp>(),
            digest::<UovIII>(),
            digest::<UovV>(),
            digest::<ToyGf4>(),
            digest::<ToyGf16>(),
        ],
        [
            "7d54b3d55268752101925e60bc3fc8cb8f6d3bdff7ef7ffc8ff032acca954be5",
            "5e8b3f3d42a8800d841f8d34c22d5121635fe28473ae3bced7f99e885978a21e",
            "858229b4c644b90845dfd9e702ad70511b52edd64dc97231a94e7b6350a5bb6b",
            "78557a3420e3edafd999567b6232d0fe8ee4e478a3892665de8eecd81bb5d8d4",
            "f1f7d192b052d39987a1d6c90f08b85ea2746ddb4f6759b63055e7e4b3bb1ac6",
            "5178e161d161a6263765783d304db35d48a1ebf73c93e7a3408c6ed7da97307c",
        ],
    );
}

/// About 13% of seeds are rejected over GF(16), so both outcomes occur.
#[test]
fn some_seeds_are_rejected() {
    let accepted = (0u8..=255)
        .filter(|&i| CompressedSigningKey::<UovIs>::from_seed(&[i; 32]).is_ok())
        .count();
    assert!(accepted > 180, "{accepted} of 256 seeds accepted");
    assert!(accepted < 256, "no seed was rejected");
}

#[test]
fn wrong_lengths_are_rejected() {
    fn check<T: core::fmt::Debug>(
        decode: impl Fn(&[u8]) -> Result<T, InvalidLength>,
        expected: usize,
    ) {
        for len in [0, expected - 1, expected + 1] {
            let err = decode(&vec![0u8; len]).unwrap_err();
            assert_eq!(err.expected, expected);
            assert_eq!(err.actual, len);
        }
        assert!(decode(&vec![0u8; expected]).is_ok());
    }
    check(
        CompressedSigningKey::<UovIs>::from_bytes,
        UovIs::COMPRESSED_SIGNING_KEY_LEN,
    );
    check(
        CompressedVerifyingKey::<UovIs>::from_bytes,
        UovIs::COMPRESSED_VERIFYING_KEY_LEN,
    );
}
