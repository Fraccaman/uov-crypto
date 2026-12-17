//! Feeds arbitrary and corrupted encodings to every type, which must not panic.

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
    params::{ToyGf4, ToyGf16, ToyGf256, ToyWide},
    stretch,
};

#[derive(Arbitrary, Debug)]
enum ParameterSet {
    Gf4,
    Gf16,
    Gf256,
    Wide,
}

#[derive(Arbitrary, Debug)]
enum Encodings<'a> {
    /// Arbitrary bytes, which decode only at the right length.
    Raw { signature: &'a [u8], key: &'a [u8] },
    /// Valid encodings derived from a seed, with some bits flipped, to reach
    /// code that random keys and signatures rarely get to.
    Corrupted {
        seed: [u8; 32],
        /// Byte indices, reduced modulo each length, and masks to XOR in.
        flips: Vec<(u32, u8)>,
    },
}

#[derive(Arbitrary, Debug)]
struct Input<'a> {
    params: ParameterSet,
    message: &'a [u8],
    encodings: Encodings<'a>,
}

/// Decodes `data` as is, which must fail unless the length is right, and
/// stretched to the right length, which must succeed and keep the bytes.
fn decode<T, E>(
    data: &[u8],
    len: usize,
    from_bytes: impl Fn(&[u8]) -> Result<T, E>,
    to_bytes: impl Fn(&T) -> Vec<u8>,
) -> T {
    assert_eq!(from_bytes(data).is_ok(), data.len() == len);
    let data = stretch(data, len);
    match from_bytes(&data) {
        Ok(decoded) => {
            assert_eq!(to_bytes(&decoded), data, "decoding keeps the bytes");
            decoded
        }
        Err(_) => panic!("encodings of the right length are accepted"),
    }
}

/// Encodings of every type, of the right lengths unless raw.
struct Bytes {
    signature: Vec<u8>,
    expanded_verifying_key: Vec<u8>,
    compact_verifying_key: Vec<u8>,
    compressed_verifying_key: Vec<u8>,
    expanded_signing_key: Vec<u8>,
    compressed_signing_key: Vec<u8>,
    compact_signing_key: Vec<u8>,
}

impl Bytes {
    fn raw(signature: &[u8], key: &[u8]) -> Self {
        Self {
            signature: signature.to_vec(),
            expanded_verifying_key: key.to_vec(),
            compact_verifying_key: key.to_vec(),
            compressed_verifying_key: key.to_vec(),
            expanded_signing_key: key.to_vec(),
            compressed_signing_key: key.to_vec(),
            compact_signing_key: key.to_vec(),
        }
    }

    fn corrupted<P: Params>(seed: &[u8], message: &[u8], flips: &[(u32, u8)]) -> Self {
        let seed = stretch(seed, P::SECRET_SEED_LEN);
        let compact = CompactSigningKey::<P>::from_bytes(&seed).unwrap();
        let (expanded, verifying_key) = compact.expand_keypair();
        let signature = expanded.sign_with_rng(&mut SeededRng::new(message), message);
        // Rejected seeds fall back to an arbitrary compressed key.
        let (compressed_signing_key, compressed_verifying_key) =
            match CompressedSigningKey::<P>::from_seed(&seed) {
                Ok(key) => (
                    key.to_bytes().to_vec(),
                    key.verifying_key().as_bytes().to_vec(),
                ),
                Err(_) => (
                    stretch(&seed, P::COMPRESSED_SIGNING_KEY_LEN),
                    stretch(&seed, P::COMPRESSED_VERIFYING_KEY_LEN),
                ),
            };
        let mut bytes = Self {
            signature: signature.as_bytes().to_vec(),
            expanded_verifying_key: verifying_key.expand().as_bytes().to_vec(),
            compact_verifying_key: verifying_key.as_bytes().to_vec(),
            compressed_verifying_key,
            expanded_signing_key: expanded.to_bytes().to_vec(),
            compressed_signing_key,
            compact_signing_key: seed,
        };
        for encoding in [
            &mut bytes.signature,
            &mut bytes.expanded_verifying_key,
            &mut bytes.compact_verifying_key,
            &mut bytes.compressed_verifying_key,
            &mut bytes.expanded_signing_key,
            &mut bytes.compressed_signing_key,
            &mut bytes.compact_signing_key,
        ] {
            let len = encoding.len();
            for &(index, mask) in flips {
                encoding[index as usize % len] ^= mask;
            }
        }
        bytes
    }
}

fn check<P: Params>(input: &Input<'_>) {
    let message = input.message;
    let bytes = match &input.encodings {
        Encodings::Raw { signature, key } => Bytes::raw(signature, key),
        Encodings::Corrupted { seed, flips } => Bytes::corrupted::<P>(seed, message, flips),
    };

    let signature = decode(
        &bytes.signature,
        P::SIGNATURE_LEN,
        Signature::<P>::from_bytes,
        |s| s.as_bytes().to_vec(),
    );
    let expanded = decode(
        &bytes.expanded_verifying_key,
        P::EXPANDED_VERIFYING_KEY_LEN,
        ExpandedVerifyingKey::<P>::from_bytes,
        |k| k.as_bytes().to_vec(),
    );
    let _ = expanded.verify(message, &signature);
    let compact = decode(
        &bytes.compact_verifying_key,
        P::COMPACT_VERIFYING_KEY_LEN,
        CompactVerifyingKey::<P>::from_bytes,
        |k| k.as_bytes().to_vec(),
    );
    // Both forms of a verifying key accept the same signatures.
    let compact_expanded = compact.expand();
    assert_eq!(
        compact.verify(message, &signature).is_ok(),
        compact_expanded.verify(message, &signature).is_ok(),
    );
    let compressed = decode(
        &bytes.compressed_verifying_key,
        P::COMPRESSED_VERIFYING_KEY_LEN,
        CompressedVerifyingKey::<P>::from_bytes,
        |k| k.as_bytes().to_vec(),
    );
    let compressed_expanded = compressed.expand();
    assert_eq!(
        compressed.verify(message, &signature).is_ok(),
        compressed_expanded.verify(message, &signature).is_ok(),
    );

    // Signing with a corrupted key may fail or give an invalid signature.
    let rng = &mut SeededRng::new(message);
    let expanded = decode(
        &bytes.expanded_signing_key,
        P::EXPANDED_SIGNING_KEY_LEN,
        ExpandedSigningKey::<P>::from_bytes,
        |k| k.to_bytes().to_vec(),
    );
    let _ = expanded.try_sign_with_rng(rng, message);
    let _ = expanded.verifying_key();
    if let Some(compact) = expanded.to_compact() {
        // Only the seed is checked, so the rest may still be corrupted.
        assert_eq!(
            &*compact.to_bytes(),
            &expanded.to_bytes()[..P::SECRET_SEED_LEN]
        );
    }
    let compressed = decode(
        &bytes.compressed_signing_key,
        P::COMPRESSED_SIGNING_KEY_LEN,
        CompressedSigningKey::<P>::from_bytes,
        |k| k.to_bytes().to_vec(),
    );
    let _ = compressed.try_sign_with_rng(rng, message);
    let (expanded, verifying_key) = compressed.expand_keypair();
    assert_eq!(compressed.expand().to_bytes(), expanded.to_bytes());
    assert_eq!(compressed.verifying_key(), verifying_key);
    // Any seed is a valid compact key.
    let compact = decode(
        &bytes.compact_signing_key,
        P::SECRET_SEED_LEN,
        CompactSigningKey::<P>::from_bytes,
        |k| k.to_bytes().to_vec(),
    );
    let (expanded, verifying_key) = compact.expand_keypair();
    let signature = expanded.sign_with_rng(rng, message);
    verifying_key.verify(message, &signature).unwrap();
}

fuzz_target!(|input: Input<'_>| {
    match input.params {
        ParameterSet::Gf4 => check::<ToyGf4>(&input),
        ParameterSet::Gf16 => check::<ToyGf16>(&input),
        ParameterSet::Gf256 => check::<ToyGf256>(&input),
        ParameterSet::Wide => check::<ToyWide>(&input),
    }
});
