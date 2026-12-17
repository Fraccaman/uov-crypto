//! Generates and stores a key, signs and verifies.
//!
//! Run with `cargo run --release --example sign_verify`.

use std::error::Error;

use getrandom::SysRng;
use uov_crypto::{
    CompactSigningKey, CompactVerifyingKey, Signature, UovIp,
    signature::{RandomizedSigner, Verifier},
};

fn main() -> Result<(), Box<dyn Error>> {
    let message = b"attack at dawn";

    // The compact signing key is a 32-byte seed. Store this one, secretly.
    let stored_secret = CompactSigningKey::<UovIp>::try_generate(&mut SysRng)?;

    // Expand once to sign many times. Publish the compact verifying key.
    let (signing_key, published) = stored_secret.expand_keypair();
    let signature = signing_key.try_sign_with_rng(&mut SysRng, message)?;
    println!("verifying key: {} bytes", published.as_bytes().len());
    println!("signature:     {} bytes", signature.as_bytes().len());

    // The recipient decodes both. Only the length is checked.
    let received_key = CompactVerifyingKey::<UovIp>::from_bytes(published.as_bytes())?;
    let received_signature = Signature::<UovIp>::from_bytes(signature.as_bytes())?;

    // Expand once to verify many signatures.
    let verifying_key = received_key.expand();
    verifying_key.verify(message, &received_signature)?;
    assert!(
        verifying_key
            .verify(b"attack at noon", &received_signature)
            .is_err()
    );
    println!("verified");
    Ok(())
}
