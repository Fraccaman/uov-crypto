//! Compares the sizes of compressed and round-3 public keys.
//!
//! Run with `cargo run --release --example compressed_keys`.

use std::error::Error;

use getrandom::{SysRng, rand_core::UnwrapErr};
use uov_crypto::{
    CompressedSigningKey, CompressedVerifyingKey, Params, Sizes, UovIII, UovIp, UovIs, UovV,
    signature::{RandomizedSigner, Verifier},
};

fn demonstrate<P: Params>() -> Result<(), Box<dyn Error>> {
    let mut rng = UnwrapErr(SysRng);

    // Store the whole key, not only its seed: re-deriving it repeats key
    // generation.
    let (signing_key, verifying_key) = CompressedSigningKey::<P>::generate_keypair(&mut rng);
    let signature = signing_key.sign_with_rng(&mut rng, b"hello");

    let received = CompressedVerifyingKey::<P>::from_bytes(verifying_key.as_bytes())?;
    received.verify(b"hello", &signature)?;

    println!(
        "{:8} {:>7} bytes, down from {:>7}",
        P::NAME,
        received.as_bytes().len(),
        P::COMPACT_VERIFYING_KEY_LEN,
    );
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    demonstrate::<UovIp>()?;
    demonstrate::<UovIs>()?;
    demonstrate::<UovIII>()?;
    demonstrate::<UovV>()
}
