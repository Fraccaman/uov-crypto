//! Signing and verification, common to all key formats.

mod sign;
mod signature;
mod verify;

use shake::digest::Update;

pub use self::signature::Signature;
use crate::params::Params;

/// Absorbs the message and salt, the common prefix of all signing hashes.
fn salted_hasher<P: Params>(msg: &[&[u8]], salt: &[u8]) -> P::Xof {
    let mut hasher = P::Xof::default();
    for part in msg {
        hasher.update(part);
    }
    hasher.update(salt);
    hasher
}
