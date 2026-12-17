//! Storage for secrets.

use alloc::{vec, vec::Vec};
use core::{
    fmt,
    hint::black_box,
    ops::{Deref, DerefMut},
};

use zeroize::{Zeroize, ZeroizeOnDrop};

/// Secret bytes, such as an encoded signing key, wiped on drop.
///
/// Dereferences to a slice; copies made from it are not wiped.
// `Zeroizing<Vec<u8>>` wipes byte by byte, which is slow for large keys. The
// length is fixed so that reallocation cannot leave copies behind.
#[derive(Clone)]
pub struct SecretBytes(Vec<u8>);

impl SecretBytes {
    pub(crate) fn zeros(len: usize) -> Self {
        Self(vec![0; len])
    }

    /// Takes ownership of secret bytes.
    pub(crate) fn from_vec(bytes: Vec<u8>) -> Self {
        Self(bytes)
    }

    pub(crate) fn copy_of(bytes: &[u8]) -> Self {
        Self(bytes.to_vec())
    }
}

impl Deref for SecretBytes {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        &self.0
    }
}

impl DerefMut for SecretBytes {
    fn deref_mut(&mut self) -> &mut [u8] {
        &mut self.0
    }
}

impl AsRef<[u8]> for SecretBytes {
    fn as_ref(&self) -> &[u8] {
        self
    }
}

impl PartialEq for SecretBytes {
    fn eq(&self, other: &Self) -> bool {
        let difference = self
            .iter()
            .zip(other.iter())
            .fold(0, |acc, (x, y)| black_box(acc | (x ^ y)));
        self.len() == other.len() && difference == 0
    }
}

impl Eq for SecretBytes {}

impl fmt::Debug for SecretBytes {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("SecretBytes { .. }")
    }
}

impl Drop for SecretBytes {
    fn drop(&mut self) {
        // Slices are wiped in bulk, unlike `Vec`.
        self.0.as_mut_slice().zeroize();
    }
}

impl ZeroizeOnDrop for SecretBytes {}
