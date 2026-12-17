//! Keys stored in full.

use alloc::{boxed::Box, vec::Vec};
use core::{fmt, marker::PhantomData};

use zeroize::ZeroizeOnDrop;

use super::CompactSigningKey;
use crate::{
    InvalidLength, mq,
    params::{Layout, Params, Sizes},
    secret::SecretBytes,
};

/// An expanded signing key (`esk` in the specification).
pub struct ExpandedSigningKey<P: Params> {
    pub(crate) seed: SecretBytes,
    /// Packed, column-major.
    pub(crate) o: SecretBytes,
    pub(crate) p1: Box<[u8]>,
    pub(crate) s: SecretBytes,
    _params: PhantomData<P>,
}

/// An expanded verifying key (`epk` in the specification).
///
/// The encoding omits the seed, so it cannot be converted back to a
/// [`CompactVerifyingKey`](crate::CompactVerifyingKey).
pub struct ExpandedVerifyingKey<P: Params> {
    bytes: Box<[u8]>,
    _params: PhantomData<P>,
}

impl<P: Params> ExpandedSigningKey<P> {
    pub(super) fn from_parts(seed: &[u8], o: &[u8], p1: Vec<u8>, s: SecretBytes) -> Self {
        debug_assert_eq!(s.len(), P::P2_LEN);
        Self {
            seed: SecretBytes::copy_of(seed),
            o: SecretBytes::copy_of(o),
            p1: p1.into_boxed_slice(),
            s,
            _params: PhantomData,
        }
    }

    /// Decodes a key.
    ///
    /// Only the length is checked. Signatures of a corrupted key do not
    /// verify. Prefer storing a [`CompactSigningKey`], which is smaller and
    /// always consistent.
    ///
    /// # Errors
    ///
    /// If `bytes` is not [`EXPANDED_SIGNING_KEY_LEN`](Sizes::EXPANDED_SIGNING_KEY_LEN) long.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, InvalidLength> {
        let () = P::VALID;
        InvalidLength::check(bytes, P::EXPANDED_SIGNING_KEY_LEN)?;
        let (seed, rest) = bytes.split_at(P::SECRET_SEED_LEN);
        let (o, rest) = rest.split_at(P::O_LEN);
        let (p1, s) = rest.split_at(P::P1_LEN);
        Ok(Self::from_parts(
            seed,
            o,
            p1.to_vec(),
            SecretBytes::copy_of(s),
        ))
    }

    /// Encodes the key.
    pub fn to_bytes(&self) -> SecretBytes {
        SecretBytes::from_vec([&*self.seed, &*self.o, &*self.p1, &*self.s].concat())
    }

    /// Derives the verifying key, in its large expanded form.
    ///
    /// To publish a key, prefer the small one from
    /// [`CompactSigningKey::expand_keypair`] or
    /// [`CompressedSigningKey::expand_keypair`](crate::CompressedSigningKey::expand_keypair).
    /// This key does not record which of them it came from, so it cannot
    /// return that form itself.
    ///
    /// The result is only safe to publish if this key is intact, which
    /// [`from_bytes`](Self::from_bytes) does not check: that of a corrupted key
    /// can reveal secrets.
    pub fn verifying_key(&self) -> ExpandedVerifyingKey<P> {
        let (p2, p3) = mq::recover_p2_and_p3::<P>(&self.p1, &self.s, &self.o);
        ExpandedVerifyingKey::from_raw([&*self.p1, &*p2, &*p3].concat().into_boxed_slice())
    }

    /// Returns the compact form of this key, if it has one.
    ///
    /// Returns `None` if the seed does not expand to the oil space, as for
    /// corrupted keys and those expanded from a
    /// [`CompressedSigningKey`](crate::CompressedSigningKey).
    pub fn to_compact(&self) -> Option<CompactSigningKey<P>> {
        let compact = CompactSigningKey::from_seed(self.seed.clone());
        let (_, o) = compact.expand_secret();
        (o == self.o).then_some(compact)
    }
}

impl<P: Params> ExpandedVerifyingKey<P> {
    pub(super) fn from_raw(bytes: Box<[u8]>) -> Self {
        debug_assert_eq!(bytes.len(), P::EXPANDED_VERIFYING_KEY_LEN);
        Self {
            bytes,
            _params: PhantomData,
        }
    }

    /// Decodes a key.
    ///
    /// # Errors
    ///
    /// If `bytes` is not [`EXPANDED_VERIFYING_KEY_LEN`](Sizes::EXPANDED_VERIFYING_KEY_LEN)
    /// long.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, InvalidLength> {
        let () = P::VALID;
        InvalidLength::check(bytes, P::EXPANDED_VERIFYING_KEY_LEN)?;
        Ok(Self::from_raw(bytes.into()))
    }

    /// Returns the encoded key.
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }
}

impl<P: Params> ZeroizeOnDrop for ExpandedSigningKey<P> {}

impl<P: Params> Clone for ExpandedSigningKey<P> {
    fn clone(&self) -> Self {
        Self {
            seed: self.seed.clone(),
            o: self.o.clone(),
            p1: self.p1.clone(),
            s: self.s.clone(),
            _params: PhantomData,
        }
    }
}

impl_try_from_bytes!(ExpandedSigningKey, ExpandedVerifyingKey);
impl_opaque_debug!(ExpandedSigningKey, ExpandedVerifyingKey);
impl_public_encoding!(ExpandedVerifyingKey);
impl_keypair!(ExpandedSigningKey, ExpandedVerifyingKey);
