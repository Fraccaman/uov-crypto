//! Keys with their pseudorandom parts replaced by seeds.

use alloc::{boxed::Box, vec, vec::Vec};
use core::{fmt, marker::PhantomData};

use shake::digest::{ExtendableOutput, Update, XofReader};
use signature::rand_core::{CryptoRng, TryCryptoRng};
use zeroize::ZeroizeOnDrop;

use super::{ExpandedSigningKey, ExpandedVerifyingKey};
use crate::{
    InvalidLength,
    expander::PublicExpander,
    mq,
    params::{Layout, Params, Sizes},
    secret::SecretBytes,
};

/// The secret seed from which all keys derive (`csk` in the specification).
///
/// Every signature re-expands it; call [`expand`](Self::expand) to sign
/// repeatedly.
pub struct CompactSigningKey<P: Params> {
    seed: SecretBytes,
    _params: PhantomData<P>,
}

/// A verifying key with its pseudorandom part replaced by a seed (`cpk` in the
/// specification).
///
/// Every verification re-expands it; call [`expand`](Self::expand) to verify
/// repeatedly.
pub struct CompactVerifyingKey<P: Params> {
    bytes: Box<[u8]>,
    _params: PhantomData<P>,
}

/// Output of `Expand_sk` and `Expand_P`.
pub(crate) struct Expanded {
    pub(crate) public_seed: Box<[u8]>,
    /// Packed, column-major.
    pub(crate) o: SecretBytes,
    pub(crate) p1: Vec<u8>,
    pub(crate) p2: Vec<u8>,
}

impl<P: Params> CompactSigningKey<P> {
    /// Generates a key from a cryptographically secure generator.
    pub fn generate<R: CryptoRng + ?Sized>(rng: &mut R) -> Self {
        let Ok(key) = Self::try_generate(rng);
        key
    }

    /// Generates a key from a cryptographically secure generator that can
    /// fail, such as the operating system's.
    ///
    /// # Errors
    ///
    /// If the generator fails.
    pub fn try_generate<R: TryCryptoRng + ?Sized>(rng: &mut R) -> Result<Self, R::Error> {
        let () = P::VALID;
        let mut seed = SecretBytes::zeros(P::SECRET_SEED_LEN);
        rng.try_fill_bytes(&mut seed)?;
        Ok(Self::from_seed(seed))
    }

    /// Decodes a key.
    ///
    /// Any string of the right length is accepted, so it must come from a
    /// cryptographically secure source.
    ///
    /// # Errors
    ///
    /// If `bytes` is not [`SECRET_SEED_LEN`](Params::SECRET_SEED_LEN) long.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, InvalidLength> {
        let () = P::VALID;
        InvalidLength::check(bytes, P::SECRET_SEED_LEN)?;
        Ok(Self::from_seed(SecretBytes::copy_of(bytes)))
    }

    pub(super) fn from_seed(seed: SecretBytes) -> Self {
        debug_assert_eq!(seed.len(), P::SECRET_SEED_LEN);
        Self {
            seed,
            _params: PhantomData,
        }
    }

    /// Encodes the key.
    pub fn to_bytes(&self) -> SecretBytes {
        self.seed.clone()
    }

    pub(crate) fn seed(&self) -> &[u8] {
        &self.seed
    }

    /// Derives the expanded signing key.
    pub fn expand(&self) -> ExpandedSigningKey<P> {
        let Expanded { o, p1, p2, .. } = self.expand_parts();
        let s = mq::derive_s::<P>(&p1, p2, &o);
        ExpandedSigningKey::from_parts(&self.seed, &o, p1, s)
    }

    /// Derives the verifying key.
    pub fn verifying_key(&self) -> CompactVerifyingKey<P> {
        let Expanded {
            public_seed,
            o,
            p1,
            p2,
        } = self.expand_parts();
        CompactVerifyingKey::from_parts(&public_seed, &mq::derive_p3::<P>(&p1, p2, &o))
    }

    /// Derives both keys, faster than [`expand`](Self::expand) and
    /// [`verifying_key`](Self::verifying_key) separately.
    ///
    /// The signing key is expanded, for signing repeatedly. The verifying key
    /// is the small [`CompactVerifyingKey`], for publishing.
    pub fn expand_keypair(&self) -> (ExpandedSigningKey<P>, CompactVerifyingKey<P>) {
        let Expanded {
            public_seed,
            o,
            p1,
            p2,
        } = self.expand_parts();
        let (s, p3) = mq::derive_s_and_p3::<P>(&p1, p2, &o);
        (
            ExpandedSigningKey::from_parts(&self.seed, &o, p1, s),
            CompactVerifyingKey::from_parts(&public_seed, &p3),
        )
    }

    /// Derives the public seed and packed oil space (`Expand_sk` in the
    /// specification).
    pub(super) fn expand_secret(&self) -> (Box<[u8]>, SecretBytes) {
        let mut xof = P::Xof::default().chain(&*self.seed).finalize_xof();
        let mut public_seed = vec![0u8; P::PUBLIC_SEED_LEN].into_boxed_slice();
        xof.read(&mut public_seed);
        let mut o = SecretBytes::zeros(P::O_LEN);
        xof.read(&mut o);
        (public_seed, o)
    }

    pub(crate) fn expand_parts(&self) -> Expanded {
        let (public_seed, o) = self.expand_secret();
        let mut p1 = vec![0u8; P::P1_LEN + P::P2_LEN];
        P::Expander::expand(&public_seed, &mut p1);
        let p2 = p1.split_off(P::P1_LEN);
        Expanded {
            public_seed,
            o,
            p1,
            p2,
        }
    }
}

impl<P: Params> CompactVerifyingKey<P> {
    fn from_parts(public_seed: &[u8], p3: &[u8]) -> Self {
        Self {
            bytes: [public_seed, p3].concat().into_boxed_slice(),
            _params: PhantomData,
        }
    }

    /// Decodes a key.
    ///
    /// # Errors
    ///
    /// If `bytes` is not
    /// [`COMPACT_VERIFYING_KEY_LEN`](Sizes::COMPACT_VERIFYING_KEY_LEN) long.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, InvalidLength> {
        let () = P::VALID;
        InvalidLength::check(bytes, P::COMPACT_VERIFYING_KEY_LEN)?;
        Ok(Self {
            bytes: bytes.into(),
            _params: PhantomData,
        })
    }

    /// Returns the encoded key.
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Derives the expanded verifying key.
    pub fn expand(&self) -> ExpandedVerifyingKey<P> {
        let (seed, p3) = self.bytes.split_at(P::PUBLIC_SEED_LEN);
        let mut bytes = vec![0u8; P::EXPANDED_VERIFYING_KEY_LEN].into_boxed_slice();
        let (p1_p2, p3_out) = bytes.split_at_mut(P::P1_LEN + P::P2_LEN);
        P::Expander::expand(seed, p1_p2);
        p3_out.copy_from_slice(p3);
        ExpandedVerifyingKey::from_raw(bytes)
    }
}

impl<P: Params> ZeroizeOnDrop for CompactSigningKey<P> {}

impl<P: Params> Clone for CompactSigningKey<P> {
    fn clone(&self) -> Self {
        Self::from_seed(self.seed.clone())
    }
}

impl_try_from_bytes!(CompactSigningKey, CompactVerifyingKey);
impl_opaque_debug!(CompactSigningKey, CompactVerifyingKey);
impl_public_encoding!(CompactVerifyingKey);
impl_keypair!(CompactSigningKey, CompactVerifyingKey);
