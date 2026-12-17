//! Compressed public keys, following Beullens, *Compressing UOV/MAYO Public
//! Keys for Free* (ePrint 2026/3081).
//!
//! Standard key generation picks the oil space `O` at random and stores the
//! resulting oil-oil block `P3` in the public key. Here, the public seed also
//! expands to `N` pseudorandom targets `R`, and `O` is chosen column by column
//! so that the first `n_j = min((j - 1) * M, V)` coordinates of column `j` of
//! `P3` equal them. The verifier recomputes those coordinates, which shrinks
//! the NIST public keys by 3.4% to 6.9%.
//!
//! Only key generation and encodings differ: both key types expand into the
//! ordinary [`ExpandedSigningKey`] and [`ExpandedVerifyingKey`].
//!
//! This is *not* the round-3 scheme. Keys are not interchangeable with
//! [`CompactSigningKey`](crate::CompactSigningKey) and
//! [`CompactVerifyingKey`](crate::CompactVerifyingKey).

mod keygen;
mod p3_encoding;
#[cfg(test)]
mod tests;

use alloc::{boxed::Box, vec};
use core::{fmt, marker::PhantomData};

use signature::rand_core::{CryptoRng, TryCryptoRng};
use zeroize::ZeroizeOnDrop;

use self::keygen::{Generated, Public};
use super::{ExpandedSigningKey, ExpandedVerifyingKey};
use crate::{
    GenerateError, InvalidLength, SeedError,
    expander::PublicExpander,
    mq,
    params::{Layout, Params, Sizes},
    secret::SecretBytes,
};

/// Seeds tried before giving up. Each succeeds with probability at least 0.87,
/// so exhausting them indicates a broken random generator.
const MAX_ATTEMPTS: usize = 255;

/// A compressed signing key: the secret seed and the oil space.
///
/// The oil space is stored because recovering it from the seed requires a full
/// key generation.
pub struct CompressedSigningKey<P: Params> {
    seed: SecretBytes,
    /// Packed, column-major.
    o: SecretBytes,
    _params: PhantomData<P>,
}

/// A compressed verifying key: the public seed and the elements of `P3` it
/// does not prescribe.
pub struct CompressedVerifyingKey<P: Params> {
    bytes: Box<[u8]>,
    _params: PhantomData<P>,
}

/// Draws seeds until one is accepted.
fn draw<P: Params, R: TryCryptoRng + ?Sized>(
    rng: &mut R,
) -> Result<(CompressedSigningKey<P>, Generated), GenerateError<R::Error>> {
    let () = P::VALID;
    let mut seed = SecretBytes::zeros(P::SECRET_SEED_LEN);
    for _ in 0..MAX_ATTEMPTS {
        rng.try_fill_bytes(&mut seed).map_err(GenerateError::Rng)?;
        if let Some(generated) = keygen::generate::<P>(&seed) {
            let key = CompressedSigningKey::from_parts(&seed, &generated.o);
            return Ok((key, generated));
        }
    }
    Err(GenerateError::AttemptsExhausted)
}

impl<P: Params> CompressedSigningKey<P> {
    /// Generates a key from a cryptographically secure generator.
    ///
    /// # Panics
    ///
    /// If 255 consecutive seeds are rejected, which indicates a broken
    /// generator.
    pub fn generate<R: CryptoRng + ?Sized>(rng: &mut R) -> Self {
        Self::try_generate(rng).unwrap_or_else(|error| panic!("{error}"))
    }

    /// Generates a key from a cryptographically secure generator that can
    /// fail, such as the operating system's.
    ///
    /// # Errors
    ///
    /// - [`GenerateError::Rng`] if the generator fails.
    /// - [`GenerateError::AttemptsExhausted`] if 255 consecutive seeds are
    ///   rejected, which indicates a broken generator.
    pub fn try_generate<R: TryCryptoRng + ?Sized>(
        rng: &mut R,
    ) -> Result<Self, GenerateError<R::Error>> {
        Ok(draw(rng)?.0)
    }

    /// Generates both keys, faster than deriving the verifying key separately.
    ///
    /// # Panics
    ///
    /// As for [`generate`](Self::generate).
    pub fn generate_keypair<R: CryptoRng + ?Sized>(
        rng: &mut R,
    ) -> (Self, CompressedVerifyingKey<P>) {
        Self::try_generate_keypair(rng).unwrap_or_else(|error| panic!("{error}"))
    }

    /// Generates both keys from a generator that can fail, faster than
    /// deriving the verifying key separately.
    ///
    /// # Errors
    ///
    /// As for [`try_generate`](Self::try_generate).
    pub fn try_generate_keypair<R: TryCryptoRng + ?Sized>(
        rng: &mut R,
    ) -> Result<(Self, CompressedVerifyingKey<P>), GenerateError<R::Error>> {
        let (key, generated) = draw::<P, R>(rng)?;
        let Public { p1, p2, r } = generated.public;
        let p3 = mq::derive_p3::<P>(&p1, p2, &key.o);
        // Not checked for decoded keys, which may be corrupted.
        debug_assert!(
            p3_encoding::prescribes_targets::<P>(&p3, &r),
            "key generation did not prescribe the targets"
        );
        let verifying_key = CompressedVerifyingKey::from_parts(&generated.public_seed, &p3);
        Ok((key, verifying_key))
    }

    /// Generates the key determined by a secret seed.
    ///
    /// # Errors
    ///
    /// - [`SeedError::InvalidLength`] if `seed` is not
    ///   [`SECRET_SEED_LEN`](Params::SECRET_SEED_LEN) long.
    /// - [`SeedError::Rejected`] if key generation rejects the seed, as it
    ///   does for about 0.8% of seeds over GF(256) and 13% over GF(16) with
    ///   the NIST parameter sets. Draw another.
    pub fn from_seed(seed: &[u8]) -> Result<Self, SeedError> {
        let () = P::VALID;
        InvalidLength::check(seed, P::SECRET_SEED_LEN)?;
        let generated = keygen::generate::<P>(seed).ok_or(SeedError::Rejected)?;
        Ok(Self::from_parts(seed, &generated.o))
    }

    fn from_parts(seed: &[u8], o: &[u8]) -> Self {
        Self {
            seed: SecretBytes::copy_of(seed),
            o: SecretBytes::copy_of(o),
            _params: PhantomData,
        }
    }

    /// Decodes a key.
    ///
    /// Only the length is checked. Signatures of a corrupted key do not
    /// verify.
    ///
    /// # Errors
    ///
    /// If `bytes` is not
    /// [`COMPRESSED_SIGNING_KEY_LEN`](Sizes::COMPRESSED_SIGNING_KEY_LEN)
    /// long.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, InvalidLength> {
        let () = P::VALID;
        InvalidLength::check(bytes, P::COMPRESSED_SIGNING_KEY_LEN)?;
        let (seed, o) = bytes.split_at(P::SECRET_SEED_LEN);
        Ok(Self::from_parts(seed, o))
    }

    /// Encodes the key.
    pub fn to_bytes(&self) -> SecretBytes {
        SecretBytes::from_vec([&*self.seed, &*self.o].concat())
    }

    /// Returns the secret seed.
    pub fn seed(&self) -> &[u8] {
        &self.seed
    }

    /// Packed, column-major.
    pub(crate) fn oil_space(&self) -> &[u8] {
        &self.o
    }

    pub(crate) fn expand_parts(&self) -> (Box<[u8]>, Public) {
        let (public_seed, _) = keygen::secret_stream::<P>(&self.seed);
        let public = Public::expand::<P>(&public_seed);
        (public_seed, public)
    }

    /// Derives the expanded signing key.
    pub fn expand(&self) -> ExpandedSigningKey<P> {
        let (_, Public { p1, p2, .. }) = self.expand_parts();
        let s = mq::derive_s::<P>(&p1, p2, &self.o);
        ExpandedSigningKey::from_parts(&self.seed, &self.o, p1, s)
    }

    /// Derives the verifying key.
    ///
    /// The result is only safe to publish if this key is intact, which
    /// [`from_bytes`](Self::from_bytes) does not check: that of a corrupted key
    /// can reveal secrets.
    pub fn verifying_key(&self) -> CompressedVerifyingKey<P> {
        let (public_seed, Public { p1, p2, .. }) = self.expand_parts();
        let p3 = mq::derive_p3::<P>(&p1, p2, &self.o);
        CompressedVerifyingKey::from_parts(&public_seed, &p3)
    }

    /// Derives both keys, faster than [`expand`](Self::expand) and
    /// [`verifying_key`](Self::verifying_key) separately.
    ///
    /// The signing key is expanded, for signing repeatedly. The verifying key
    /// is the small [`CompressedVerifyingKey`], for publishing. As for
    /// [`verifying_key`](Self::verifying_key), it is only safe to publish if
    /// this key is intact.
    pub fn expand_keypair(&self) -> (ExpandedSigningKey<P>, CompressedVerifyingKey<P>) {
        let (public_seed, Public { p1, p2, .. }) = self.expand_parts();
        let (s, p3) = mq::derive_s_and_p3::<P>(&p1, p2, &self.o);
        (
            ExpandedSigningKey::from_parts(&self.seed, &self.o, p1, s),
            CompressedVerifyingKey::from_parts(&public_seed, &p3),
        )
    }
}

impl<P: Params> CompressedVerifyingKey<P> {
    fn from_parts(public_seed: &[u8], p3: &[u8]) -> Self {
        Self {
            bytes: [public_seed, &p3_encoding::strip::<P>(p3)]
                .concat()
                .into_boxed_slice(),
            _params: PhantomData,
        }
    }

    /// Decodes a key.
    ///
    /// # Errors
    ///
    /// If `bytes` is not
    /// [`COMPRESSED_VERIFYING_KEY_LEN`](Sizes::COMPRESSED_VERIFYING_KEY_LEN)
    /// long.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, InvalidLength> {
        let () = P::VALID;
        InvalidLength::check(bytes, P::COMPRESSED_VERIFYING_KEY_LEN)?;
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
        let (seed, stripped) = self.bytes.split_at(P::PUBLIC_SEED_LEN);
        // `P3` is at least as long as the targets, so expand them in its
        // place.
        let p3_start = P::P1_LEN + P::P2_LEN;
        let mut bytes = vec![0u8; P::EXPANDED_VERIFYING_KEY_LEN].into_boxed_slice();
        P::Expander::expand(seed, &mut bytes[..p3_start + P::R_LEN]);
        let p3 = &mut bytes[p3_start..];
        let r = p3[..P::R_LEN].to_vec();
        p3[..P::R_LEN].fill(0);
        p3_encoding::restore::<P>(stripped, &r, p3);
        ExpandedVerifyingKey::from_raw(bytes)
    }
}

impl<P: Params> ZeroizeOnDrop for CompressedSigningKey<P> {}

impl<P: Params> Clone for CompressedSigningKey<P> {
    fn clone(&self) -> Self {
        Self::from_parts(&self.seed, &self.o)
    }
}

impl_try_from_bytes!(CompressedSigningKey, CompressedVerifyingKey);
impl_opaque_debug!(CompressedSigningKey, CompressedVerifyingKey);
impl_public_encoding!(CompressedVerifyingKey);
impl_keypair!(CompressedSigningKey, CompressedVerifyingKey);
