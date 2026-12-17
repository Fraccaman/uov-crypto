use alloc::boxed::Box;
use core::{fmt, marker::PhantomData};

use signature::SignatureEncoding;

use crate::{
    InvalidLength,
    params::{Layout, Params, Sizes},
};

/// A UOV signature: a preimage under the public map, followed by a salt.
pub struct Signature<P: Params> {
    bytes: Box<[u8]>,
    _params: PhantomData<P>,
}

impl<P: Params> Signature<P> {
    /// Decodes a signature.
    ///
    /// # Errors
    ///
    /// If `bytes` is not [`SIGNATURE_LEN`](Sizes::SIGNATURE_LEN) long.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, InvalidLength> {
        let () = P::VALID;
        InvalidLength::check(bytes, P::SIGNATURE_LEN)?;
        Ok(Self::from_raw(bytes.into()))
    }

    pub(super) fn from_raw(bytes: Box<[u8]>) -> Self {
        debug_assert_eq!(bytes.len(), P::SIGNATURE_LEN);
        Self {
            bytes,
            _params: PhantomData,
        }
    }

    /// Returns the encoded signature.
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    pub(super) fn preimage_and_salt(&self) -> (&[u8], &[u8]) {
        self.bytes.split_at(P::V_BYTES + P::M_BYTES)
    }
}

impl<P: Params> fmt::Debug for Signature<P> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Signature<{}>(", P::NAME)?;
        for b in &self.bytes {
            write!(f, "{b:02x}")?;
        }
        f.write_str(")")
    }
}

impl<P: Params> From<Signature<P>> for Box<[u8]> {
    fn from(signature: Signature<P>) -> Self {
        signature.bytes
    }
}

impl<P: Params> SignatureEncoding for Signature<P> {
    type Repr = Box<[u8]>;
}

impl_try_from_bytes!(Signature);
impl_public_encoding!(Signature);
