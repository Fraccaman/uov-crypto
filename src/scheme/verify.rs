use alloc::vec;

use shake::digest::{ExtendableOutput, XofReader};
use signature::{Error, MultipartVerifier, Verifier};

use super::{Signature, salted_hasher};
use crate::{
    CompactVerifyingKey, CompressedVerifyingKey, ExpandedVerifyingKey, field, mq,
    params::{Layout, Params},
};

impl<P: Params> MultipartVerifier<Signature<P>> for ExpandedVerifyingKey<P> {
    fn multipart_verify(&self, msg: &[&[u8]], signature: &Signature<P>) -> Result<(), Error> {
        let (preimage, salt) = signature.preimage_and_salt();
        let mut target = vec![0u8; P::M_BYTES];
        salted_hasher::<P>(msg, salt)
            .finalize_xof()
            .read(&mut target);

        let s = field::unpack::<P::Field>(preimage, P::N);
        if mq::evaluate_public::<P>(self.as_bytes(), &s) == target {
            Ok(())
        } else {
            Err(Error::new())
        }
    }
}

impl<P: Params> MultipartVerifier<Signature<P>> for CompactVerifyingKey<P> {
    fn multipart_verify(&self, msg: &[&[u8]], signature: &Signature<P>) -> Result<(), Error> {
        self.expand().multipart_verify(msg, signature)
    }
}

impl<P: Params> MultipartVerifier<Signature<P>> for CompressedVerifyingKey<P> {
    fn multipart_verify(&self, msg: &[&[u8]], signature: &Signature<P>) -> Result<(), Error> {
        self.expand().multipart_verify(msg, signature)
    }
}

macro_rules! impl_single_part_verifier {
    ($($name:ident),* $(,)?) => {$(
        impl<P: Params> Verifier<Signature<P>> for $name<P> {
            fn verify(&self, msg: &[u8], signature: &Signature<P>) -> Result<(), Error> {
                self.multipart_verify(&[msg], signature)
            }
        }
    )*};
}

impl_single_part_verifier!(
    ExpandedVerifyingKey,
    CompactVerifyingKey,
    CompressedVerifyingKey
);
