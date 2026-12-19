use alloc::{vec, vec::Vec};

use shake::digest::{ExtendableOutput, Update, XofReader};
use signature::{Error, RandomizedMultipartSigner, RandomizedSigner, rand_core::TryCryptoRng};

use super::{Signature, salted_hasher};
use crate::{
    CompactSigningKey, CompressedSigningKey, ExpandedSigningKey,
    field::{self, BinaryField},
    linalg, mq,
    params::{Layout, Params, Sizes},
    secret::SecretBytes,
};

/// Later columns that may fix a zero pivot of the linear system: 64 bits of a
/// row.
///
/// For a uniform system, the window rejects an invertible matrix with a
/// probability below 2^-62, as [`linalg::solve`] explains. The signature
/// then comes from the next counter: it is valid, but not the one that a full
/// search gives for the same salt.
const fn pivot_window<P: Params>() -> usize {
    64 / P::Field::BITS
}

/// Signs a message given in parts.
///
/// `system` maps the unpacked vinegar vector `v` to `v^T * S`, like
/// [`mq::vinegar_s`], and `v^T * P1 * v`.
fn sign<P: Params, R: TryCryptoRng + ?Sized>(
    seed: &[u8],
    o: &[u8],
    system: impl Fn(&[u8]) -> (SecretBytes, SecretBytes),
    rng: &mut R,
    msg: &[&[u8]],
) -> Result<Signature<P>, Error> {
    let mut salt = vec![0u8; P::SALT_LEN];
    rng.try_fill_bytes(&mut salt).map_err(|_| Error::new())?;

    let mut hasher = salted_hasher::<P>(msg, &salt);
    let mut target = vec![0u8; P::M_BYTES];
    hasher.clone().finalize_xof().read(&mut target);
    hasher.update(seed);

    for counter in 0..=u8::MAX {
        let mut packed_v = SecretBytes::zeros(P::V_BYTES);
        hasher
            .clone()
            .chain([counter])
            .finalize_xof()
            .read(&mut packed_v);
        let v = field::unpack::<P::Field>(&packed_v, P::V);

        let (mut system, mut rhs) = system(&v);
        field::add(&mut rhs, &target);
        system[P::M * P::M_BYTES..][..P::M_BYTES].copy_from_slice(&rhs);

        // Rejection reveals only that the discarded vinegar vector gave a
        // system that is singular, or that the window cannot solve.
        if let Some(x) = linalg::solve::<P::Field>(&mut system, P::M, pivot_window::<P>()) {
            return Ok(assemble(&packed_v, o, &x, &salt));
        }
    }
    Err(Error::new())
}

/// [`sign`] for keys that do not store `S`.
fn sign_implicit<P: Params, R: TryCryptoRng + ?Sized>(
    seed: &[u8],
    o: &[u8],
    p1: &[u8],
    p2: &[u8],
    rng: &mut R,
    msg: &[&[u8]],
) -> Result<Signature<P>, Error> {
    let o_rows = mq::unpack_o::<P>(o);
    let system = |v: &[u8]| {
        let v_p1 = mq::vinegar_p1::<P>(p1, v);
        let linear = mq::vinegar_s_implicit::<P>(p1, p2, &o_rows, v, &v_p1);
        (linear, mq::dot::<P>(&v_p1, v))
    };
    sign(seed, o, system, rng, msg)
}

/// Encodes the signature `(v + O * x, x)` and salt, for an unpacked `x`.
fn assemble<P: Params>(packed_v: &[u8], o: &[u8], x: &[u8], salt: &[u8]) -> Signature<P> {
    let mut bytes = Vec::with_capacity(P::SIGNATURE_LEN);
    bytes.extend_from_slice(packed_v);
    for (col, &xi) in o.chunks_exact(P::V_BYTES).zip(x) {
        P::Field::mul_add(&mut bytes, col, xi);
    }
    bytes.extend_from_slice(&field::pack::<P::Field>(x));
    bytes.extend_from_slice(salt);
    Signature::from_raw(bytes.into_boxed_slice())
}

impl<P: Params> RandomizedMultipartSigner<Signature<P>> for ExpandedSigningKey<P> {
    fn try_multipart_sign_with_rng<R: TryCryptoRng + ?Sized>(
        &self,
        rng: &mut R,
        msg: &[&[u8]],
    ) -> Result<Signature<P>, Error> {
        let system = |v: &[u8]| {
            let linear = mq::vinegar_s::<P>(&self.s, v);
            (linear, mq::vinegar_p1_vinegar::<P>(&self.p1, v))
        };
        sign(&self.seed, &self.o, system, rng, msg)
    }
}

impl<P: Params> RandomizedMultipartSigner<Signature<P>> for CompactSigningKey<P> {
    fn try_multipart_sign_with_rng<R: TryCryptoRng + ?Sized>(
        &self,
        rng: &mut R,
        msg: &[&[u8]],
    ) -> Result<Signature<P>, Error> {
        let parts = self.expand_parts();
        sign_implicit(self.seed(), &parts.o, &parts.p1, &parts.p2, rng, msg)
    }
}

impl<P: Params> RandomizedMultipartSigner<Signature<P>> for CompressedSigningKey<P> {
    fn try_multipart_sign_with_rng<R: TryCryptoRng + ?Sized>(
        &self,
        rng: &mut R,
        msg: &[&[u8]],
    ) -> Result<Signature<P>, Error> {
        let (_, public) = self.expand_parts();
        let o = self.oil_space();
        sign_implicit(self.seed(), o, &public.p1, &public.p2, rng, msg)
    }
}

macro_rules! impl_single_part_signer {
    ($($name:ident),* $(,)?) => {$(
        impl<P: Params> RandomizedSigner<Signature<P>> for $name<P> {
            fn try_sign_with_rng<R: TryCryptoRng + ?Sized>(
                &self,
                rng: &mut R,
                msg: &[u8],
            ) -> Result<Signature<P>, Error> {
                self.try_multipart_sign_with_rng(rng, &[msg])
            }
        }
    )*};
}

impl_single_part_signer!(ExpandedSigningKey, CompactSigningKey, CompressedSigningKey);
