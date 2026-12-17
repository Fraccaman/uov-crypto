//! Trait implementations shared by key and signature types.
//!
//! Deriving them would add needless bounds such as `P: PartialEq`.

/// [`TryFrom`] for types with `from_bytes`.
macro_rules! impl_try_from_bytes {
    ($($name:ident),* $(,)?) => {$(
        impl<P: Params> TryFrom<&[u8]> for $name<P> {
            type Error = InvalidLength;

            fn try_from(bytes: &[u8]) -> Result<Self, InvalidLength> {
                Self::from_bytes(bytes)
            }
        }
    )*};
}

/// Value semantics for types that wrap a public encoding, `bytes`.
macro_rules! impl_public_encoding {
    ($($name:ident),* $(,)?) => {$(
        impl<P: Params> Clone for $name<P> {
            fn clone(&self) -> Self {
                Self { bytes: self.bytes.clone(), _params: PhantomData }
            }
        }

        impl<P: Params> PartialEq for $name<P> {
            fn eq(&self, other: &Self) -> bool {
                self.bytes == other.bytes
            }
        }

        impl<P: Params> Eq for $name<P> {}

        impl<P: Params> AsRef<[u8]> for $name<P> {
            fn as_ref(&self) -> &[u8] {
                self.as_bytes()
            }
        }
    )*};
}

/// A `Debug` that omits the contents, which are secret or very long.
macro_rules! impl_opaque_debug {
    ($($name:ident),* $(,)?) => {$(
        impl<P: Params> fmt::Debug for $name<P> {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, concat!(stringify!($name), "<{}> {{ .. }}"), P::NAME)
            }
        }
    )*};
}

/// [`Keypair`](signature::Keypair) for types with `verifying_key`.
macro_rules! impl_keypair {
    ($name:ident, $verifying_key:ident) => {
        impl<P: Params> signature::Keypair for $name<P> {
            type VerifyingKey = $verifying_key<P>;

            fn verifying_key(&self) -> $verifying_key<P> {
                // The inherent method takes precedence over this one.
                $name::verifying_key(self)
            }
        }
    };
}
