#![no_std]
#![forbid(unsafe_code)]
#![warn(missing_docs, rust_2018_idioms, unreachable_pub)]
#![doc = include_str!("../README.md")]

extern crate alloc;

#[macro_use]
mod macros;

mod error;
pub mod expander;
pub mod field;
mod keys;
mod linalg;
mod mq;
mod parallel;
pub mod params;
mod scheme;
mod secret;

pub use error::{GenerateError, InvalidLength, SeedError};
pub use keys::{
    CompactSigningKey, CompactVerifyingKey, ExpandedSigningKey, ExpandedVerifyingKey,
    compressed::{self, CompressedSigningKey, CompressedVerifyingKey},
};
pub use params::{Params, Sizes, UovIII, UovIp, UovIs, UovV};
pub use scheme::Signature;
pub use secret::SecretBytes;

pub use shake::{self, digest};
pub use signature;
