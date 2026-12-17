//! Key types, encodings and derivations.

mod compact;
pub mod compressed;
mod expanded;

pub use self::{
    compact::{CompactSigningKey, CompactVerifyingKey},
    expanded::{ExpandedSigningKey, ExpandedVerifyingKey},
};
