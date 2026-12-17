use alloc::{vec, vec::Vec};

use proptest::prelude::*;
use shake::{
    Shake256,
    digest::{ExtendableOutput, Update, XofReader},
};

use super::p3_encoding::{prescribes_targets, restore, strip};
use crate::{
    UovIp, UovIs,
    params::{Layout, Params},
};

fn check<P: Params>(seed: &[u8], changed_bit: usize) {
    let xof = &mut Shake256::default().chain(seed).finalize_xof();
    let mut random = |len| -> Vec<u8> {
        let mut bytes = vec![0; len];
        xof.read(&mut bytes);
        bytes
    };
    // Other lengths would leave unused bits in the last bytes.
    let stripped = random(P::COMPRESSED_P3_LEN);
    let mut r = random(P::R_LEN);

    let mut p3 = vec![0; P::P3_LEN];
    restore::<P>(&stripped, &r, &mut p3);
    assert_eq!(&strip::<P>(&p3)[..], &stripped);
    assert!(prescribes_targets::<P>(&p3, &r));

    // Any single wrong target is noticed.
    let bit = changed_bit % (8 * P::R_LEN);
    r[bit / 8] ^= 1 << (bit % 8);
    assert!(!prescribes_targets::<P>(&p3, &r));
}

proptest! {
    #[test]
    fn stripping_inverts_restoring(seed: [u8; 32], changed_bit: usize) {
        check::<UovIp>(&seed, changed_bit);
        check::<UovIs>(&seed, changed_bit);
    }
}
