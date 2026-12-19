use alloc::{vec, vec::Vec};

use proptest::prelude::*;
use shake::{
    Shake128, Shake256,
    digest::{ExtendableOutput, Update, XofReader},
};

use super::*;
use crate::{
    UovIp, UovIs,
    expander::XofExpander,
    field::{self, BinaryField, Gf16, Gf256},
    params::{Layout, Params, Sizes},
    secret::SecretBytes,
};

macro_rules! test_params {
    ($name:ident, $field:ty, $n:literal, $m:literal) => {
        #[derive(Clone, Copy, Debug)]
        struct $name;

        impl Params for $name {
            type Field = $field;
            type Xof = Shake256;
            type Expander = XofExpander<Shake128>;

            const NAME: &'static str = stringify!($name);
            const N: usize = $n;
            const M: usize = $m;
        }
    };
}

// M-vectors of 3, 5 and 17 bytes, around the 16 bytes of SIMD vectors.
test_params!(Nibbles, Gf16, 26, 6);
test_params!(Short, Gf256, 13, 5);
test_params!(Long, Gf256, 44, 17);

/// GF(256) as a user could implement it, with the default kernels.
struct Custom;

impl BinaryField for Custom {
    const BITS: usize = 8;

    fn mul(a: u8, b: u8) -> u8 {
        Gf256::mul(a, b)
    }

    fn inv(a: u8) -> u8 {
        Gf256::inv(a)
    }

    fn mul_add(acc: &mut [u8], a: &[u8], scalar: u8) {
        Gf256::mul_add(acc, a, scalar);
    }
}

// `UovIp` with the default kernels.
test_params!(IpCustom, Custom, 119, 45);

/// Arbitrary key material, which need not come from a seed.
struct Instance {
    p1: Vec<u8>,
    p2: Vec<u8>,
    /// Columns of `O`, unpacked.
    o_cols: Vec<Vec<u8>>,
    /// Packed, column-major.
    o: Vec<u8>,
    /// Unpacked vinegar vector.
    v: Vec<u8>,
    /// Unpacked oil coordinates.
    x: Vec<u8>,
}

fn elements<P: Params>(xof: &mut impl XofReader, len: usize) -> Vec<u8> {
    let mut bytes = vec![0; len];
    xof.read(&mut bytes);
    for b in &mut bytes {
        *b &= 0xff >> (8 - P::Field::BITS);
    }
    bytes
}

impl Instance {
    fn new<P: Params>(seed: &[u8]) -> Self {
        let xof = &mut Shake256::default().chain(seed).finalize_xof();
        let o_cols: Vec<_> = (0..P::M).map(|_| elements::<P>(xof, P::V)).collect();
        let mut p1 = vec![0; P::P1_LEN];
        xof.read(&mut p1);
        let mut p2 = vec![0; P::P2_LEN];
        xof.read(&mut p2);
        Self {
            p1,
            p2,
            o: o_cols
                .iter()
                .flat_map(|col| field::pack::<P::Field>(col).to_vec())
                .collect(),
            o_cols,
            v: elements::<P>(xof, P::V),
            x: elements::<P>(xof, P::M),
        }
    }

    /// The vector `(v + O * x, x)`, unpacked.
    fn preimage<P: Params>(&self, v: &[u8]) -> Vec<u8> {
        let mut s = v.to_vec();
        for (col, &xi) in self.o_cols.iter().zip(&self.x) {
            for (r, &oi) in s.iter_mut().zip(col) {
                *r ^= P::Field::mul(oi, xi);
            }
        }
        s.extend(&self.x);
        s
    }
}

/// The public map by its definition, one element at a time.
fn reference_public<P: Params>(pk: &[u8], s: &[u8]) -> Vec<u8> {
    let (v, n) = (P::V, P::N);
    let p1 = (0..v).flat_map(|i| (i..v).map(move |j| (i, j)));
    let p2 = (0..v).flat_map(|i| (v..n).map(move |j| (i, j)));
    let p3 = (v..n).flat_map(|i| (i..n).map(move |j| (i, j)));

    let mut out = vec![0; P::M];
    let mut coefficients = pk.chunks_exact(P::M_BYTES);
    for (i, j) in p1.chain(p2).chain(p3) {
        let coefficient = coefficients.next().unwrap();
        let monomial = P::Field::mul(s[i], s[j]);
        for (k, r) in out.iter_mut().enumerate() {
            *r ^= P::Field::mul(field::get::<P::Field>(coefficient, k), monomial);
        }
    }
    assert!(coefficients.next().is_none());
    field::pack::<P::Field>(&out).to_vec()
}

fn check_public<P: Params>(seed: &[u8]) {
    let xof = &mut Shake256::default().chain(seed).finalize_xof();
    let mut pk = vec![0; P::EXPANDED_VERIFYING_KEY_LEN];
    xof.read(&mut pk);
    let mut s = elements::<P>(xof, P::N);
    // Zeros are skipped.
    s[seed[0] as usize % P::N] = 0;
    assert_eq!(
        evaluate_public::<P>(&pk, &s),
        reference_public::<P>(&pk, &s)
    );
}

/// Checks the trapdoor against the public map, which defines it.
fn check_trapdoor<P: Params>(seed: &[u8]) {
    let key = Instance::new::<P>(seed);
    let (s, p3) = derive_s_and_p3::<P>(&key.p1, key.p2.clone(), &key.o);
    let pk = [&key.p1[..], &key.p2, &p3].concat();

    // The map vanishes on the oil space.
    let oil = key.preimage::<P>(&vec![0; P::V]);
    assert_eq!(evaluate_public::<P>(&pk, &oil), vec![0; P::M_BYTES]);

    // Given v, it is linear in x: v^T * P1 * v + v^T * S * x.
    let v_p1 = vinegar_p1::<P>(&key.p1, &key.v);
    let linear = vinegar_s::<P>(&s, &key.v);
    let mut want = dot::<P>(&v_p1, &key.v);
    assert_eq!(vinegar_p1_vinegar::<P>(&key.p1, &key.v), want);
    for (col, &xi) in linear.chunks_exact(P::M_BYTES).zip(&key.x) {
        P::Field::mul_add(&mut want, col, xi);
    }
    let preimage = key.preimage::<P>(&key.v);
    assert_eq!(evaluate_public::<P>(&pk, &preimage), &want[..]);

    let o_rows = unpack_o::<P>(&key.o);
    let implicit = vinegar_s_implicit::<P>(&key.p1, &key.p2, &o_rows, &key.v, &v_p1);
    assert_eq!(implicit, linear);
}

/// Checks the other derivations against [`derive_s_and_p3`].
fn check_derivations<P: Params>(seed: &[u8]) {
    let Instance {
        p1, p2, o_cols, o, ..
    } = &Instance::new::<P>(seed);
    let mb = P::M_BYTES;
    let (s, p3) = derive_s_and_p3::<P>(p1, p2.clone(), o);
    assert_eq!(derive_s::<P>(p1, p2.clone(), o), s);
    assert_eq!(derive_p3::<P>(p1, p2.clone(), o), p3);
    assert_eq!(
        recover_p2_and_p3::<P>(p1, &s, o),
        (SecretBytes::copy_of(p2), p3)
    );

    for (i, o_col) in o_cols.iter().enumerate() {
        let column: Vec<u8> = s
            .chunks_exact(P::M * mb)
            .flat_map(|row| &row[i * mb..][..mb])
            .copied()
            .collect();
        assert_eq!(&s_column::<P>(p1, p2, i, o_col)[..], &column);

        let all = vinegar_s::<P>(p2, o_col);
        for (j, want) in all.chunks_exact(mb).take(P::M).enumerate() {
            assert_eq!(&p2_column_dot::<P>(p2, j, o_col)[..], want);
        }
    }
}

/// Checks that `P` and `Q`, which differ only in their kernels, derive the same
/// keys.
fn check_same_keys<P: Params, Q: Params>(seed: &[u8]) {
    let Instance { p1, p2, o, .. } = &Instance::new::<P>(seed);
    let (s, p3) = derive_s_and_p3::<P>(p1, p2.clone(), o);
    assert_eq!(derive_s_and_p3::<Q>(p1, p2.clone(), o), (s, p3));
}

proptest! {
    #[test]
    fn public_map_matches_its_definition(seed: [u8; 32]) {
        check_public::<Nibbles>(&seed);
        check_public::<Short>(&seed);
        check_public::<Long>(&seed);
    }

    #[test]
    fn trapdoor_inverts_the_public_map(seed: [u8; 32]) {
        check_trapdoor::<Nibbles>(&seed);
        check_trapdoor::<Short>(&seed);
        check_trapdoor::<Long>(&seed);
    }

    #[test]
    fn derivations_agree(seed: [u8; 32]) {
        check_derivations::<Nibbles>(&seed);
        check_derivations::<Short>(&seed);
        check_derivations::<Long>(&seed);
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(8))]

    /// Rows here are long enough for several blocks of monomials.
    #[test]
    fn nist_parameters_match_the_definition(seed: [u8; 32]) {
        check_public::<UovIp>(&seed);
        check_public::<UovIs>(&seed);
        check_trapdoor::<UovIp>(&seed);
        check_trapdoor::<UovIs>(&seed);
    }

    /// M-vectors here are long enough for the kernel of matrix products.
    #[test]
    fn nist_derivations_agree(seed: [u8; 32]) {
        check_derivations::<UovIp>(&seed);
        check_same_keys::<UovIp, IpCustom>(&seed);
    }
}
