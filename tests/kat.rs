//! Regenerates the round-3 known-answer files of the reference implementation
//! (<https://github.com/pqov/pqov>, tag `round3`) and checks them against its
//! `SHA256SUMS`, copied to `data/`.

use std::convert::Infallible;

use aes::{
    Aes256,
    cipher::{BlockCipherEncrypt, KeyInit},
};
use sha2::{Digest, Sha256};
use uov_crypto::{
    CompactSigningKey, Params, Sizes, UovIII, UovIp, UovIs, UovV,
    signature::{
        RandomizedSigner, Verifier,
        rand_core::{Rng, TryCryptoRng, TryRng},
    },
};

/// The AES-256-CTR DRBG of NIST's KAT harness.
struct NistDrbg {
    key: [u8; 32],
    v: u128,
}

impl NistDrbg {
    fn new(entropy: &[u8; 48]) -> Self {
        let mut drbg = Self { key: [0; 32], v: 0 };
        drbg.update(entropy);
        drbg
    }

    fn block(&mut self) -> [u8; 16] {
        self.v = self.v.wrapping_add(1);
        let mut block = self.v.to_be_bytes().into();
        Aes256::new(&self.key.into()).encrypt_block(&mut block);
        block.into()
    }

    fn update(&mut self, data: &[u8; 48]) {
        let mut temp = [0; 48];
        for chunk in temp.as_chunks_mut::<16>().0 {
            chunk.copy_from_slice(&self.block());
        }
        temp.iter_mut().zip(data).for_each(|(t, d)| *t ^= d);
        self.key.copy_from_slice(&temp[..32]);
        self.v = u128::from_be_bytes(temp[32..].try_into().unwrap());
    }
}

impl TryRng for NistDrbg {
    type Error = Infallible;

    fn try_next_u32(&mut self) -> Result<u32, Infallible> {
        unimplemented!("the KAT harness only draws bytes")
    }

    fn try_next_u64(&mut self) -> Result<u64, Infallible> {
        unimplemented!("the KAT harness only draws bytes")
    }

    fn try_fill_bytes(&mut self, dst: &mut [u8]) -> Result<(), Infallible> {
        for chunk in dst.chunks_mut(16) {
            chunk.copy_from_slice(&self.block()[..chunk.len()]);
        }
        self.update(&[0; 48]);
        Ok(())
    }
}

impl TryCryptoRng for NistDrbg {}

/// Running digest of a `.rsp` file.
struct Response(Sha256);

impl Response {
    fn new<P: Params>(variant: &str) -> Self {
        let q = 1 << <P::Field as uov_crypto::field::BinaryField>::BITS;
        let mut this = Self(Sha256::new());
        this.text(&format!("# OV({q},{},{})-{variant}\n\n", P::N, P::M));
        this
    }

    fn text(&mut self, s: &str) {
        self.0.update(s);
    }

    fn hex(&mut self, name: &str, value: &[u8]) {
        const DIGITS: &[u8; 16] = b"0123456789ABCDEF";
        self.text(name);
        self.text(" = ");
        let hex: Vec<u8> = value
            .iter()
            .flat_map(|b| [DIGITS[usize::from(b >> 4)], DIGITS[usize::from(b & 15)]])
            .collect();
        self.0.update(hex);
        self.text("\n");
    }

    fn check(self, directory: &str) {
        let digest: String = self
            .0
            .finalize()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        let expected = include_str!("data/SHA256SUMS")
            .lines()
            .find_map(|line| line.strip_suffix(&format!(" KAT/{directory}")))
            .expect("every variant is listed");
        assert_eq!(Some(&*digest), expected.split(' ').next(), "{directory}");
    }
}

fn check<P: Params>(name: &str) {
    let mut classic = Response::new::<P>("classic");
    let mut pkc = Response::new::<P>("pkc");
    let mut pkc_skc = Response::new::<P>("pkc-skc");

    let mut requests = NistDrbg::new(&core::array::from_fn(|i| i as u8));
    for count in 0..100 {
        let mut seed = [0; 48];
        requests.fill_bytes(&mut seed);
        let mut msg = vec![0; 33 * (count + 1)];
        requests.fill_bytes(&mut msg);

        let rng = &mut NistDrbg::new(&seed);
        let csk = CompactSigningKey::<P>::generate(rng);
        let (esk, cpk) = csk.expand_keypair();
        let epk = cpk.expand();
        let salt_state = (rng.key, rng.v);
        let signature = esk.sign_with_rng(rng, &msg);
        (rng.key, rng.v) = salt_state;
        assert_eq!(csk.sign_with_rng(rng, &msg), signature);

        epk.verify(&msg, &signature).unwrap();
        cpk.verify(&msg, &signature).unwrap();
        assert_eq!(csk.verifying_key(), cpk);

        assert_eq!(esk.verifying_key(), epk);

        let csk_bytes = csk.to_bytes();
        let esk_bytes = esk.to_bytes();
        assert_eq!(csk.expand().to_bytes(), esk_bytes);
        let signed = [&msg, signature.as_bytes()].concat();
        for (rsp, pk, sk) in [
            (&mut classic, epk.as_bytes(), &esk_bytes[..]),
            (&mut pkc, cpk.as_bytes(), &esk_bytes[..]),
            (&mut pkc_skc, cpk.as_bytes(), &csk_bytes[..]),
        ] {
            rsp.text(&format!("count = {count}\n"));
            rsp.hex("seed", &seed);
            rsp.text(&format!("mlen = {}\n", msg.len()));
            rsp.hex("msg", &msg);
            rsp.hex("pk", pk);
            rsp.hex("sk", sk);
            rsp.text(&format!("smlen = {}\n", signed.len()));
            rsp.hex("sm", &signed);
            rsp.text("\n");
        }
    }

    classic.check(name);
    pkc.check(&format!("{name}-pkc"));
    pkc_skc.check(&format!("{name}-pkc-skc"));
}

#[test]
fn uov_ip() {
    check::<UovIp>("Ip");
}

#[test]
fn uov_is() {
    check::<UovIs>("Is");
}

#[test]
fn uov_iii() {
    check::<UovIII>("III");
}

#[test]
fn uov_v() {
    check::<UovV>("V");
}

/// Table 4 of the specification.
#[test]
fn sizes_match_specification() {
    fn sizes<P: Params>() -> [usize; 5] {
        [
            P::EXPANDED_VERIFYING_KEY_LEN,
            P::EXPANDED_SIGNING_KEY_LEN,
            P::COMPACT_VERIFYING_KEY_LEN,
            P::SECRET_SEED_LEN,
            P::SIGNATURE_LEN,
        ]
    }
    assert_eq!(sizes::<UovIp>(), [321_300, 278_087, 46_591, 32, 135]);
    assert_eq!(sizes::<UovIs>(), [412_160, 348_704, 66_576, 32, 96]);
    assert_eq!(sizes::<UovIII>(), [1_347_912, 1_167_440, 189_232, 32, 209]);
    assert_eq!(sizes::<UovV>(), [3_232_320, 2_801_024, 446_992, 32, 275]);
}
