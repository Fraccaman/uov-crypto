//! Secrets must not survive in freed heap memory.

use std::{
    alloc::{GlobalAlloc, Layout, System},
    sync::{
        Mutex,
        atomic::{AtomicUsize, Ordering},
    },
};

use getrandom::{SysRng, rand_core::UnwrapErr};
use uov_crypto::{
    CompactSigningKey, CompressedSigningKey, ExpandedSigningKey, Params, UovIp, UovIs,
    signature::RandomizedSigner,
};

/// Bytes that identify a secret.
const LEN: usize = 16;

/// Searches memory for secrets when it is freed.
struct Inspector;

static SECRETS: Mutex<[Option<[u8; LEN]>; 2]> = Mutex::new([None; 2]);
static LEAKS: AtomicUsize = AtomicUsize::new(0);
/// The secrets are global, so tests take turns.
static TURN: Mutex<()> = Mutex::new(());

#[global_allocator]
static ALLOCATOR: Inspector = Inspector;

// SAFETY: forwards to the system allocator. `realloc` defaults to `alloc`, a
// copy and `dealloc`, so it is inspected too.
unsafe impl GlobalAlloc for Inspector {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // Zeroed, so that `dealloc` never reads uninitialized memory.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        let block = unsafe { core::slice::from_raw_parts(ptr, layout.size()) };
        let secrets = *SECRETS.lock().unwrap();
        for secret in secrets.iter().flatten() {
            if block.windows(LEN).any(|window| window == secret) {
                LEAKS.fetch_add(1, Ordering::Relaxed);
            }
        }
        unsafe { System.dealloc(ptr, layout) }
    }
}

/// Counts freed blocks that contain the start of a secret while `f` runs.
fn leaks(secrets: [&[u8]; 2], f: impl FnOnce()) -> usize {
    let secrets = secrets.map(|secret| Some(secret[..LEN].try_into().unwrap()));
    LEAKS.store(0, Ordering::Relaxed);
    *SECRETS.lock().unwrap() = secrets;
    f();
    *SECRETS.lock().unwrap() = [None; 2];
    LEAKS.load(Ordering::Relaxed)
}

fn check<P: Params>() {
    let _turn = TURN.lock().unwrap();
    let rng = &mut UnwrapErr(SysRng);

    // The expanded key starts with the seed, followed by the oil space.
    let compact = CompactSigningKey::<P>::generate(rng).to_bytes();
    let expanded = CompactSigningKey::<P>::from_bytes(&compact)
        .unwrap()
        .expand()
        .to_bytes();
    let secrets = [&compact[..], &expanded[P::SECRET_SEED_LEN..]];
    let count = leaks(secrets, || {
        let key = CompactSigningKey::<P>::from_bytes(&compact).unwrap();
        let _ = key.sign_with_rng(rng, b"message");
        let _ = key.verifying_key();
        let (expanded, _) = key.expand_keypair();
        let _ = expanded.clone().sign_with_rng(rng, b"message");
        let _ = expanded.verifying_key();
        let _ = expanded.to_compact();
        let _ = ExpandedSigningKey::<P>::from_bytes(&expanded.to_bytes());
    });
    assert_eq!(count, 0, "{}", P::NAME);

    let compressed = CompressedSigningKey::<P>::generate(rng).to_bytes();
    let secrets = [&compressed[..], &compressed[P::SECRET_SEED_LEN..]];
    let count = leaks(secrets, || {
        let seed = &compressed[..P::SECRET_SEED_LEN];
        let key = CompressedSigningKey::<P>::from_seed(seed).unwrap();
        let _ = key.sign_with_rng(rng, b"message");
        let _ = key.expand_keypair();
        let _ = key.clone().expand();
        let _ = key.to_bytes();
    });
    assert_eq!(count, 0, "compressed {}", P::NAME);
}

#[test]
fn freed_memory_contains_no_secrets() {
    check::<UovIp>();
    check::<UovIs>();
}

/// Checks the check itself.
#[test]
fn leaks_are_detected() {
    let _turn = TURN.lock().unwrap();
    let secret = [0x5a; LEN];
    assert_eq!(leaks([&secret; 2], || drop(secret.to_vec())), 2);
}
