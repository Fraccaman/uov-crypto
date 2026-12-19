# List the available recipes.
default:
    @just --list

# Format Rust and TOML files.
fmt:
    cargo fmt --all
    taplo fmt

# Check Rust formatting.
fmt-check:
    cargo fmt --all --check

# Check TOML formatting.
taplo-check:
    taplo fmt --check

# Lint all targets, with every feature, the default ones and none.
clippy:
    cargo clippy --locked --all-targets --all-features -- -D warnings
    cargo clippy --locked --all-targets -- -D warnings
    cargo clippy --locked --all-targets --no-default-features -- -D warnings

# Run the tests; extra arguments go to cargo, e.g. `just test --all-features`.
test *args:
    cargo test --locked {{ args }}

# Build the library for WebAssembly, with every feature and with none.
wasm-check:
    cargo build --locked --target wasm32-unknown-unknown
    cargo build --locked --target wasm32-unknown-unknown --all-features
    cargo build --locked --target wasm32-unknown-unknown --no-default-features

# Run the tests on WebAssembly (needs `wasmtime`); extra arguments go to cargo.
wasm-test *args:
    CARGO_TARGET_WASM32_WASIP1_RUNNER="wasmtime --dir=." cargo test --locked --target wasm32-wasip1 {{ args }}

# Prebuilt `cargo-fuzz` defaults to musl, which sanitizers do not support.
# Fuzz one target for some seconds (needs nightly and `cargo-fuzz`).
fuzz target seconds="60":
    cargo +nightly fuzz run --target "$(rustc +nightly --print host-tuple)" {{ target }} -- -max_total_time={{ seconds }}

# Proofs that `just kani` checks at a time. Some take over 10 GB of memory.
kani_jobs := "4"

# Check the proofs (needs `kani-verifier`); e.g. `just kani --harness linalg`.
kani *args:
    cargo kani --no-default-features --features simd --output-format terse -j {{ kani_jobs }} {{ args }}

# Build the benchmarks and run them under CodSpeed (needs `cargo-codspeed`).
codspeed-build:
    cargo codspeed build --locked -m simulation

codspeed-run:
    cargo codspeed run -m simulation
