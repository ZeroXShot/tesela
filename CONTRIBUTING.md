# Contributing

Thanks for your interest in Tesela. Issues and pull requests are welcome; for larger changes, please open an
issue first to agree on the approach.

## Building and testing

The Rust toolchain is pinned in `rust-toolchain.toml` (rustup installs it on first use); a C compiler is needed
for the vendored LZ4.

```sh
cargo test --workspace --exclude tesela-python          # Rust tests, incl. the python-blosc2 reference files
cargo test -p tesela --no-default-features              # without memory mapping
cargo test --release --manifest-path fuzz/Cargo.toml    # fuzz target bodies over mutated reference files
cargo clippy --workspace --all-targets -- -D warnings
cargo fmt --all --check

# Python bindings, against python-blosc2, acvl_utils and nnU-Net
cd crates/tesela-python && maturin develop --release && pytest -q tests

# Fuzzing proper (nightly and cargo-fuzz)
cargo +nightly fuzz run frame_open
```

The Python tests compare Tesela with python-blosc2 and nnU-Net; tests whose dependency is missing are skipped,
so run them in an environment that has `nnunetv2` installed. CI runs them against the released nnU-Net (2.8)
and its development branch (2.9), which store case properties differently.

## Rules that keep Tesela trustworthy

- **Bit-exact reads.** Every array Tesela returns must equal python-blosc2's, byte for byte. New read paths need
  a test against python-blosc2 (`tests/test_array.py`) or the reference files in `crates/tesela/tests/data`
  (regenerate them with `make.py`, which records the python-blosc2 version, only on purpose).
- **Same compressed blocks.** Tesela writes the blocks python-blosc2 writes for the same input and parameters
  (`writes_the_chunks_python_blosc2_wrote`, `tests/test_write.py`). A change to the encoder that breaks this
  needs a strong reason and an ADR in `docs/decisions/`.
- **Deterministic output.** The bytes written must not depend on the number of threads.
- **No new `unsafe`** outside the three places listed in [SECURITY.md](SECURITY.md) without discussing it first.
- **Claims need evidence.** Performance changes come with the benchmark that shows them (`bench/`, see
  [docs/evaluation.md](docs/evaluation.md)): before and after, same machine, and the CSV.

## Style

`rustfmt` and `clippy` as configured in the repository; documentation on every public item (`missing_docs` is a
warning, and CI denies warnings). Prefer plain loops and slices over abstractions until a second use exists.
