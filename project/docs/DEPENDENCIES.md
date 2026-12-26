# Dependency policy

Goal: keep the crate graph small and auditable ("close to the machine").

* **Direct external dependencies: 1** (`burn` 0.22.1, `default-features = false`,
  features `std, flex, autodiff, optim, safetensors`).
* **Vendored:** `fslabsallocator` (pure Rust; its only dependency is `libc`).
* **Written in-house instead of pulled in:** tokenizer (vs `tokenizers`), config
  parser (vs `serde` + `toml`), JSON writer (vs `serde_json`), SHA-256 (vs
  `sha2`), RNG (vs `rand`), CLI parsing (vs `clap`), run store, calibration.
* **Measured transitive count:** `cargo tree -p foundry-cli -e normal` lists
  **155 unique crates**, almost all of them Burn's (`burn-flex`, `burn-autodiff`,
  `burn-store`, and their support crates). For comparison, Burn with
  `features = ["std","ndarray","autodiff","train"]` resolved to more than 180.
* `burn-flex` is Burn's pure-Rust CPU backend: no BLAS, no C toolchain, no
  `build.rs` in our own crates.

Further reductions (open):
1. Drop the `safetensors` feature by writing a ~150-line safetensors
   reader/writer over `Module::visit` (removes `burn-store` and its regex and
   pytorch-format deps).
2. Burn's `simd` and `rayon` features were tried in M3 and left off: no gain on one thread,
   about 1.6x on four, and M2 got slower on one thread (`WORKLOG.md` section 22).
3. Add `cargo deny` / `cargo vet` to CI.

Rule for new deps: no new external crate without a written reason in this file.
