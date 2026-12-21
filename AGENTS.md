# `xnicherrust` — Agent Instructions

- Brand and organization: **alrobles Factory**.
- Pure `#![no_std]` zero-dependency Rust core (`src/rust/`) compiled to a C-ABI `staticlib` and bridged via `src/init.c` (`ucminfrust_xptr_v1` `UcminfXptrWrap` compatible).
- Never hardcode host-specific paths or secrets in tracked files.
- Keep all `.rs` files `<= 800 LOC`.
- Required gates before commit:
  - `cargo fmt --manifest-path src/rust/Cargo.toml --all -- --check`
  - `cargo clippy --manifest-path src/rust/Cargo.toml --all-targets -- -D warnings`
  - `cargo test --manifest-path src/rust/Cargo.toml`
  - `R CMD check --as-cran --no-manual` with `0 errors, 0 warnings`.
