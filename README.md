# `xnicherrust`

**alrobles Factory** · Pure `#![no_std]` zero-dependency Rust implementation of ellipsoidal ecological niche modeling kernels with 1-pass analytic gradients, zero-allocation `ucminfrust::ucminf_xptr()` BFGS optimization, and `v0.3.0` contract-verified `stopifnot()` preconditions donated from `xnicherrust.xr` via `xr build --pure-r`.

## Highlights (`v0.3.0`)

- **Zero Rust crate / C++ / Eigen / `pomp` dependencies:** builds as a pure `#![no_std]` static library (`src/rust/`) bridged via C99 `.Call` (`src/init.c`).
- **All 10 likelihood families:** `unweighted`, `presence_only`, `ip_weighted`, `weighted`, `skew_normal`, `skew_normal_weighted`, `skew_t`, `skew_t_weighted`, `ncst`, and `ncst_weighted`.
- **Closed-form & saddlepoint numerics:**
  - `skew_t` / `skew_t_weighted`: exact `0`-node Student-$t$ CDF reduction (`log_pt_and_grads` with dual-number Lentz continued fraction and Peizer–Pratt large-$\nu$ regime).
  - `ncst` / `ncst_weighted`: mode-centered double-exponential saddlepoint quadrature (`K = 36`, uniform `< 1e-10` accuracy across $r \in [0.5, 10^5]$).
- **1-pass analytic gradients (`4.3x–100.4x` vs `xnicher` C++):** $O(p^3)$ sufficient-statistic matrix identity + reverse-mode C-vine AD (`cvine_cholesky_vjp`) across all 10 families.
- **Full modeling workflow:** `#![no_std]` Sobol multi-start (`sobol_design`), `optimize_niche()`, `assess()`, `logLik()`, `AIC()`, `BIC()`, `compare_xnicher()`, `cv_xnicher()`, and block-wise `terra::SpatRaster` `predict()`.

## Quickstart

```r
library(xnicherrust)

fit <- optimize_niche(
  env_occ = example_env_occ_2d,
  env_m = example_env_m_2d[seq_len(1000L), ],
  num_starts = 5L,
  likelihood = "weighted",
  seed = 42L
)
print(fit)
assess(fit)
```
