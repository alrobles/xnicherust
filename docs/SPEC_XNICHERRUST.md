# `xnicherrust` Specification — Clean-Room `#![no_std]` Rust Core for `xnicher`

**Organization:** alrobles Factory · **License:** GPL (>= 3)  
**Design:** Zero `Rcpp`, zero `Eigen`, zero `RcppParallel`, zero Rust crate dependencies. Pure `#![no_std]` Rust `staticlib` + C99 `.Call` bridge (`src/init.c`) compatible with `ucminfrust::ucminf_xptr()` (`ucminfrust_xptr_v1` `UcminfXptrWrap`).

---

## Migration Phases

### Phase 1 (Implemented & Differentially Verified)
1. **LKJ C-Vine Cholesky (`cvine.rs` + `math.rs`):**
   - `qbeta_sym(u, a)` for symmetric `Beta(a, a)` via log-Beta + modified Lentz regularized incomplete Beta + bracketed Newton/Halley inversion (`< 1e-14` accuracy).
   - `cvine_cholesky(v, d, eta)` matching Lewandowski, Kurowicka & Joe (2009) and `xnicher::cvine_cholesky` to `< 1e-11`.
2. **Multivariate Gaussian KDE (`kde.rs`):**
   - Scott's rule bandwidth (`s_j = max(sd_pop, 1e-8)`, `n^{-1/(p+4)}`) on row-major environmental matrices.
3. **Mahalanobis Habitat Suitability (`suitability.rs`):**
   - Column-major `env_dat_vec` triangular solve `z = L^{-1}(x - mu)`, `S(x) = exp(-0.5 ||z||^2)` (or `log S(x)`), returning `NA_REAL` on non-finite cells.
4. **Gaussian Ellipsoidal Likelihoods & Hybrid Analytic Gradients (`loglik.rs`):**
   - `presence_only`: `0.5 * n * log|Sigma| + 0.5 * sum_i q(x_i)`.
   - `ip_weighted`: `0.5 * sum_i q1(x_i) + sum_i log w(x_i) + n_occ * log_sum_exp(-0.5 * q2_j - log w(m_j))` + closed-form `mu`/`log_sigma` gradients + central-FD `v` gradient.
   - `weighted` (Jimenez & Soberon 2022 Eq. 5 + `PriorParams` ridge penalties on `mu`, `log_sigma`, `alpha`): `0.5 * sum_i q1(x_i) - sum_i log w(x_i) + n_occ * log_sum_exp(log w(m_j) - 0.5 * q2_j) + penalty(theta)` + hybrid analytic gradient.
5. **Zero-Allocation `ucminfrust_xptr_v1` Optimization (`lib.rs` + `src/init.c`):**
   - `create_niche_obj_ptr` builds a `UcminfXptrWrap` (`expected_n = 2*p + p*(p-1)/2`) executed directly by `ucminfrust::ucminf_xptr()` with zero R allocations in the inner loop.

### Phase 2 (Implemented & Differentially Verified)
- **Unweighted Gaussian (`unweighted`)** and **Skew-Normal (`skew_normal`, `skew_normal_weighted`)** using numerically stable `#![no_std]` `log_pnorm(z)` (`erfc`/`log1p` + 30-term backward Laplace Mills ratio continued fraction for `z < -10`).
- **Skew-t (`skew_t`, `skew_t_weighted`)** and **Non-Central Skew-t (`ncst`, `ncst_weighted`)** via 32-node standard Gauss-Laguerre quadrature (`GL_NODES_32`, `GL_WEIGHTS_32`) + `alpha_lambda` ridge penalty support (`10/10` likelihood families matching `xnicher` to `< 1e-10`).

### Phase 3 (Implemented & Differentially Verified)
- **Zero-Dependency `#![no_std]` Sobol Sequence (`sobol.rs`):** Deterministic 32-bit Gray-code Sobol generator up to 128D (`C_xnicherrust_sobol` / `sobol_design`), `get_range_df_niche`, `start_theta_multiple`, `get_ellipsoid_pars` — eliminating the `pomp` dependency.
- **Multi-Start Niche Optimizer (`R/optimize_niche.R`):** Full `optimize_niche` orchestrator across all 10 families with `warm_start` presence-only anchor, KDE subsampling, single-`NicheXptrCtx` reuse across all Sobol starts, and `best$env_occ_fingerprint` / `best$env_m_fingerprint`.
- **S3 Class, Information Criteria & Cross-Validation (`R/s3_ic_cv.R`):** `new_xnicher`, `print.xnicher`, `assess`, `assess.xnicher`, `logLik.xnicher`, `nobs.xnicher`, `AIC.xnicher`, `BIC.xnicher`, `compare_xnicher`, `cv_xnicher` (`kfold` and `loo`, supporting all 10 families via `ucminfrust::ucminf_xptr()`), and `print.xnicher_cv`.
- **Block-Wise `terra::SpatRaster` Prediction (`R/predict_terra.R`):** `habitat_suitability` and `predict.xnicher` with optional `Suggests: terra` (zero `checkmate` / `RcppParallel`), name-based layer reordering, and streaming tile evaluation via `niche_suitability`.
