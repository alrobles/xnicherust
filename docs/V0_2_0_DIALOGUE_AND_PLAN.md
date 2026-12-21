# `xnicherrust v0.2.0` & `ucminfrust v0.3.0` — Multi-Agent Dialogue & Continuous-Improvement Plan

**Organization:** alrobles Factory  
**Review Protocol:** 100% local 2-round, 4-seat adversarial design dialogue (`POLICY-ku-network-separation.md` compliant; zero KU/SSH contact).

---

## 1. Multi-Agent Forum Composition & Adjudicated Resolutions

| Seat | Specialist Role | Core Mandate | Key Adjudication |
|---|---|---|---|
| **Seat 1** | Parametric Generalization & Identifiability | New ecological niche likelihoods, normalizing constants, gradients | Ship orthogonal **14-family hierarchy (`0..=13`)**: add `power_exp_skew[_weighted]` (`10, 11`) and `shifted_ncst[_weighted]` (`12, 13`); **drop `whitened_skew`**. |
| **Seat 2** | Batch BFGS & OpenMP Systems Architect | Zero-overhead multi-start/CV execution, `ucminfrust` C-callable ABI | Register `ucminfrust_work_len` & `ucminfrust_xptr_run_c` in `ucminfrust v0.3.0` (`inst/include/ucminfrust_api.h`); replace POSIX `lgamma` (`MT-Unsafe race:signgam`) with pure `#![no_std]` `m_lgamma`; implement `C_xnicherrust_optimize_batch` & `C_xnicherrust_cv_batch`. |
| **Seat 3** | Spatial Projection & SIMD Kernel Engineer | Asymmetric suitability projection, exact mode finder, SIMD tiling | Default `type = "kernel"` normalized by exact whitened mode $\hat{x}_{\mathrm{mode}}$ (1D ray for `skew_normal`/`skew_t`/`power_exp_skew`, 2D Gram–Schmidt subspace for `ncst`/`shifted_ncst`); 64-pixel SoA tile + OpenMP C bridge. |
| **Seat 4** | Statistical Inference & `xr`-Typing Referee | Penalized `df_eff`, spatial-block CV (`fold_ids`), `.xr` static typing | Exact diagonal penalty Hessian $P = \operatorname{diag}(2 w_j) \succeq 0$, PSD projection of $H_{\mathrm{unpen}} = H_{\mathrm{pen}} - P$ prior to inversion, `fold_ids` block CV with per-fold center hygiene, append-only `.xr` signatures. |

---

## 2. Critical Cross-Seat Technical Decisions

### 2.1 Why `whitened_skew` Was Dropped
Because $L_{\text{corr}}(v)$ is invertible everywhere on $\mathbb{R}^p$, $\tilde{\alpha} = L_{\text{corr}}(v)^\top\alpha \iff \alpha = L_{\text{corr}}(v)^{-\top}\tilde{\alpha}$ is a global linear diffeomorphism. The unpenalized likelihood family, MLE, `logLik`, `AIC`/`BIC`, and predicted suitability surfaces are **100% identical** to `skew_normal`, while $\tilde{\alpha}_k$ breaks column-permutation equivariance via Gram–Schmidt Cholesky ordering.

### 2.2 Standardized Dimensionless $\tilde{\delta} = D_\sigma^{-1}\delta$ in `shifted_ncst`
`shifted_ncst[_weighted]` models $T = \mu + (X_0 + \delta)/\sqrt{Y/r}$ ($X_0 \sim \mathrm{SN}_p(0, \Sigma, \alpha)$, $Y \sim \chi^2_r$), restoring exact translation equivariance ($T + c \iff \mu + c$).
- Storing dimensionless $\tilde{\delta} = D_\sigma^{-1}\delta$ in `theta[3p+n_v+1 .. 4p+n_v+1]` eliminates $\log\sigma$ coupling and yields a constant diagonal PSD penalty Hessian $P_{\tilde{\delta}} = 2\lambda_\delta I_p \succeq 0$.
- By contrast, penalizing raw $\delta$ via $\lambda_\delta(\delta_k/\sigma_k)^2$ yields a $2\times 2$ $(\delta_k, \log\sigma_k)$ Hessian determinant $-8\lambda_\delta^2 \delta_k^2 / \sigma_k^4 < 0$ (strictly indefinite).
- Nesting: $\mu = 0, \tilde{\delta} = D_\sigma^{-1}\xi$ recovers raw `ncst[_weighted]` (`< 1e-14`); $\tilde{\delta} = 0$ recovers `skew_t[_weighted]` (`< 1e-10`).

### 2.3 Closed-Form `power_exp_skew` ($\beta = \tfrac{1}{2} + e^{\eta_\beta} > \tfrac{1}{2}$)
- Exact $\mathbb{R}^p$ normalizer via Azzalini's lemma and spherical integration:
  $$c_{\text{PE}}(\beta, p) = \frac{p}{2}\left(\frac{1}{\beta} - 1\right)\ln 2 - \ln\beta + \ln\Gamma\!\left(\frac{p}{2\beta}\right) - \ln\Gamma\!\left(\frac{p}{2}\right), \qquad c_{\text{PE}}(1, p) \equiv 0.$$
- $q \to 0^+$ guard (`q <= 1e-300 => q_beta = c_q = q_beta_ln_q = 0.0`) prevents `0^(beta-1) * v_vec = NaN` when $\beta \in (0.5, 1)$.
- Strict global unimodality along the 1D ray $y(t) = t \tilde{\alpha}/\|\tilde{\alpha}\|_2$ for all $\beta > 0.5$: $g''(t) = -\beta(2\beta-1)t^{2\beta-2} + a^2\zeta_1'(at) < 0$. Root-finding in $u = t^{2\beta-1}$ keeps slope finite at $u = 0$.

### 2.4 Thread-Safe Pure `#![no_std]` `m_lgamma` & OpenMP Batch Execution
- `extern "C" fn lgamma` is POSIX `MT-Unsafe race:signgam`. Replacing it with pure `#![no_std]` `m_lgamma` (1-step recurrence $x < 0.5 \implies \ln\Gamma(x+1)-\ln x$, 16-term $\zeta$-series near $\{1, 2\}$, Godfrey Lanczos on $[0.5, 100)$, 6-term Bernoulli–Stirling on $[100, \infty)$) guarantees thread safety across OpenMP workers.
- `ucminfrust v0.3.0` exports `ucminfrust_work_len` and `ucminfrust_xptr_run_c` via `R_RegisterCCallable` and `inst/include/ucminfrust_api.h`, enabling `C_xnicherrust_optimize_batch` and `C_xnicherrust_cv_batch` with 64-byte-padded per-thread scratch slabs and bitwise determinism across `threads >= 1`.

### 2.5 PSD-Projected Effective Degrees of Freedom (`df_eff`)
- Using $\Phi(\theta) = \sum_{j=1}^K w_j (\theta_j - c_j)^2$, $P = \operatorname{diag}(2 w_j) \succeq 0$.
- Floor $H_{\text{unpen}} = \frac{1}{2}(H_{\text{pen}} + H_{\text{pen}}^\top) - P$ onto the PSD cone ($\tilde{\mu}_j = \max(\mu_j, 0)$) *before* forming $\tilde{H}_{\text{pen}} = \tilde{H}_{\text{unpen}} + P + \epsilon I_K$, guaranteeing $\mathrm{df}_{\text{eff}} = K - \operatorname{tr}(\tilde{H}_{\text{pen}}^{-1} P) \in [K_{\text{unpen}}, K]$ unconditionally (avoiding negative `df_eff` from naive $H_{\text{pen}}$ flooring when $H_{\text{unpen}} < 0 < H_{\text{pen}}$).

---

## 3. Target Architecture & Verification Benchmarks

- **Core Implementation:**
  - `ucminfrust`: [inst/include/ucminfrust_api.h](../../ucminfrust-devel/inst/include/ucminfrust_api.h)
  - `xnicherrust`: [src/rust/src/math.rs](../src/rust/src/math.rs), [src/rust/src/loglik.rs](../src/rust/src/loglik.rs), [src/rust/src/loglik_gen.rs](../src/rust/src/loglik_gen.rs), [src/rust/src/loglik_grad_all.rs](../src/rust/src/loglik_grad_all.rs), [src/rust/src/simd_math.rs](../src/rust/src/simd_math.rs), [src/rust/src/suitability_mode.rs](../src/rust/src/suitability_mode.rs), [src/rust/src/suitability.rs](../src/rust/src/suitability.rs), [src/batch_omp.c](../src/batch_omp.c)

### Paired OpenMP & SIMD Raster Benchmarks (Bitwise Identical Across Threads)

| Workload (`example_env_2d`, $n_{\text{occ}} = 73$, $n_{\text{den}} = 2000$) | `1 Thread` | `4 Threads` | `8 Threads` |
|---|---:|---:|---:|
| `optimize_niche` (`weighted`, 40 starts) | `0.209 s` | `0.089 s` (`2.35x`) | `0.072 s` (`2.90x`) |
| `optimize_niche` (`power_exp_skew_weighted`, 40 starts) | `1.068 s` | `0.358 s` (`2.98x`) | `0.266 s` (`4.02x`) |
| `optimize_niche` (`skew_t_weighted`, 40 starts) | `5.360 s` | `1.530 s` (`3.50x`) | `1.084 s` (`4.94x`) |
| `optimize_niche` (`shifted_ncst_weighted`, 40 starts) | `39.644 s` | `10.961 s` (`3.62x`) | `7.049 s` (`5.62x`) |
| `cv_xnicher` (`loo`, 73 folds, `skew_t_weighted`) | `3.130 s` | `0.890 s` (`3.52x`) | `0.591 s` (`5.30x`) |
| `niche_suitability` (`1,000,000 px`, `gaussian`) | `0.013 s` | — | `0.003 s` (`4.33x`) |
| `niche_suitability` (`1,000,000 px`, `skew_normal`) | `0.048 s` | — | `0.009 s` (`5.33x`) |
| `niche_suitability` (`1,000,000 px`, `power_exp_skew`) | `0.057 s` | — | `0.010 s` (`5.70x`) |
| `niche_suitability` (`1,000,000 px`, `skew_t`) | `0.159 s` | — | `0.026 s` (`6.12x`) |
| `niche_suitability` (`1,000,000 px`, `shifted_ncst`) | `1.776 s` | — | `0.275 s` (`6.46x`) |
