# Mathematical Generalization, Fast Quadrature & 1-Pass Analytic Gradients for Weighted Skew-Elliptical Niche Families

**Organization:** alrobles Factory  
**Packages:** `xnicherrust` & `xnicherrust.xr` (`#![no_std]` zero-dependency Rust)  
**Scope:** Multi-agent mathematical forum (2 rounds, 3 specialist seats) + implemented `#![no_std]` Rust breakthroughs & live paired benchmarks vs `xnicher` (C++/Eigen).

---

## 1. Unified Weighted Skew-Elliptical & Scale-Location Mixture Framework

All 10 likelihood families (`lik_kind = 0..=9`) in `xnicherrust` are instances of a single weighted ecological niche density on accessible environment $\mathcal{M} \subseteq \mathbb{R}^p$:

$$f_{\mathrm{obs}}(x \mid \theta) = \frac{w(x)^c \, K(x; \theta)}{\int_{\mathcal{M}} w(m)^c \, K(m; \theta) \, dm}, \qquad c \in \{0, +1, -1\}.$$

Discretizing finite $\mathcal{M}$ via background sample $\{m_j\}_{j=1}^{n_{\mathrm{den}}}$ with KDE weights $w_j = w(m_j) > 0$ yields the negative log-likelihood (modulo $\theta$-independent constants):

$$\mathrm{NLL}(\theta) = -\sum_{i=1}^{n_{\mathrm{occ}}} \ln K(x_i; \theta) - c \sum_{i=1}^{n_{\mathrm{occ}}} \ln w(x_i) + n_{\mathrm{occ}} \operatorname{lse}_{j=1}^{n_{\mathrm{den}}} \bigl(\ln K(m_j; \theta) + c \ln w_j\bigr).$$

Whenever $K(x; \theta) = C(\theta) \tilde{K}(x; \theta)$ with $x$-independent $C(\theta) > 0$, $n_{\mathrm{occ}} \ln C(\theta)$ cancels identically between numerator and denominator for finite $\mathcal{M}$, whereas for $\mathcal{M} = \mathbb{R}^p$ ($c = 0$) the analytical normalizing constant $C(\theta)$ is retained:

| `lik_kind` | Family | $\mathcal{M}$ | $c$ | Unnormalized Kernel $\tilde{K}(x; \theta)$ | Cancelled / Retained $C(\theta)$ |
|---:|---|---|---:|---|---|
| `0` | `unweighted` | finite | $0$ | $\exp(-\tfrac{1}{2} q(x))$ | Cancelled: $(2\pi)^{-p/2}|\Sigma|^{-1/2}$ |
| `1` | `ip_weighted` | finite | $-1$ | $\exp(-\tfrac{1}{2} q(x))$ | Cancelled: $(2\pi)^{-p/2}|\Sigma|^{-1/2}$ |
| `2` | `presence_only` | $\mathbb{R}^p$ | $0$ | $\exp(-\tfrac{1}{2} q(x))$ | Retained: $(2\pi)^{-p/2}|\Sigma|^{-1/2}$ |
| `3` | `weighted` | finite | $+1$ | $\exp(-\tfrac{1}{2} q(x))$ | Cancelled: $(2\pi)^{-p/2}|\Sigma|^{-1/2}$ |
| `4` | `skew_normal` | $\mathbb{R}^p$ | $0$ | $\exp(-\tfrac{1}{2} q(x))\,\Phi(z(x))$ | Retained: $2(2\pi)^{-p/2}|\Sigma|^{-1/2}$ |
| `5` | `skew_normal_weighted` | finite | $+1$ | $\exp(-\tfrac{1}{2} q(x))\,\Phi(z(x))$ | Cancelled: $2(2\pi)^{-p/2}|\Sigma|^{-1/2}$ |
| `6` | `skew_t` | $\mathbb{R}^p$ | $0$ | $(1 + q(x)/r)^{-\frac{p+r}{2}} I_{\mathrm{ST}}(q, z; r, p)$ | Retained: $2\pi^{-p/2}|\Sigma|^{-1/2} r^{-p/2}/\Gamma(r/2)$ |
| `7` | `skew_t_weighted` | finite | $+1$ | $(1 + q(x)/r)^{-\frac{p+r}{2}} I_{\mathrm{ST}}(q, z; r, p)$ | Cancelled: $2\pi^{-p/2}|\Sigma|^{-1/2} r^{-p/2}/\Gamma(r/2)$ |
| `8` | `ncst` | $\mathbb{R}^p$ | $0$ | $I_{\mathrm{NCST}}(t; \xi, \Sigma, \alpha, r)$ | Retained: $2\pi^{-p/2}|\Sigma|^{-1/2} r^{-p/2}/\Gamma(r/2)$ |
| `9` | `ncst_weighted` | finite | $+1$ | $I_{\mathrm{NCST}}(t; \xi, \Sigma, \alpha, r)$ | Cancelled: $2\pi^{-p/2}|\Sigma|^{-1/2} r^{-p/2}/\Gamma(r/2)$ |

---

## 2. Translation-Invariance Audit of NCST & `v0.2.0` Parametric Generalizations

### 2.1 Raw Hasan–Chen NCST Lacks Translation Invariance
In raw NCST ($T = X / \sqrt{Y/r}$, $X \sim \mathrm{SN}_p(\xi, \Sigma, \alpha)$, $Y \sim \chi^2_r$), shifting covariates $T' = T + c$ ($c \neq 0$, e.g. Celsius $\to$ Kelvin) yields $T' \mid (W=w) \sim \mathrm{SN}_p(c + \xi/\sqrt{w}, \Sigma/w, \alpha)$, which cannot be matched by $\xi'/\sqrt{w}$ for any constant $\xi'$. Thus raw `ncst` / `ncst_weighted` must be fit on **centered/standardized environmental covariates** so the origin lies near the niche core.

### 2.2 `v0.2.0` Tractable Generalizations (Beyond `v0.1.0` `xnicher` Parity)
1. **Location-Shifted NCST (`shifted_ncst`, `4p + n_v + 1` params):**
   $$T = \mu + \frac{X_0 + \delta}{\sqrt{Y/r}}, \qquad X_0 \sim \mathrm{SN}_p(0, \Sigma, \alpha), \quad Y \sim \chi^2_r.$$
   Restores exact translation invariance ($\mu \mapsto \mu + c$), nests `skew_t` ($\delta = 0$) and `ncst` ($\mu = 0, \delta = \xi$), and reuses the exact same 1D quadrature on $(t_i - \mu, \delta)$. To break the large-$r$ $(\mu + c, \delta - c)$ identifiability ridge, pair with an L2 ridge penalty $\lambda_\delta \|D_\sigma^{-1} \delta\|_2^2$.
2. **Power-Exponential Skew-Elliptical (`power_exp_skew`, `0`-quadrature, `3p + n_v + 1` params):**
   $$K_{\mathrm{PE}}(x; \theta) = \exp\!\left(-\tfrac{1}{2} q(x)^\beta\right)\Phi(z(x)), \qquad \beta = \tfrac{1}{2} + e^{\eta_\beta} > \tfrac{1}{2}.$$
   Captures flat-topped platykurtic physiological tolerance cores ($\beta > 1$) as well as leptokurtic tails ($\beta \in (0.5, 1)$) with **zero quadrature**, closed-form $\mathbb{R}^p$ normalizing constant $Z_{\mathrm{PE}}(\Sigma, \beta)$, and smooth gradients ($\beta > 0.5$ avoids the $q \to 0$ cusp).
3. **Correlation-Whitened Skewness (`whitened_skew`, `0` extra cost):**
   $$z_{\mathrm{white}}(x) = \tilde{\alpha}^\top L_{\mathrm{cov}}^{-1}(x - \mu) = \tilde{\alpha}^\top y(x).$$
   Orthogonalizes skewness in whitened $N(0, I_p)$ space, eliminating multicollinearity in $\alpha$ under correlated climate layers and making $\lambda_\alpha \|\tilde{\alpha}\|_2^2$ isotropic.

---

## 3. Exact Closed-Form Skew-$t$ Reduction & Mode-Centered NCST Quadrature

### 3.1 Theorem: Exact `0`-Quadrature Collapse for Centered Skew-$t$ (`quadrature.rs`)
For $U \sim \mathrm{Gamma}(\nu/2, 1)$ with $\nu = p + r$ and $w = z \sqrt{\frac{p+r}{q+r}}$:

$$I_{\mathrm{ST}}(q, z, r, p) = \int_0^\infty u^{\frac{p+r}{2}-1} e^{-u} \Phi\!\left(z\sqrt{\frac{2u}{r+q}}\right) du = \Gamma\!\left(\frac{p+r}{2}\right) T_{p+r}\!\left(z\sqrt{\frac{p+r}{r+q}}\right).$$

Implemented in `#![no_std]` Rust via `math::log_pt_and_grads(w, nu)`:
- Central switch ($w^2 < 3\nu/(\nu + 2)$): symmetry $I_x(\nu/2, 1/2) = 1 - I_{1-x}(1/2, \nu/2)$ via dual-number Lentz CF `betacf_dual`.
- Tail region ($w^2 \ge 3\nu/(\nu + 2)$): log-space $\ln I_x(\nu/2, 1/2)$ avoiding `exp()` underflow down to $w = -10^{100}$.
- Large-$\nu$ regime ($\nu \ge 10^5, w^2 < 25$): 3-term log-transformed Normal / Peizer–Pratt expansion with Taylor cancellation guard for $\operatorname{log1p}(x) - x/(1+x)$ at $x < 10^{-4}$.
- **Result:** Eliminates all 32 Gauss–Laguerre nodes (`32 -> 0`), eliminates the `~1.2e-3` GL32 bias at $r = 2.5$, and eliminates the catastrophic $r > 150$ GL32 failure (`1.6e5` error at $r = 5000$ reduced to `0.000e+00`).

### 3.2 Mode-Centered Double-Exponential Saddlepoint Quadrature for NCST (`quadrature.rs`)
With $u = e^s$, $a_1 = \frac{p+r}{2}$, $\beta = 1 + \frac{q_t}{r}$, $\gamma = \sqrt{\frac{2}{r}}\,\mathrm{cross}$, the log-envelope $h(s) = a_1 s - \beta e^s + \gamma e^{s/2}$ has unique global maximum $s^* = 2 \ln w^*$ given by Citardauq's root of $2\beta w^2 - \gamma w - 2 a_1 = 0$ and curvature $-h''(s^*) = \frac{1}{2}\beta (w^*)^2 + \frac{1}{2}a_1 > 0$.
Evaluating $K = 36$ uniform trapezoid nodes on $\tau \in [-4.2, 5.2]$ under $s(\tau) = s^* + \sigma_s (\sqrt{2}\tau - 0.4 e^{-\tau})$ with cancellation-free $q_{iq} = \max(0, q_t (s_q - \mathrm{cross}/q_t)^2 + (q_\xi - \mathrm{cross}^2/q_t))$ provides uniform accuracy across $r \in [0.5, 10^5]$ with zero conditional branching.

---

## 4. Unified 1-Pass Analytic Gradients & $O(p^3)$ Sufficient-Statistic Identity (`loglik_grad_all.rs`)

Across **all 10 families** (`lik_kind = 0..=9`):
1. **Mills Ratio & Student-$t$ Score:** `log_pnorm_and_ratio(z)` returns $(\ln\Phi(z), \phi(z)/\Phi(z))$ using exact `(-z) + cf` for $z < -10$; `m_digamma(x)` + `betacf_dual` provide exact $(\partial_w, \partial_\nu)\ln T_\nu(w)$.
2. **$O(p^3)$ Sufficient-Statistic C-Vine Gradient (`cvine::compute_v_grad_from_sufficient`):** Accumulating a single $p \times p$ symmetric matrix $S_u$ (or $S_{\mathrm{NCST}}$) during the single forward pass yields:
   $$\bar{L}_{\mathrm{corr}} = \operatorname{tril}\!\left(L_{\mathrm{corr}}^{-\top}\bigl(c_{\det} I - L_{\mathrm{corr}}^{-1} S_u L_{\mathrm{corr}}^{-\top}\bigr)\right)$$
   followed by reverse-mode AD through `cvine_cholesky_vjp` in $O(p^3)$ — eliminating all $2 n_v = p(p-1)$ dataset passes even for Gaussian `weighted` and `ip_weighted`.
3. **BFGS Objective–Gradient Consistency for Adaptive Quadrature:** `log_ncst_saddlepoint_and_grads` propagates exact implicit derivatives $(ds^*/d\theta, d\sigma_s/d\theta)$ via $(A_0, A_1)$ node-slope expectations so $\nabla_\theta \mathrm{NLL}$ matches central finite differences to $< 5\times 10^{-6}$ across all 10 families.

---

## 5. Live Accuracy & Multi-Start BFGS Benchmark Results

### 5.1 Single-Evaluation `skew_t` Accuracy vs Exact `stats::pt()` ($p=3, n_{\mathrm{occ}}=30$)

| $r$ | Exact NLL (`stats::pt`) | `xnicherrust` Abs. Error | `xnicher` C++ GL32 Abs. Error |
|---:|---:|---:|---:|
| `2.5` | `140.1983` | **`2.842e-14`** | `1.237e-03` |
| `10.0` | `144.4646` | **`2.842e-14`** | `2.561e-08` |
| `80.0` | `157.5178` | **`4.547e-13`** | `4.547e-13` |
| `500.0` | `161.5310` | **`7.276e-12`** | `1.899e+03` (GL32 breakdown) |
| `5000.0` | `162.3654` | **`0.000e+00`** | `1.615e+05` (GL32 breakdown) |

### 5.2 Paired 12-Start Sobol BFGS Optimization ($p=4, n_{\mathrm{occ}}=80, n_{\mathrm{den}}=2500$, `maxeval=1000`)

| Family | `xnicher` C++ | `xnicherrust` FD | `xnicherrust` 1-Pass Analytic | Speedup vs `xnicher` | Speedup vs FD | `|best_ana - best_fd|` |
|---|---:|---:|---:|---:|---:|---:|
| `weighted` | `0.580s` | `1.216s` | **`0.135s`** | **`4.30x`** | **`9.01x`** | `1.14e-13` |
| `skew_normal_weighted` | `6.121s` | `5.196s` | **`0.347s`** | **`17.64x`** | **`14.97x`** | `2.27e-13` |
| `skew_t_weighted` | `124.322s` | `23.616s` | **`1.238s`** | **`100.42x`** | **`19.08x`** | `1.14e-13` |
| `ncst_weighted` | `194.202s` | `172.663s` | **`8.925s`** | **`21.76x`** | **`19.35x`** | `4.52e-04` |
