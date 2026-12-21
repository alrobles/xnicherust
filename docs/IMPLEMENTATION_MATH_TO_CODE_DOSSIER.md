# Dossier de Implementación Matemática-a-Código: `xnicherrust` y `xnicherrust.xr`

**Organización:** alrobles Factory · **Núcleo:** `#![no_std]` Rust sin dependencias externas (`src/rust/`) · **Estado:** Verificado contra oráculos externos (`stats::pt`, QUADPACK `stats::integrate`, conservación de masa 2D, diferencias finitas en las 10 familias y `R CMD check --as-cran` con `0` errores / `0` advertencias).

> [!NOTE]
> Este documento está diseñado para lectura técnica pausada y auditoría línea por línea. Cada ecuación, variable intermedia, guarda numérica y regla de derivación está enlazada directamente al archivo y rango de líneas exacto en el código fuente.

---

## 0. Arquitectura Global del Flujo en 1 Pasada

```mermaid
flowchart LR
    T["theta (mu, log_sigma, v, alpha, log_r)"] --> B["build_l_cov (cvine.rs)"]
    B --> P1["Pase unico env_occ y M_den (loglik_grad_all.rs)"]
    P1 --> S["Primitivas de score (math.rs / quadrature.rs)"]
    S --> A1["Acumuladores (g_mu, g_log_sigma, g_alpha, g_log_r)"]
    S --> M["Matriz suficiente S_u / S_ncst (p x p)"]
    M --> VJP["O(p^3) compute_v_grad_from_sufficient -> cvine_cholesky_vjp"]
    A1 --> PEN["prior_penalty_grad_add (loglik.rs)"]
    VJP --> PEN
    PEN --> BFGS["ucminfrust_xptr_v1 BFGS (lib.rs)"]
```

---

## Capa 1 — Operador Unificado de Verosimilitud Ponderada y Cancelación de Constantes

### 1.1 Forma Matemática Maestra
Todas las 10 familias (`lik_kind = 0..=9`) son instancias de una única densidad observacional ponderada sobre el ambiente accesible $\mathcal{M} \subseteq \mathbb{R}^p$:

$$f_{\mathrm{obs}}(x \mid \theta) = \frac{w(x)^c \, K(x; \theta)}{\int_{\mathcal{M}} w(m)^c \, K(m; \theta)\,dm}, \qquad c \in \{0, +1, -1\}.$$

Factorizando $K(x;\theta) = C(\theta)\tilde{K}(x;\theta)$ con $C(\theta) > 0$ independiente de $x$, al discretizar $\mathcal{M}$ finito mediante $\{m_j\}_{j=1}^{n_{\mathrm{den}}}$ la constante $n_{\mathrm{occ}}\ln C(\theta)$ se **cancela idénticamente** entre numerador y denominador; cuando $\mathcal{M} = \mathbb{R}^p$ ($c = 0$), la integral analítica vale $1$ y se retiene $C(\theta)$:

$$\mathrm{NLL}(\theta) = c_{\det}\ln|L_{\mathrm{cov}}| + \mathrm{const}_r - \sum_{i=1}^{n_{\mathrm{occ}}} \ln \tilde{K}(x_i;\theta) - c\sum_{i=1}^{n_{\mathrm{occ}}} \ln w_i + n_{\mathrm{occ}}\operatorname{lse}_{j=1}^{n_{\mathrm{den}}}\Bigl(\ln \tilde{K}(m_j;\theta) + c\ln w_j^{\mathrm{den}}\Bigr) + P(\theta),$$

donde el término de penalización Ridge es:

$$P(\theta) = \lambda_\mu \sum_{k=1}^p \left(\frac{\mu_k - \mu_{0,k}}{\exp(s_{0,k})}\right)^2 + \lambda_\sigma \sum_{k=1}^p \bigl(\ln\sigma_k - s_{0,k}\bigr)^2 + \lambda_\alpha \sum_{k=1}^p \alpha_k^2.$$

### 1.2 Mapa 1:1 con el Código

| Concepto matemático | Símbolo en código | Archivo y líneas |
|---|---|---|
| Longitud de $\theta$: $2p+n_v$, $3p+n_v$, $3p+n_v+1$ | `expected_theta_len` | [loglik_skew.rs](../src/rust/src/loglik_skew.rs#L82-L90) |
| Despacho unificado por `lik_kind` (`0..=9`) | `is_skew`, `is_st_or_ncst`, `is_ncst`, `has_den`, `has_weights`, `is_po` | [loglik_grad_all.rs](../src/rust/src/loglik_grad_all.rs#L48-L56) |
| Pesos KDE gaussianos (regla de Scott) | `kde_gaussian` | [kde.rs](../src/rust/src/kde.rs#L1-L76) |
| Piso numérico `MIN_KDE_WEIGHT = 1e-300` | `MIN_KDE_WEIGHT`, `OPTIM_PENALTY` | [loglik.rs](../src/rust/src/loglik.rs#L6-L8) |
| Log-Sum-Exp estabilizado $\max_j a_j + \ln\sum_j e^{a_j - \max a}$ y $\pi_j$ | `max_a`, `sum_exp`, `log_sum_exp`, `pi_j` | [loglik_grad_all.rs](../src/rust/src/loglik_grad_all.rs#L209-L225) |
| Constantes retenidas en $\mathcal{M}=\mathbb{R}^p$: $\frac{n}{2}\ln|\Sigma|$, $\frac{np}{2}\ln r + n\ln\Gamma(r/2)$ | `po_const`, `log_det` | [loglik_grad_all.rs](../src/rust/src/loglik_grad_all.rs#L261-L276) |
| Penalizaciones Ridge $P(\theta)$ y $\nabla_\theta P(\theta)$ | `prior_penalty_value`, `prior_penalty_grad_add` | [loglik.rs](../src/rust/src/loglik.rs#L29-L94) |

---

## Capa 2 — Parametrización Geométrica LKJ C-Vine Cholesky

### 2.1 Forma Matemática
Para garantizar $\Sigma \succ 0$ sin restricciones en $\theta = (\mu, \log\sigma, v, \dots)$:
1. $\sigma_k = \exp(\theta_{p+k}) > 0$ y $\Sigma = L_{\mathrm{cov}} L_{\mathrm{cov}}^\top$ con $L_{\mathrm{cov}} = D_\sigma L_{\mathrm{corr}}(v)$.
2. Cada parámetro libre $v_m \in \mathbb{R}$ ($m = 1,\dots,\frac{p(p-1)}{2}$) se mapea a $u_m = \mathrm{clamp}(\sigma(v_m), 10^{-12}, 1 - 10^{-12})$ y luego mediante la inversa de la Beta simétrica con forma $\phi_k = \eta + \frac{d - k - 2}{2}$:
   $$p_{k,\ell} = 2\,I_{u_m}^{-1}(\phi_k, \phi_k) - 1 \in (-1, 1).$$
3. La recursión de Lewandowski–Kurowicka–Joe (2009) convierte correlaciones parciales $p_{k,\ell}$ en marginales $r_{ij}$, y la factorización incremental construye las filas de $L_{\mathrm{corr}}$ resolviendo $L_{0..j-1} g = r$ y $L_{jj} = \sqrt{1 - \|g\|_2^2}$.

### 2.2 Mapa 1:1 con el Código

| Operación matemática | Función / variable | Archivo y líneas |
|---|---|---|
| $I_x(a,a)$ (Lentz CF) e inversa $I_u^{-1}(a,a)$ (Newton-bisección) | `reg_inc_beta_sym`, `qbeta_sym` | [math.rs](../src/rust/src/math.rs#L406-L530) |
| Mapeo $v \to p_{k,\ell} \to r_{ij} \to L_{\mathrm{corr}}$ con guarda `1 - g_sq_sum > 1e-30` | `cvine_cholesky` | [cvine.rs](../src/rust/src/cvine.rs#L9-L83) |
| $L_{\mathrm{cov}} = D_\sigma L_{\mathrm{corr}}$ con guardas `s > 1e-150` y `diag > 1e-150` | `build_l_cov` | [cvine.rs](../src/rust/src/cvine.rs#L86-L119) |
| Sustituciones triangulares $L y = b$ y $L^\top v = y$ | `solve_lower_vec`, `solve_upper_t_vec` | [cvine.rs](../src/rust/src/cvine.rs#L122-L143) |

---

## Capa 3 — Primitivas Especiales `#![no_std]` Libres de Subflujo y Cancelación

### 3.1 Log-CDF Normal y Razón Inversa de Mills: $(\ln\Phi(z), \; \phi(z)/\Phi(z))$
En colas profundas ($z < -10$), evaluar $\phi(z)/\Phi(z)$ como cociente directo produce `0/0`. Usando la fracción continua hacia atrás de Laplace de 30 términos ($\mathrm{cf}_k = k/(x + \mathrm{cf}_{k+1})$, $x = -z$):

$$\ln\Phi(z) = -\frac{1}{2}x^2 - \frac{1}{2}\ln(2\pi) - \ln(x + \mathrm{cf}_1), \qquad \frac{\phi(z)}{\Phi(z)} = x + \mathrm{cf}_1.$$

- Código: `log_pnorm_and_ratio` y `log_pnorm` en [math.rs](../src/rust/src/math.rs#L55-L91).

### 3.2 Función Digamma $\psi(x)$ (`< 1e-15`)
Desplazamiento por recurrencia $\psi(x) = \psi(x+1) - 1/x$ hasta $x \ge 12$, seguido de la serie asintótica de Bernoulli hasta $x^{-14}$ (error de truncamiento $< 6.5\times 10^{-17}$):
- Código: `m_digamma` en [math.rs](../src/rust/src/math.rs#L94-L111).

### 3.3 Log-CDF Student-$t$ y Derivadas Exactas: $\bigl(\ln T_\nu(w), \; \partial_w \ln T_\nu(w), \; \partial_\nu \ln T_\nu(w)\bigr)$
1. **Beta logarítmica estable (`nu >= 1e4` Stirling):** `lbeta_half_and_deriv` en [math.rs](../src/rust/src/math.rs#L115-L128).
2. **Fracción continua dual de Lentz:** Propaga `(h, dh/dnu)` de forma exacta respecto a $(x, a, b)$: `betacf_dual` en [math.rs](../src/rust/src/math.rs#L131-L227).
3. **Régimen asintótico grande ($\nu \ge 10^5, w^2 < 25$):** Expansión tipo Peizer–Pratt $z_0 = \mathrm{sgn}(w)\sqrt{\nu\operatorname{log1p}(w^2/\nu)}$, $z = z_0 c(z_0,\nu)$ con serie de Taylor en $\partial_\nu u = \operatorname{log1p}(x) - \frac{x}{1+x}$ para $x < 10^{-4}$ (evita cancelación catastrófica): [math.rs](../src/rust/src/math.rs#L244-L289).
4. **Régimen central ($w^2 < \frac{3\nu}{\nu+2}$) y de cola ($w^2 \ge \frac{3\nu}{\nu+2}$):** Reflexión simétrica $1 - I_{1-x}(1/2, \nu/2)$ en el centro y evaluación puramente logarítmica $\ln I_x(\nu/2, 1/2)$ en la cola (sin subflujo hasta $w = -10^{100}$): [math.rs](../src/rust/src/math.rs#L305-L384).

---

## Capa 4 — Reducción Exacta `0`-Nodos de Skew-$t$ Centrada (`skew_t`, `skew_t_weighted`)

### 4.1 Teorema de Colapso
Sea $\nu = p + r$, $U \sim \mathrm{Gamma}(\nu/2, 1)$ y $w = z\sqrt{\frac{\nu}{q+r}}$:

$$I_{\mathrm{ST}}(q, z, r, p) = \int_0^\infty u^{\frac{\nu}{2}-1} e^{-u}\Phi\!\left(w\sqrt{\frac{2u}{\nu}}\right)du = \Gamma\!\left(\frac{\nu}{2}\right) T_\nu(w).$$

Sus derivadas parciales exactas son:

$$\frac{\partial \ln I_{\mathrm{ST}}}{\partial q} = -\frac{w}{2(q+r)}\frac{t_\nu(w)}{T_\nu(w)}, \qquad \frac{\partial \ln I_{\mathrm{ST}}}{\partial z} = \sqrt{\frac{\nu}{q+r}}\frac{t_\nu(w)}{T_\nu(w)},$$

$$\frac{\partial \ln I_{\mathrm{ST}}}{\partial r} = \frac{1}{2}\psi\!\left(\frac{\nu}{2}\right) + \frac{\partial\ln T_\nu}{\partial \nu} + \frac{w}{2}\left(\frac{1}{\nu}-\frac{1}{q+r}\right)\frac{t_\nu(w)}{T_\nu(w)}.$$

### 4.2 Mapa 1:1 con el Código
- `log_skew_t_exact_and_grads`: [quadrature.rs](../src/rust/src/quadrature.rs#L11-L23)
- Despacho desde el kernel de evaluación: `log_skew_t_integral` en [loglik_skew.rs](../src/rust/src/loglik_skew.rs#L118-L120)

---

## Capa 5 — Cuadratura Doble-Exponencial Centrada en el Punto Silla para NCST (`ncst`, `ncst_weighted`)

### 5.1 Transformación y Punto Silla Analítico
Con $u = e^s$, $a_1 = \frac{p+r}{2}$, $\beta = 1 + \frac{q_t}{r}$ y $\gamma = \sqrt{\frac{2}{r}}\,\mathrm{cross}$, la envolvente logarítmica $h(s) = a_1 s - \beta e^s + \gamma e^{s/2}$ alcanza su único máximo global en $s^* = 2\ln w^*$, donde $w^* = e^{s^*/2} > 0$ es la raíz positiva de $2\beta w^2 - \gamma w - 2a_1 = 0$ (calculada con la fórmula de Citardauq cuando $\gamma < 0$ para evitar cancelación):

$$w^* = \begin{cases} \dfrac{\gamma + \sqrt{\gamma^2 + 16\beta a_1}}{4\beta}, & \gamma \ge 0 \\[6pt] \dfrac{4a_1}{-\gamma + \sqrt{\gamma^2 + 16\beta a_1}}, & \gamma < 0 \end{cases}, \qquad -h''(s^*) = \frac{1}{2}\beta (w^*)^2 + \frac{1}{2}a_1 = \sigma_s^{-2}.$$

Para eliminar cancelación catastrófica en $q_{iq}(s_q) = \|s_q y_t - y_\xi\|_2^2$, cuando $q_t > 10^{-30}$ se evalúa completando cuadrados:

$$q_{iq}(s_q) = \max\!\left(0,\; q_t \left(s_q - \frac{\mathrm{cross}}{q_t}\right)^2 + \left(q_\xi - \frac{\mathrm{cross}^2}{q_t}\right)\right).$$

Se aplica el mapa doble-exponencial unilateral $s_m = s^* + \sigma_s \phi(\tau_m)$ con $\phi(\tau) = \sqrt{2}\tau - 0.4 e^{-\tau}$ sobre $\tau \in [-4.2, 5.2]$ ($K = 36$ nodos trapezoidales, sin ramificaciones).

### 5.2 Consistencia Discreta de Gradientes para BFGS
Al depender $s^*(\theta)$ y $\sigma_s(\theta)$ de $\theta$, omitir $\frac{\partial s^*}{\partial\theta}$ y $\frac{\partial\sigma_s}{\partial\theta}$ rompe la búsqueda de línea de Wolfe. Por ello se acumulan las expectativas de pendiente:

$$A_0 = \sum_{m=1}^{K} \omega_m \,\partial_s \ln h_{\mathrm{tot}}(s_m), \qquad A_1 = \frac{1}{\sigma_s} + \sum_{m=1}^{K} \omega_m \phi(\tau_m)\,\partial_s \ln h_{\mathrm{tot}}(s_m),$$

y se suman $A_0 \frac{\partial s^*}{\partial(\cdot)} + A_1 \frac{\partial\sigma_s}{\partial(\cdot)}$ a $\frac{\partial\ln \hat{I}}{\partial q_t}$, $\frac{\partial\ln \hat{I}}{\partial \mathrm{cross}}$ y $\frac{\partial\ln \hat{I}}{\partial r}$.

### 5.3 Mapa 1:1 con el Código

| Elemento matemático | Símbolo en código | Archivo y líneas |
|---|---|---|
| Constantes de malla $K=36$, $\tau \in [-4.2, 5.2]$ | `DE_K`, `DE_TAU_MIN`, `DE_TAU_MAX` | [quadrature.rs](../src/rust/src/quadrature.rs#L7-L9) |
| Punto silla $(w^*, s^*, \sigma_s)$ con Citardauq | `disc`, `w_star`, `s_star`, `neg_h2`, `sigma_s` | [quadrature.rs](../src/rust/src/quadrature.rs#L38-L53) |
| Cuadrática $q_{iq}$ libre de cancelación | `q_perp`, `cross_over_qt`, `q_iq` | [quadrature.rs](../src/rust/src/quadrature.rs#L55-L90) |
| Suma log-sum-exp en $\tau_m$ | `phi_m`, `dphi_m`, `trap_w`, `log_i` | [quadrature.rs](../src/rust/src/quadrature.rs#L62-L118) |
| Regla de la cadena implícita $A_0 \partial s^* + A_1 \partial\sigma_s$ | `a0`, `a1_coef`, `ds_dqt`, `dsig_dqt`, `d_dqt..d_dr` | [quadrature.rs](../src/rust/src/quadrature.rs#L120-L185) |

---

## Capa 6 — Gradientes Analíticos en 1 Pasada y la Identidad $O(p^3)$ para C-Vine `v`

### 6.1 Identidad Matricial de Estadísticos Suficientes
En lugar de ejecutar $2 n_v = p(p-1)$ pasadas adicionales sobre `env_occ` y `M_den` para derivar respecto a $v$, toda la dependencia en $R(v) = L_{\mathrm{corr}}(v)L_{\mathrm{corr}}(v)^\top$ entra en la NLL únicamente como:

$$\mathcal{L}_R(v) = \frac{1}{2} c_{\det} \ln\det R(v) + \frac{1}{2}\operatorname{tr}\!\bigl(R(v)^{-1} S\bigr),$$

donde $S \in \mathbb{R}^{p\times p}$ es simétrica y se acumula durante la única pasada hacia adelante:
- **Familias centradas (`0..=7`):** $S_u = \sum_i 2 c_q^{\mathrm{occ}} u_i u_i^\top - n_{\mathrm{occ}} \sum_j 2 \pi_j (-c_q^{\mathrm{den}}) u_j u_j^\top$ con $u_i = D_\sigma^{-1}(x_i - \mu)$.
- **Familias NCST (`8, 9`):** $S_{\mathrm{NCST}} = S_{tt} + (s_{t\xi}\tilde{\xi}^\top + \tilde{\xi} s_{t\xi}^\top) + c_{\xi\xi}\tilde{\xi}\tilde{\xi}^\top$ con $\tilde{t}_i = D_\sigma^{-1}t_i$ y $\tilde{\xi} = D_\sigma^{-1}\xi$.

Diferenciando $\mathcal{L}_R$ respecto a $L_{\mathrm{corr}}$ se obtiene en $O(p^3)$:

$$\bar{L}_{\mathrm{corr}} = \operatorname{tril}\!\Bigl(L_{\mathrm{corr}}^{-\top}\bigl(c_{\det} I - L_{\mathrm{corr}}^{-1} S L_{\mathrm{corr}}^{-\top}\bigr)\Bigr),$$

que luego se retropropaga en $O(p^3)$ hasta $v$ usando $\frac{d I_u^{-1}(\phi_k,\phi_k)}{du} = \frac{B(\phi_k,\phi_k)}{x^{\phi_k-1}(1-x)^{\phi_k-1}}$ y $\frac{du}{dv} = \sigma(v)(1-\sigma(v))$.

### 6.2 Mapa 1:1 con el Código

| Componente | Función | Archivo y líneas |
|---|---|---|
| Acumulador de producto externo $\alpha u u^\top$ | `add_outer` | [loglik_grad_all.rs](../src/rust/src/loglik_grad_all.rs#L19-L28) |
| Gradiente 1-pasada familias `0..=7` | `eval_loglik_and_grad_analytic` | [loglik_grad_all.rs](../src/rust/src/loglik_grad_all.rs#L31-L309) |
| Gradiente 1-pasada familias `8, 9` (NCST) | `eval_ncst_analytic` | [loglik_grad_all.rs](../src/rust/src/loglik_grad_all.rs#L312-L545) |
| Adjunto $O(p^3)$ $\bar{L}_{\mathrm{corr}}$ desde $S$ | `compute_v_grad_from_sufficient` | [cvine.rs](../src/rust/src/cvine.rs#L319-L369) |
| VJP hacia atrás por `cvine_cholesky` | `cvine_cholesky_vjp` | [cvine.rs](../src/rust/src/cvine.rs#L145-L315) |
| Callback zero-allocation para `ucminfrust_xptr_v1` | `xnicherrust_xptr_eval` | [lib.rs](../src/rust/src/lib.rs#L172-L212) |

---

## Capa 7 — Verificación Reproducible (Links Directos a Pruebas)

| Qué se verifica | Prueba / referencia | Archivo y líneas |
|---|---|---|
| Inversión $I_{I_u^{-1}(u,a)}(a,a) = u$ ($<10^{-12}$) | `qbeta_sym_inverts_cdf` | [tests.rs](../src/rust/src/tests.rs#L5-L14) |
| Ortogonalidad $L_{\mathrm{corr}}L_{\mathrm{corr}}^\top$ unitario ($<10^{-12}$) | `cvine_cholesky_produces_valid_correlation_cholesky` | [tests.rs](../src/rust/src/tests.rs#L16-L31) |
| $\ln\Phi(z)$ en cola profunda $z=-50$ y cruce $z=-10$ | `log_pnorm_accuracy_and_deep_tail` | [tests.rs](../src/rust/src/tests.rs#L81-L91) |
| Anidamiento $\xi=0$: `ncst` vs `skew_t` ($<10^{-9}$ / $3.55\times 10^{-15}$) | `ncst_zero_xi_matches_centered_skew_t` | [tests.rs](../src/rust/src/tests.rs#L118-L126) |
| `skew_t` cerrado y `ncst` DE-36 vs GL32 y $r=5000$ | `closed_form_skew_t_and_saddlepoint_ncst_match_gl32_and_large_r` | [tests.rs](../src/rust/src/tests.rs#L159-L209) |
| Gradiente 1-pasada vs FD central en las **10/10 familias** ($<5\times 10^{-6}$) | `analytic_one_pass_grad_matches_fd_all_10_families` | [tests.rs](../src/rust/src/tests.rs#L211-L307) |
| Paridad R vs `stats::pt()` ($2.84\times 10^{-14}$), `xnicher` C++ y BFGS analítico vs FD | Suite diferencial R | [test_xnicherrust.R](../tests/test_xnicherrust.R#L168-L320) |
