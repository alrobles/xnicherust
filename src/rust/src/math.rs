//! `#![no_std]` C99 `libm` math wrappers and symmetric Beta quantile `qbeta_sym`.

extern "C" {
    fn exp(x: f64) -> f64;
    fn log(x: f64) -> f64;
    fn sqrt(x: f64) -> f64;
    fn pow(x: f64, y: f64) -> f64;
    fn fabs(x: f64) -> f64;
    fn erfc(x: f64) -> f64;
    fn log1p(x: f64) -> f64;
}

#[inline(always)]
pub fn m_exp(x: f64) -> f64 {
    unsafe { exp(x) }
}

#[inline(always)]
pub fn m_log(x: f64) -> f64 {
    unsafe { log(x) }
}

#[inline(always)]
pub fn m_sqrt(x: f64) -> f64 {
    unsafe { sqrt(x) }
}

#[inline(always)]
pub fn m_pow(x: f64, y: f64) -> f64 {
    unsafe { pow(x, y) }
}

/// Pure `#![no_std]` thread-safe `ln(Gamma(x))` for `x > 0` (zero `signgam` global state).
pub fn m_lgamma(x: f64) -> f64 {
    const HALF_LN_2PI: f64 = 0.91893853320467274178032973640562;
    if x.is_nan() {
        return f64::NAN;
    }
    if x <= 0.0 {
        return f64::INFINITY;
    }
    if !x.is_finite() {
        return f64::INFINITY;
    }
    if x < 0.5 {
        return m_lgamma_ge_half(x + 1.0) - m_log(x);
    }
    if x >= 100.0 {
        let inv_x = 1.0 / x;
        let t = inv_x * inv_x;
        let asymp = (1.0 / 12.0)
            - t * ((1.0 / 360.0)
                - t * ((1.0 / 1260.0) - t * ((1.0 / 1680.0) - t * (1.0 / 1188.0))));
        return (x - 0.5) * m_log(x) - x + HALF_LN_2PI + inv_x * asymp;
    }
    m_lgamma_ge_half(x)
}

#[inline]
#[allow(clippy::excessive_precision, clippy::approx_constant)]
fn m_lgamma_1p_small(u: f64) -> f64 {
    // (-1)^k * zeta(k) / k for k = 1..=26, where k=1 is -EulerGamma.
    const EULER_GAMMA: f64 = 0.57721566490153286060651209008240;
    const COEFFS: [f64; 25] = [
        0.82246703342411321823620758332301,
        -0.40068563438653142846657938716455,
        0.27058080842778454787900092413535,
        -0.20738555102867398526627309729141,
        0.16955717699740818995241985483157,
        -0.14404989676884611811997108998386,
        0.12550966952474304242233565422977,
        -0.11133426586956469049087877293943,
        0.10009945751278180853371459589003,
        -0.09095401714582904223260934946496,
        0.08335384054610900402488649525368,
        -0.07693251641135219147282797535648,
        0.07143294629536133605923278687551,
        -0.06666870588242046803290349749697,
        0.06250095119736726252242581223292,
        -0.05882394202969935822563433432110,
        0.05555573389098047657229596846883,
        -0.05263164860432732305105396045210,
        0.05000002480886274903399725461108,
        -0.04761905744175971015075077308297,
        0.04545454913457054909343536143308,
        -0.04347826227060080237502925824683,
        0.04166666722923131582680014830375,
        -0.04000000021968833294225444329785,
        0.03846153854784287493121538411036,
    ];
    let mut poly = 0.0;
    let mut k = COEFFS.len();
    while k > 0 {
        k -= 1;
        poly = poly * u + COEFFS[k];
    }
    u * (-EULER_GAMMA + u * poly)
}

#[inline]
#[allow(clippy::excessive_precision)]
fn m_lgamma_ge_half(x: f64) -> f64 {
    if m_abs(x - 1.0) <= 0.25 {
        return m_lgamma_1p_small(x - 1.0);
    }
    if m_abs(x - 2.0) <= 0.25 {
        let u = x - 2.0;
        return m_log1p(u) + m_lgamma_1p_small(u);
    }
    const HALF_LN_2PI: f64 = 0.91893853320467274178032973640562;
    const LANCZOS_G: f64 = 7.0;
    const P: [f64; 9] = [
        0.99999999999980993,
        676.5203681218851,
        -1259.1392167224028,
        771.32342877765313,
        -176.61502916214059,
        12.507343278686905,
        -0.13857109526572012,
        9.9843695780195716e-6,
        1.5056327351493116e-7,
    ];
    let z = x - 1.0;
    let mut ag = P[0];
    for (i, &pi) in P.iter().enumerate().skip(1) {
        ag += pi / (z + (i as f64));
    }
    let t = z + LANCZOS_G + 0.5;
    HALF_LN_2PI + m_log(ag) + (z + 0.5) * m_log(t) - t
}

#[inline(always)]
pub fn m_abs(x: f64) -> f64 {
    unsafe { fabs(x) }
}

#[inline(always)]
pub fn m_erfc(x: f64) -> f64 {
    unsafe { erfc(x) }
}

#[inline(always)]
pub fn m_log1p(x: f64) -> f64 {
    unsafe { log1p(x) }
}

/// Numerically stable `ln(Phi(z))` and inverse Mills ratio `phi(z) / Phi(z)`.
pub fn log_pnorm_and_ratio(z: f64) -> (f64, f64) {
    if z.is_nan() {
        return (f64::NAN, f64::NAN);
    }
    if z == f64::INFINITY {
        return (0.0, 0.0);
    }
    if z == f64::NEG_INFINITY {
        return (f64::NEG_INFINITY, f64::INFINITY);
    }
    const FRAC_1_SQRT_2: f64 = core::f64::consts::FRAC_1_SQRT_2;
    const HALF_LN_2PI: f64 = 0.91893853320467274178032973640562;
    if z >= 0.0 {
        let lp = m_log1p(-0.5 * m_erfc(z * FRAC_1_SQRT_2));
        let ratio = m_exp(-0.5 * z * z - HALF_LN_2PI - lp);
        (lp, ratio)
    } else if z >= -10.0 {
        let lp = m_log(0.5 * m_erfc(-z * FRAC_1_SQRT_2));
        let ratio = m_exp(-0.5 * z * z - HALF_LN_2PI - lp);
        (lp, ratio)
    } else {
        let x = -z;
        let mut cf = 0.0;
        let mut k = 30usize;
        while k >= 1 {
            cf = (k as f64) / (x + cf);
            k -= 1;
        }
        let mills_inv = x + cf;
        let lp = -0.5 * x * x - HALF_LN_2PI - m_log(mills_inv);
        (lp, mills_inv)
    }
}

/// Numerically stable `ln(Phi(z))` matching `R::pnorm(z, 0, 1, 1, 1)`.
pub fn log_pnorm(z: f64) -> f64 {
    log_pnorm_and_ratio(z).0
}

/// Digamma function `psi(x)` for `x > 0` (`< 1e-15` accuracy).
pub fn m_digamma(mut x: f64) -> f64 {
    if !x.is_finite() || x <= 0.0 {
        return f64::NAN;
    }
    let mut acc = 0.0;
    while x < 12.0 {
        acc -= 1.0 / x;
        x += 1.0;
    }
    let inv_x = 1.0 / x;
    let t = inv_x * inv_x;
    let poly = (1.0 / 12.0)
        - t * ((1.0 / 120.0)
            - t * ((1.0 / 252.0)
                - t * ((1.0 / 240.0)
                    - t * ((1.0 / 132.0) - t * ((691.0 / 32760.0) - t * (1.0 / 12.0))))));
    acc + m_log(x) - 0.5 * inv_x - t * poly
}

/// `ln B(nu / 2, 0.5)` with Stirling asymptotic avoidance of `lgamma` cancellation for `nu >= 1e4`.
#[inline]
fn lbeta_half_and_deriv(nu: f64) -> (f64, f64) {
    const HALF_LN_PI: f64 = 0.57236494292470008707171367567653;
    let a = 0.5 * nu;
    let lb = if nu >= 1.0e4 {
        let inv_nu = 1.0 / nu;
        let inv_nu3 = inv_nu * inv_nu * inv_nu;
        -0.5 * m_log(a) + 0.25 * inv_nu - (1.0 / 24.0) * inv_nu3 + HALF_LN_PI
    } else {
        m_lgamma(a) + HALF_LN_PI - m_lgamma(a + 0.5)
    };
    let d_lb_dnu = 0.5 * (m_digamma(a) - m_digamma(a + 0.5));
    (lb, d_lb_dnu)
}

/// Lentz continued fraction `CF(x; a, b)` and `d(CF)/dnu` via dual numbers.
fn betacf_dual(x: f64, dx_dnu: f64, a: f64, da_dnu: f64, b: f64, db_dnu: f64) -> (f64, f64) {
    const MAX_IT: usize = 4000;
    const EPS: f64 = 3.0e-15;
    const TINY: f64 = 1.0e-30;

    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;
    let dqab = da_dnu + db_dnu;

    let mut c = 1.0;
    let mut dc = 0.0;

    let ratio0 = qab * x / qap;
    let dratio0 = ((dqab * x + qab * dx_dnu) * qap - (qab * x) * da_dnu) / (qap * qap);
    let mut d = 1.0 - ratio0;
    let mut dd = -dratio0;
    if m_abs(d) < TINY {
        d = TINY;
        dd = 0.0;
    }
    dd = -dd / (d * d);
    d = 1.0 / d;

    let mut h = d;
    let mut dh = dd;

    for m in 1..=MAX_IT {
        let mf = m as f64;
        let m2 = 2.0 * mf;

        // Even step: aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        let num_e = mf * (b - mf) * x;
        let dnum_e = mf * (db_dnu * x + (b - mf) * dx_dnu);
        let den_e1 = qam + m2;
        let den_e2 = a + m2;
        let den_e = den_e1 * den_e2;
        let dden_e = da_dnu * (den_e1 + den_e2);
        let aa_e = num_e / den_e;
        let daa_e = (dnum_e * den_e - num_e * dden_e) / (den_e * den_e);

        dd = daa_e * d + aa_e * dd;
        d = 1.0 + aa_e * d;
        if m_abs(d) < TINY {
            d = TINY;
            dd = 0.0;
        }
        dc = (daa_e * c - aa_e * dc) / (c * c);
        c = 1.0 + aa_e / c;
        if m_abs(c) < TINY {
            c = TINY;
            dc = 0.0;
        }
        dd = -dd / (d * d);
        d = 1.0 / d;
        let prod_e = d * c;
        let dprod_e = dd * c + d * dc;
        dh = dh * prod_e + h * dprod_e;
        h *= prod_e;

        // Odd step: aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        let t1 = a + mf;
        let t2 = qab + mf;
        let num_o = -t1 * t2 * x;
        let dnum_o = -(da_dnu * t2 * x + t1 * dqab * x + t1 * t2 * dx_dnu);
        let u1 = a + m2;
        let u2 = qap + m2;
        let den_o = u1 * u2;
        let dden_o = da_dnu * (u1 + u2);
        let aa_o = num_o / den_o;
        let daa_o = (dnum_o * den_o - num_o * dden_o) / (den_o * den_o);

        dd = daa_o * d + aa_o * dd;
        d = 1.0 + aa_o * d;
        if m_abs(d) < TINY {
            d = TINY;
            dd = 0.0;
        }
        dc = (daa_o * c - aa_o * dc) / (c * c);
        c = 1.0 + aa_o / c;
        if m_abs(c) < TINY {
            c = TINY;
            dc = 0.0;
        }
        dd = -dd / (d * d);
        d = 1.0 / d;
        let del = d * c;
        let ddel = dd * c + d * dc;
        dh = dh * del + h * ddel;
        h *= del;

        if m_abs(del - 1.0) <= EPS {
            break;
        }
    }
    (h, dh)
}

/// Student-t log-CDF and derivatives: `(ln T_nu(w), d/dw ln T_nu(w), d/dnu ln T_nu(w))`.
pub fn log_pt_and_grads(w: f64, nu: f64) -> (f64, f64, f64) {
    const LN_2: f64 = core::f64::consts::LN_2;
    const HALF_LN_PI: f64 = 0.57236494292470008707171367567653;

    if w.is_nan() || nu.is_nan() || nu <= 0.0 {
        return (f64::NAN, f64::NAN, f64::NAN);
    }
    if w == f64::INFINITY {
        return (0.0, 0.0, 0.0);
    }
    if w == f64::NEG_INFINITY {
        return (f64::NEG_INFINITY, f64::INFINITY, f64::NAN);
    }

    let w_sq = w * w;
    // Large-nu asymptotic regime (nu >= 1e5 and w^2 < 25)
    if nu >= 1.0e5 && w_sq < 25.0 {
        let x = w_sq / nu;
        let u = nu * m_log1p(x);
        let du_dnu = if x < 1.0e-4 {
            x * x
                * (0.5
                    - x * ((2.0 / 3.0)
                        - x * (0.75 - x * (0.8 - x * ((5.0 / 6.0) - x * (6.0 / 7.0))))))
        } else {
            m_log1p(x) - x / (1.0 + x)
        };
        let z0_abs = m_sqrt(u);
        let sgn = if w >= 0.0 { 1.0 } else { -1.0 };
        let z0 = sgn * z0_abs;
        let dz0_dw = if z0_abs > 1.0e-15 {
            w / (z0_abs * (1.0 + x))
        } else {
            1.0
        };
        let dz0_dnu = if z0_abs > 1.0e-15 {
            0.5 * sgn * du_dnu / z0_abs
        } else {
            0.0
        };

        let z0_2 = z0 * z0;
        let z0_4 = z0_2 * z0_2;
        let inv_nu = 1.0 / nu;
        let inv_nu2 = inv_nu * inv_nu;
        let inv_nu3 = inv_nu2 * inv_nu;
        let c = 1.0 - 0.25 * inv_nu + (2.0 * z0_2 + 3.0) * (inv_nu2 / 96.0)
            - (3.0 * z0_4 + 10.0 * z0_2 + 15.0) * (inv_nu3 / 3840.0);
        let dc_dz0 =
            4.0 * z0 * (inv_nu2 / 96.0) - (12.0 * z0_2 * z0 + 20.0 * z0) * (inv_nu3 / 3840.0);
        let dc_dnu = 0.25 * inv_nu2 - 2.0 * (2.0 * z0_2 + 3.0) * (inv_nu3 / 96.0)
            + 3.0 * (3.0 * z0_4 + 10.0 * z0_2 + 15.0) * (inv_nu2 * inv_nu2 / 3840.0);

        let z = z0 * c;
        let dz_dz0 = c + z0 * dc_dz0;
        let dz_dw = dz_dz0 * dz0_dw;
        let dz_dnu = dz_dz0 * dz0_dnu + z0 * dc_dnu;
        let (lp, ratio) = log_pnorm_and_ratio(z);
        return (lp, ratio * dz_dw, ratio * dz_dnu);
    }

    let (lb, d_lb_dnu) = lbeta_half_and_deriv(nu);
    let a = 0.5 * nu;
    let inv_nu = 1.0 / nu;

    // Log-PDF of Student-t at w
    let log_t_pdf = if nu >= 1.0e4 {
        -0.5 * m_log(nu) - HALF_LN_PI - lb - 0.5 * (nu + 1.0) * m_log1p(w_sq * inv_nu)
    } else {
        m_lgamma(0.5 * (nu + 1.0))
            - 0.5 * m_log(nu)
            - HALF_LN_PI
            - m_lgamma(a)
            - 0.5 * (nu + 1.0) * m_log1p(w_sq * inv_nu)
    };

    // Central vs tail switch: w^2 < 3*nu / (nu + 2)
    let threshold = 3.0 * nu / (nu + 2.0);
    if w_sq < threshold {
        // Use 1 - x = w^2 / (nu + w^2) < (0.5 + 1) / (0.5 + a + 2)
        let denom = nu + w_sq;
        let omx = w_sq / denom;
        let x = nu / denom;
        let domx_dnu = -w_sq / (denom * denom);
        let (cf, dcf_dnu) = betacf_dual(omx, domx_dnu, 0.5, 0.0, a, 0.5);
        let front = if omx > 0.0 {
            m_exp(0.5 * m_log(omx) + a * m_log(x) - lb) / 0.5
        } else {
            0.0
        };
        let ix_comp = front * cf;
        let dix_comp_dnu = if omx > 0.0 {
            let dfront_dnu =
                front * (0.5 * domx_dnu / omx + 0.5 * m_log(x) + a * (-domx_dnu / x) - d_lb_dnu);
            dfront_dnu * cf + front * dcf_dnu
        } else {
            0.0
        };
        let sgn = if w >= 0.0 { 1.0 } else { -1.0 };
        let cdf = 0.5 * (1.0 + sgn * ix_comp);
        let lp = m_log(cdf);
        let d_dw = m_exp(log_t_pdf - lp);
        let d_dnu = (0.5 * sgn * dix_comp_dnu) / cdf;
        return (lp, d_dw, d_dnu);
    }

    // Tail region: x = nu / (nu + w^2)
    let x = if w_sq > nu {
        let r_nu = nu / w_sq;
        r_nu / (1.0 + r_nu)
    } else {
        nu / (nu + w_sq)
    };
    let omx = if w_sq > nu {
        1.0 / (1.0 + nu / w_sq)
    } else {
        w_sq / (nu + w_sq)
    };
    let dx_dnu = x * omx * inv_nu;
    let (cf, dcf_dnu) = betacf_dual(x, dx_dnu, a, 0.5, 0.5, 0.0);

    let ln_x = if w_sq > nu {
        m_log(nu) - 2.0 * m_log(m_abs(w)) - m_log1p(nu / w_sq)
    } else {
        -m_log1p(w_sq * inv_nu)
    };
    let ln_omx = if w_sq > nu {
        -m_log1p(nu / w_sq)
    } else {
        m_log(w_sq) - m_log(nu) - m_log1p(w_sq * inv_nu)
    };
    let ln_ix = a * ln_x + 0.5 * ln_omx - lb - m_log(a) + m_log(cf);
    let d_ln_ix_dnu =
        0.5 * ln_x + a * (dx_dnu / x) - 0.5 * (dx_dnu / omx) - d_lb_dnu - inv_nu + dcf_dnu / cf;

    if w < 0.0 {
        let lp = ln_ix - LN_2;
        let d_dw = m_exp(log_t_pdf - lp);
        (lp, d_dw, d_ln_ix_dnu)
    } else {
        let lp = if ln_ix < -745.0 {
            0.0
        } else {
            m_log1p(-0.5 * m_exp(ln_ix))
        };
        let d_dw = m_exp(log_t_pdf - lp);
        let d_dnu = if ln_ix < -745.0 {
            0.0
        } else {
            let half_ix = 0.5 * m_exp(ln_ix);
            (-half_ix * d_ln_ix_dnu) / (1.0 - half_ix)
        };
        (lp, d_dw, d_dnu)
    }
}

#[inline(always)]
pub fn m_max(a: f64, b: f64) -> f64 {
    if a >= b {
        a
    } else {
        b
    }
}

#[inline(always)]
pub fn m_min(a: f64, b: f64) -> f64 {
    if a <= b {
        a
    } else {
        b
    }
}

#[inline(always)]
pub fn m_clamp(x: f64, lo: f64, hi: f64) -> f64 {
    m_min(m_max(x, lo), hi)
}

/// Regularized incomplete beta `I_x(a, a)` for `x in (0, 0.5]` and `a > 0`.
/// Since `x <= 0.5 < (a + 1) / (2*a + 2)`, Lentz's continued fraction converges directly.
pub fn reg_inc_beta_sym(x: f64, a: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    if x > 0.5 {
        return 1.0 - reg_inc_beta_sym(1.0 - x, a);
    }

    let log_beta = 2.0 * m_lgamma(a) - m_lgamma(2.0 * a);
    let front = m_exp(a * m_log(x) + a * m_log(1.0 - x) - log_beta) / a;

    const MAX_IT: usize = 200;
    const EPS: f64 = 3.0e-15;
    const TINY: f64 = 1.0e-30;

    let qab = 2.0 * a;
    let qap = a + 1.0;
    let qam = a - 1.0;

    let mut c = 1.0;
    let mut d = 1.0 - qab * x / qap;
    if m_abs(d) < TINY {
        d = TINY;
    }
    d = 1.0 / d;
    let mut h = d;

    for m in 1..=MAX_IT {
        let mf = m as f64;
        let m2 = 2.0 * mf;

        // Even step
        let aa_even = mf * (a - mf) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa_even * d;
        if m_abs(d) < TINY {
            d = TINY;
        }
        c = 1.0 + aa_even / c;
        if m_abs(c) < TINY {
            c = TINY;
        }
        d = 1.0 / d;
        h *= d * c;

        // Odd step
        let aa_odd = -(a + mf) * (qab + mf) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa_odd * d;
        if m_abs(d) < TINY {
            d = TINY;
        }
        c = 1.0 + aa_odd / c;
        if m_abs(c) < TINY {
            c = TINY;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;

        if m_abs(del - 1.0) <= EPS {
            break;
        }
    }

    m_clamp(front * h, 0.0, 1.0)
}

/// Exact quantile of symmetric `Beta(a, a)` for `u in (0, 1)` and `a > 0`.
pub fn qbeta_sym(u: f64, a: f64) -> f64 {
    if u <= 0.0 {
        return 0.0;
    }
    if u >= 1.0 {
        return 1.0;
    }
    if m_abs(u - 0.5) < 1e-16 {
        return 0.5;
    }
    if m_abs(a - 1.0) < 1e-15 {
        return u;
    }
    if u > 0.5 {
        return 1.0 - qbeta_sym(1.0 - u, a);
    }

    let log_beta = 2.0 * m_lgamma(a) - m_lgamma(2.0 * a);
    let mut lo = 0.0;
    let mut hi = 0.5;
    // Initial guess from asymptotic Beta(a, a) tail
    let mut x = m_clamp(m_pow(u * a * m_exp(log_beta), 1.0 / a), 1e-15, 0.5);

    for _ in 0..64 {
        let fx = reg_inc_beta_sym(x, a) - u;
        if m_abs(fx) < 1e-15 {
            break;
        }
        if fx < 0.0 {
            lo = x;
        } else {
            hi = x;
        }
        let pdf = m_exp((a - 1.0) * m_log(x) + (a - 1.0) * m_log(1.0 - x) - log_beta);
        let next = if pdf > 1e-300 {
            x - fx / pdf
        } else {
            0.5 * (lo + hi)
        };
        x = if next > lo && next < hi {
            next
        } else {
            0.5 * (lo + hi)
        };
        if (hi - lo) <= 1e-15 * m_max(x, 1e-12) {
            break;
        }
    }
    x
}
