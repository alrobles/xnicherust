//! Pure `#![no_std]` inline math for SIMD-friendly raster suitability kernels
//! and hoisted Student-t CDF evaluation (`PtPrecomp`).

use crate::math::{log_pnorm_and_ratio, m_exp, m_lgamma, m_log, m_log1p, m_sqrt};

/// Fast inline `exp(x)` in pure Rust `#![no_std]` (Cody-Waite range reduction).
#[inline(always)]
#[allow(clippy::excessive_precision)]
pub fn fast_exp_f64(x: f64) -> f64 {
    if x > 709.782712893384 {
        return f64::INFINITY;
    }
    if x < -745.1332191019412 {
        return 0.0;
    }
    if x.is_nan() {
        return f64::NAN;
    }
    const INV_LN2: f64 = core::f64::consts::LOG2_E;
    const LN2_HI: f64 = 0.69314718036912381649;
    const LN2_LO: f64 = 1.90821492927058770002e-10;

    let kf = (x * INV_LN2 + if x >= 0.0 { 0.5 } else { -0.5 }) as i64 as f64;
    let r = (x - kf * LN2_HI) - kf * LN2_LO;

    let r2 = r * r;
    let p = r + r2
        * (0.5
            + r * (1.66666666666666657e-1
                + r * (4.16666666666666644e-2
                    + r * (8.33333333333333322e-3
                        + r * (1.38888888888888894e-3
                            + r * (1.98412698412698413e-4
                                + r * (2.48015873015873016e-5 + r * 2.75573192239858925e-6)))))));
    let exp_r = 1.0 + p;

    let k_i = kf as i32;
    let scale_bits = ((k_i + 1023) as u64) << 52;
    if k_i <= -1023 {
        m_exp(x)
    } else {
        exp_r * f64::from_bits(scale_bits)
    }
}

/// Value-only `ln(Phi(z))` avoiding inverse Mills ratio `exp()` overhead in pixel loops.
#[inline(always)]
pub fn log_pnorm_val_f64(z: f64) -> f64 {
    if z >= 8.5 {
        return 0.0;
    }
    if z < -10.0 {
        if z == f64::NEG_INFINITY {
            return f64::NEG_INFINITY;
        }
        if z.is_nan() {
            return f64::NAN;
        }
        const HALF_LN_2PI: f64 = 0.91893853320467274178032973640562;
        let x = -z;
        let mut cf = 0.0;
        let mut k = 16usize;
        while k >= 1 {
            cf = (k as f64) / (x + cf);
            k -= 1;
        }
        return -0.5 * x * x - HALF_LN_2PI - m_log(x + cf);
    }
    log_pnorm_and_ratio(z).0
}

/// Hoisted constants for value-only Student-t log-CDF `ln T_nu(w)` at fixed `nu = p + r`.
#[derive(Clone, Copy)]
pub struct PtPrecomp {
    pub nu: f64,
    pub half_nu: f64,
    pub log_norm_beta: f64,
}

impl PtPrecomp {
    pub fn new(nu: f64) -> Self {
        const HALF_LN_PI: f64 = 0.57236494292470008707171367567653;
        let half_nu = 0.5 * nu;
        let lb = if nu >= 1.0e4 {
            let inv_nu = 1.0 / nu;
            let inv_nu3 = inv_nu * inv_nu * inv_nu;
            -0.5 * m_log(half_nu) + 0.25 * inv_nu - (1.0 / 24.0) * inv_nu3 + HALF_LN_PI
        } else {
            m_lgamma(half_nu) + HALF_LN_PI - m_lgamma(half_nu + 0.5)
        };
        Self {
            nu,
            half_nu,
            log_norm_beta: lb,
        }
    }

    /// Primal Lentz continued fraction for `I_x(a, b)` with zero dual-number overhead.
    #[inline]
    fn betacf_val(x: f64, a: f64, b: f64) -> f64 {
        const MAX_IT: usize = 2000;
        const EPS: f64 = 3.0e-15;
        const TINY: f64 = 1.0e-30;
        let qab = a + b;
        let qap = a + 1.0;
        let qam = a - 1.0;
        let mut c = 1.0;
        let mut d = 1.0 - qab * x / qap;
        if d.abs() < TINY {
            d = TINY;
        }
        d = 1.0 / d;
        let mut h = d;
        for m in 1..=MAX_IT {
            let mf = m as f64;
            let m2 = 2.0 * mf;
            let aa_e = mf * (b - mf) * x / ((qam + m2) * (a + m2));
            d = 1.0 + aa_e * d;
            if d.abs() < TINY {
                d = TINY;
            }
            c = 1.0 + aa_e / c;
            if c.abs() < TINY {
                c = TINY;
            }
            d = 1.0 / d;
            h *= d * c;

            let aa_o = -(a + mf) * (qab + mf) * x / ((a + m2) * (qap + m2));
            d = 1.0 + aa_o * d;
            if d.abs() < TINY {
                d = TINY;
            }
            c = 1.0 + aa_o / c;
            if c.abs() < TINY {
                c = TINY;
            }
            d = 1.0 / d;
            let del = d * c;
            h *= del;
            if (del - 1.0).abs() <= EPS {
                break;
            }
        }
        h
    }

    /// Hoisted value-only `ln T_nu(w)`.
    #[inline]
    pub fn log_pt(&self, w: f64) -> f64 {
        const LN_2: f64 = core::f64::consts::LN_2;
        if w.is_nan() {
            return f64::NAN;
        }
        if w == f64::INFINITY {
            return 0.0;
        }
        if w == f64::NEG_INFINITY {
            return f64::NEG_INFINITY;
        }
        let w2 = w * w;
        if self.nu >= 1.0e5 && w2 < 25.0 {
            let x = w2 / self.nu;
            let z0 = (if w >= 0.0 { 1.0 } else { -1.0 }) * m_sqrt(self.nu * m_log1p(x));
            return log_pnorm_val_f64(z0);
        }
        let x = self.nu / (self.nu + w2);
        let a = self.half_nu;
        let b = 0.5;
        let log_pref = a * m_log(x) + 0.5 * m_log1p(-x) - self.log_norm_beta;
        let ib = if x < (a + 1.0) / (a + b + 2.0) {
            m_exp(log_pref) * Self::betacf_val(x, a, b) / a
        } else {
            1.0 - m_exp(log_pref) * Self::betacf_val(1.0 - x, b, a) / b
        };
        let ib_c = ib.clamp(0.0, 1.0);
        if w >= 0.0 {
            m_log1p(-0.5 * ib_c)
        } else {
            m_log(ib_c) - LN_2
        }
    }
}
