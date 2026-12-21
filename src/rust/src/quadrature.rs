//! Closed-form Skew-t integral and mode-centered DE saddlepoint quadrature for NCST.

use crate::math::{
    log_pnorm_and_ratio, log_pt_and_grads, m_digamma, m_exp, m_lgamma, m_log, m_max, m_sqrt,
};

const DE_K: usize = 36;
const DE_TAU_MIN: f64 = -4.2;
const DE_TAU_MAX: f64 = 5.2;

/// Exact 0-quadrature `log_skew_t_integral` and partial derivatives `(log_i, d_dq, d_dz, d_dr)`.
pub fn log_skew_t_exact_and_grads(q: f64, z: f64, r: f64, p: usize) -> (f64, f64, f64, f64) {
    let nu = (p as f64) + r;
    let q_plus_r = q + r;
    let sqrt_nu_qr = m_sqrt(nu / q_plus_r);
    let w = z * sqrt_nu_qr;
    let (lp, dlp_dw, dlp_dnu) = log_pt_and_grads(w, nu);
    let log_i = m_lgamma(0.5 * nu) + lp;
    let d_dq = dlp_dw * (-0.5 * w / q_plus_r);
    let d_dz = dlp_dw * sqrt_nu_qr;
    let d_dr =
        0.5 * m_digamma(0.5 * nu) + dlp_dnu + dlp_dw * (0.5 * w * (1.0 / nu - 1.0 / q_plus_r));
    (log_i, d_dq, d_dz, d_dr)
}

/// Mode-centered double-exponential saddlepoint quadrature for `log_ncst_integral`
/// and discrete-consistent partial derivatives `(log_i, d_dqt, d_dcross, d_dqxi, d_dzt, d_dzxi, d_dr)`.
#[allow(clippy::too_many_arguments)]
pub fn log_ncst_saddlepoint_and_grads(
    qt: f64,
    cross: f64,
    qxi: f64,
    zt: f64,
    zxi: f64,
    r: f64,
    p: usize,
    need_grad: bool,
) -> (f64, f64, f64, f64, f64, f64, f64) {
    const SQRT_2: f64 = core::f64::consts::SQRT_2;
    let a1 = 0.5 * ((p as f64) + r);
    let inv_r = 1.0 / r;
    let sqrt_2_r = m_sqrt(2.0 * inv_r);
    let beta = 1.0 + qt * inv_r;
    let gamma = sqrt_2_r * cross;

    let disc = m_sqrt(gamma * gamma + 16.0 * beta * a1);
    let w_star = if gamma >= 0.0 {
        (gamma + disc) / (4.0 * beta)
    } else {
        (4.0 * a1) / (-gamma + disc)
    };
    let s_star = 2.0 * m_log(w_star);
    let neg_h2 = 0.5 * beta * w_star * w_star + 0.5 * a1;
    let sigma_s = 1.0 / m_sqrt(neg_h2);

    let q_perp = if qt > 1.0e-30 {
        m_max(0.0, qxi - (cross * cross) / qt)
    } else {
        qxi
    };
    let cross_over_qt = if qt > 1.0e-30 { cross / qt } else { 0.0 };

    let h_tau = (DE_TAU_MAX - DE_TAU_MIN) / ((DE_K - 1) as f64);
    let mut terms = [f64::NEG_INFINITY; DE_K];
    let mut phi_arr = [0.0f64; DE_K];
    let mut s_arr = [0.0f64; DE_K];
    let mut u_arr = [0.0f64; DE_K];
    let mut sq_arr = [0.0f64; DE_K];
    let mut mills_arr = [0.0f64; DE_K];

    let mut max_term = f64::NEG_INFINITY;
    for m in 0..DE_K {
        let tau = DE_TAU_MIN + (m as f64) * h_tau;
        let emt = m_exp(-tau);
        let phi_m = SQRT_2 * tau - 0.4 * emt;
        let dphi_m = SQRT_2 + 0.4 * emt;
        let trap_w = if m == 0 || m == DE_K - 1 {
            0.5 * h_tau
        } else {
            h_tau
        };

        let s_m = s_star + sigma_s * phi_m;
        let u_m = m_exp(s_m);
        let s_q = m_sqrt(2.0 * u_m * inv_r);
        let q_iq = if qt > 1.0e-30 {
            let diff = s_q - cross_over_qt;
            m_max(0.0, qt * diff * diff + q_perp)
        } else {
            qxi
        };
        let z_iq = s_q * zt - zxi;
        let (lp, mills) = if need_grad {
            log_pnorm_and_ratio(z_iq)
        } else {
            (log_pnorm_and_ratio(z_iq).0, 0.0)
        };

        let term = m_log(trap_w * dphi_m) + a1 * s_m - u_m - 0.5 * q_iq + lp;
        terms[m] = term;
        phi_arr[m] = phi_m;
        s_arr[m] = s_m;
        u_arr[m] = u_m;
        sq_arr[m] = s_q;
        mills_arr[m] = mills;
        if term > max_term {
            max_term = term;
        }
    }

    if !max_term.is_finite() {
        return (f64::NEG_INFINITY, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    }
    let mut sum_exp = 0.0;
    for &t in &terms {
        sum_exp += m_exp(t - max_term);
    }
    let log_i = m_log(sigma_s) + max_term + m_log(sum_exp);
    if !need_grad {
        return (log_i, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    }

    let mut e_u = 0.0;
    let mut e_sq = 0.0;
    let mut e_mills = 0.0;
    let mut e_sq_mills = 0.0;
    let mut e_s = 0.0;
    let mut a0 = 0.0;
    let mut a1_sum = 0.0;

    for m in 0..DE_K {
        let om = m_exp(terms[m] - max_term) / sum_exp;
        let u_m = u_arr[m];
        let s_q = sq_arr[m];
        let mills = mills_arr[m];
        let s_m = s_arr[m];
        let d_ds = a1 - beta * u_m + 0.5 * s_q * cross + 0.5 * s_q * zt * mills;

        e_u += om * u_m;
        e_sq += om * s_q;
        e_mills += om * mills;
        e_sq_mills += om * s_q * mills;
        e_s += om * s_m;
        a0 += om * d_ds;
        a1_sum += om * phi_arr[m] * d_ds;
    }
    let a1_coef = (1.0 / sigma_s) + a1_sum;

    // Implicit derivatives of (s*, sigma_s) w.r.t. (beta, gamma, a1)
    let dw_dbeta = -2.0 * w_star * w_star / disc;
    let dw_dgamma = w_star / disc;
    let dw_da1 = 2.0 / disc;

    let ds_dbeta = -4.0 * w_star / disc;
    let ds_dgamma = 2.0 / disc;
    let ds_da1 = 4.0 / (w_star * disc);

    let sig3 = -0.5 * sigma_s * sigma_s * sigma_s;
    let dsig_dbeta = sig3 * (0.5 * w_star * w_star + beta * w_star * dw_dbeta);
    let dsig_dgamma = sig3 * (beta * w_star * dw_dgamma);
    let dsig_da1 = sig3 * (0.5 + beta * w_star * dw_da1);

    let ds_dqt = ds_dbeta * inv_r;
    let dsig_dqt = dsig_dbeta * inv_r;

    let ds_dcross = ds_dgamma * sqrt_2_r;
    let dsig_dcross = dsig_dgamma * sqrt_2_r;

    let dbeta_dr = -qt * inv_r * inv_r;
    let dgamma_dr = -0.5 * gamma * inv_r;
    let ds_dr = ds_dbeta * dbeta_dr + ds_dgamma * dgamma_dr + ds_da1 * 0.5;
    let dsig_dr = dsig_dbeta * dbeta_dr + dsig_dgamma * dgamma_dr + dsig_da1 * 0.5;

    let d_dqt = -e_u * inv_r + a0 * ds_dqt + a1_coef * dsig_dqt;
    let d_dcross = e_sq + a0 * ds_dcross + a1_coef * dsig_dcross;
    let d_dqxi = -0.5;
    let d_dzt = e_sq_mills;
    let d_dzxi = -e_mills;
    let d_dr = 0.5 * e_s + (qt * inv_r * inv_r) * e_u
        - (0.5 * cross * inv_r) * e_sq
        - (0.5 * zt * inv_r) * e_sq_mills
        + a0 * ds_dr
        + a1_coef * dsig_dr;

    (log_i, d_dqt, d_dcross, d_dqxi, d_dzt, d_dzxi, d_dr)
}

/// Value-only DE36 saddlepoint quadrature for bulk pixel suitability projections.
#[allow(clippy::too_many_arguments)]
pub fn log_ncst_saddlepoint_val(
    qt: f64,
    cross: f64,
    qxi: f64,
    zt: f64,
    zxi: f64,
    r: f64,
    p: usize,
) -> f64 {
    const SQRT_2: f64 = core::f64::consts::SQRT_2;
    let a1 = 0.5 * ((p as f64) + r);
    let inv_r = 1.0 / r;
    let sqrt_2_r = m_sqrt(2.0 * inv_r);
    let beta = 1.0 + qt * inv_r;
    let gamma = sqrt_2_r * cross;

    let disc = m_sqrt(gamma * gamma + 16.0 * beta * a1);
    let w_star = if gamma >= 0.0 {
        (gamma + disc) / (4.0 * beta)
    } else {
        (4.0 * a1) / (-gamma + disc)
    };
    let s_star = 2.0 * m_log(w_star);
    let neg_h2 = 0.5 * beta * w_star * w_star + 0.5 * a1;
    let sigma_s = 1.0 / m_sqrt(neg_h2);

    let q_perp = if qt > 1.0e-30 {
        m_max(0.0, qxi - (cross * cross) / qt)
    } else {
        qxi
    };
    let cross_over_qt = if qt > 1.0e-30 { cross / qt } else { 0.0 };
    let h_tau = (DE_TAU_MAX - DE_TAU_MIN) / ((DE_K - 1) as f64);
    let sq_base = sqrt_2_r * w_star;

    let mut terms = [f64::NEG_INFINITY; DE_K];
    let mut max_term = f64::NEG_INFINITY;
    for (m, term_slot) in terms.iter_mut().enumerate() {
        let tau = DE_TAU_MIN + (m as f64) * h_tau;
        let emt = m_exp(-tau);
        let phi_m = SQRT_2 * tau - 0.4 * emt;
        let dphi_m = SQRT_2 + 0.4 * emt;
        let trap_w = if m == 0 || m == DE_K - 1 {
            0.5 * h_tau
        } else {
            h_tau
        };

        let half_shift = 0.5 * sigma_s * phi_m;
        let h_m = m_exp(half_shift);
        let wh = w_star * h_m;
        let u_m = wh * wh;
        let s_m = s_star + 2.0 * half_shift;
        let s_q = sq_base * h_m;
        let q_iq = if qt > 1.0e-30 {
            let diff = s_q - cross_over_qt;
            m_max(0.0, qt * diff * diff + q_perp)
        } else {
            qxi
        };
        let z_iq = s_q * zt - zxi;
        let lp = crate::simd_math::log_pnorm_val_f64(z_iq);
        let term = m_log(trap_w * dphi_m) + a1 * s_m - u_m - 0.5 * q_iq + lp;
        *term_slot = term;
        if term > max_term {
            max_term = term;
        }
    }

    if !max_term.is_finite() {
        return f64::NEG_INFINITY;
    }
    let mut sum_exp = 0.0;
    for &t in &terms {
        sum_exp += m_exp(t - max_term);
    }
    m_log(sigma_s) + max_term + m_log(sum_exp)
}
