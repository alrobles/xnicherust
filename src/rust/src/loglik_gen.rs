//! Generalized parametric niche likelihoods & 1-pass analytic gradients:
//! - `lik_kind = 10, 11`: `power_exp_skew` & `power_exp_skew_weighted` (`beta > 0.5`)
//! - `lik_kind = 12, 13`: `shifted_ncst` & `shifted_ncst_weighted` (`delta_tilde = D_sigma^-1 delta`)

use crate::cvine::{
    build_l_cov, compute_v_grad_from_sufficient, solve_lower_vec, solve_upper_t_vec, MAX_DIM,
};
use crate::loglik::{
    prior_penalty_grad_add_for_kind, prior_penalty_value_for_kind, PriorParams, MIN_KDE_WEIGHT,
    OPTIM_PENALTY,
};
use crate::math::{log_pnorm_and_ratio, m_digamma, m_exp, m_lgamma, m_log, m_max};
use crate::quadrature::log_ncst_saddlepoint_and_grads;

#[inline]
fn zero_grad(g: &mut [f64]) {
    for x in g.iter_mut() {
        *x = 0.0;
    }
}

#[inline]
fn add_outer(s_u: &mut [f64], p: usize, coef: f64, u: &[f64]) {
    for r in 0..p {
        let cr = coef * u[r];
        let row = r * p;
        for c in 0..p {
            s_u[row + c] += cr * u[c];
        }
    }
}

/// Exact R^p normalizing constant offset `c_PE(beta, p)` such that `c_PE(1, p) == 0`.
#[inline]
pub fn c_pe_norm(beta: f64, p: usize) -> f64 {
    if (beta - 1.0) == 0.0 {
        return 0.0;
    }
    const LN_2: f64 = core::f64::consts::LN_2;
    let half_p = 0.5 * (p as f64);
    let a = half_p / beta;
    half_p * (1.0 / beta - 1.0) * LN_2 - m_log(beta) + m_lgamma(a) - m_lgamma(half_p)
}

/// Exact derivative `d/d(beta) c_PE(beta, p)`.
#[inline]
pub fn dc_pe_dbeta(beta: f64, p: usize) -> f64 {
    const LN_2: f64 = core::f64::consts::LN_2;
    let a = 0.5 * (p as f64) / beta;
    -(1.0 + a * (LN_2 + m_digamma(a))) / beta
}

/// Value-only NLL for `power_exp_skew` (`is_weighted = false`) and `power_exp_skew_weighted`.
#[allow(clippy::too_many_arguments)]
pub fn loglik_power_exp_skew_family(
    theta: &[f64],
    env_occ: &[f64],
    n_occ: usize,
    m_den: &[f64],
    n_den: usize,
    w_occ: &[f64],
    w_den: &[f64],
    p: usize,
    eta: f64,
    is_weighted: bool,
    pp: &PriorParams<'_>,
    a_buf: &mut [f64],
) -> f64 {
    let n_v = p * (p - 1) / 2;
    let n_theta = 3 * p + n_v + 1;
    let lik_kind = if is_weighted { 11 } else { 10 };
    if p == 0
        || p > MAX_DIM
        || theta.len() != n_theta
        || env_occ.len() < n_occ * p
        || (is_weighted
            && (n_den == 0
                || m_den.len() < n_den * p
                || w_occ.len() < n_occ
                || w_den.len() < n_den
                || a_buf.len() < n_den))
    {
        return OPTIM_PENALTY;
    }
    let eta_beta = theta[3 * p + n_v];
    if !eta_beta.is_finite() || eta_beta > 40.0 {
        return OPTIM_PENALTY;
    }
    let beta = 0.5 + m_exp(eta_beta);
    if !beta.is_finite() || beta <= 0.5 {
        return OPTIM_PENALTY;
    }

    let (mut mu, mut sigma) = ([0.0; MAX_DIM], [0.0; MAX_DIM]);
    let (mut l_corr, mut l_cov) = ([0.0; MAX_DIM * MAX_DIM], [0.0; MAX_DIM * MAX_DIM]);
    if !build_l_cov(theta, p, eta, &mut mu, &mut sigma, &mut l_corr, &mut l_cov) {
        return OPTIM_PENALTY;
    }
    let alpha = &theta[2 * p + n_v..3 * p + n_v];

    let mut u = [0.0; MAX_DIM];
    let mut y = [0.0; MAX_DIM];
    let mut sum_occ = 0.0;
    let mut sum_log_w_occ = 0.0;

    for i in 0..n_occ {
        let row = &env_occ[i * p..(i + 1) * p];
        let mut z = 0.0;
        for k in 0..p {
            u[k] = (row[k] - mu[k]) / sigma[k];
            z += alpha[k] * u[k];
        }
        solve_lower_vec(&l_corr, p, &u, &mut y);
        let mut q = 0.0;
        for &yk in &y[..p] {
            q += yk * yk;
        }
        let q_beta = if q <= 1.0e-300 {
            0.0
        } else {
            let ln_q = m_log(q);
            if beta * ln_q > 709.0 {
                return OPTIM_PENALTY;
            }
            m_exp(beta * ln_q)
        };
        let (lp, _) = log_pnorm_and_ratio(z);
        sum_occ += 0.5 * q_beta - lp;
        if is_weighted {
            sum_log_w_occ += m_log(m_max(w_occ[i], MIN_KDE_WEIGHT));
        }
    }

    let mut den_val = 0.0;
    let mut po_const = 0.0;
    if is_weighted {
        let mut max_a = f64::NEG_INFINITY;
        for j in 0..n_den {
            let row = &m_den[j * p..(j + 1) * p];
            let mut z = 0.0;
            for k in 0..p {
                u[k] = (row[k] - mu[k]) / sigma[k];
                z += alpha[k] * u[k];
            }
            solve_lower_vec(&l_corr, p, &u, &mut y);
            let mut q = 0.0;
            for &yk in &y[..p] {
                q += yk * yk;
            }
            let aj = if q <= 1.0e-300 {
                let (lp, _) = log_pnorm_and_ratio(z);
                m_log(m_max(w_den[j], MIN_KDE_WEIGHT)) + lp
            } else {
                let ln_q = m_log(q);
                if beta * ln_q > 709.0 {
                    f64::NEG_INFINITY
                } else {
                    let (lp, _) = log_pnorm_and_ratio(z);
                    m_log(m_max(w_den[j], MIN_KDE_WEIGHT)) + lp - 0.5 * m_exp(beta * ln_q)
                }
            };
            a_buf[j] = aj;
            if aj > max_a {
                max_a = aj;
            }
        }
        if !max_a.is_finite() {
            return OPTIM_PENALTY;
        }
        let mut sum_exp = 0.0;
        for &aj in &a_buf[..n_den] {
            sum_exp += m_exp(aj - max_a);
        }
        den_val = (n_occ as f64) * (max_a + m_log(sum_exp));
    } else {
        let mut log_det = 0.0;
        for i in 0..p {
            log_det += m_log(l_cov[i * p + i]);
        }
        po_const = (n_occ as f64) * (log_det + c_pe_norm(beta, p));
    }

    let pen = prior_penalty_value_for_kind(lik_kind, theta, p, pp);
    let f = po_const + sum_occ - sum_log_w_occ + den_val + pen;
    if f.is_finite() {
        f
    } else {
        OPTIM_PENALTY
    }
}

/// 1-pass exact analytic gradient for `power_exp_skew` (`10`) and `power_exp_skew_weighted` (`11`).
#[allow(clippy::too_many_arguments)]
pub fn grad_power_exp_skew_family(
    theta: &[f64],
    env_occ: &[f64],
    n_occ: usize,
    m_den: &[f64],
    n_den: usize,
    w_occ: &[f64],
    w_den: &[f64],
    p: usize,
    eta: f64,
    is_weighted: bool,
    pp: &PriorParams<'_>,
    a_buf: &mut [f64],
    g_out: &mut [f64],
) -> f64 {
    let n_v = p * (p - 1) / 2;
    let n_theta = 3 * p + n_v + 1;
    let lik_kind = if is_weighted { 11 } else { 10 };
    if p == 0
        || p > MAX_DIM
        || theta.len() != n_theta
        || g_out.len() < n_theta
        || env_occ.len() < n_occ * p
        || (is_weighted
            && (n_den == 0
                || m_den.len() < n_den * p
                || w_occ.len() < n_occ
                || w_den.len() < n_den
                || a_buf.len() < n_den))
    {
        let g_len = g_out.len().min(n_theta);
        zero_grad(&mut g_out[..g_len]);
        return OPTIM_PENALTY;
    }

    let eta_beta = theta[3 * p + n_v];
    if !eta_beta.is_finite() || eta_beta > 40.0 {
        zero_grad(&mut g_out[..n_theta]);
        return OPTIM_PENALTY;
    }
    let beta_dot = m_exp(eta_beta);
    let beta = 0.5 + beta_dot;
    if !beta.is_finite() || beta <= 0.5 {
        zero_grad(&mut g_out[..n_theta]);
        return OPTIM_PENALTY;
    }

    let (mut mu, mut sigma) = ([0.0; MAX_DIM], [0.0; MAX_DIM]);
    let (mut l_corr, mut l_cov) = ([0.0; MAX_DIM * MAX_DIM], [0.0; MAX_DIM * MAX_DIM]);
    if !build_l_cov(theta, p, eta, &mut mu, &mut sigma, &mut l_corr, &mut l_cov) {
        zero_grad(&mut g_out[..n_theta]);
        return OPTIM_PENALTY;
    }
    let alpha = &theta[2 * p + n_v..3 * p + n_v];

    let mut u = [0.0; MAX_DIM];
    let mut y = [0.0; MAX_DIM];
    let mut v_vec = [0.0; MAX_DIM];
    let mut s_u = [0.0; MAX_DIM * MAX_DIM];
    zero_grad(&mut g_out[..n_theta]);

    let mut sum_occ = 0.0;
    let mut sum_log_w_occ = 0.0;
    let mut g_beta_sum = 0.0;

    for i in 0..n_occ {
        let row = &env_occ[i * p..(i + 1) * p];
        let mut z = 0.0;
        for k in 0..p {
            u[k] = (row[k] - mu[k]) / sigma[k];
            z += alpha[k] * u[k];
        }
        solve_lower_vec(&l_corr, p, &u, &mut y);
        solve_upper_t_vec(&l_corr, p, &y, &mut v_vec);
        let mut q = 0.0;
        for &yk in &y[..p] {
            q += yk * yk;
        }
        let (q_beta, c_q, q_beta_ln_q) = if q <= 1.0e-300 {
            (0.0, 0.0, 0.0)
        } else {
            let ln_q = m_log(q);
            if beta * ln_q > 709.0 {
                zero_grad(&mut g_out[..n_theta]);
                return OPTIM_PENALTY;
            }
            let qb = m_exp(beta * ln_q);
            let cq = 0.5 * beta * m_exp((beta - 1.0) * ln_q);
            (qb, cq, qb * ln_q)
        };
        let (lp, mills) = log_pnorm_and_ratio(z);
        sum_occ += 0.5 * q_beta - lp;
        g_beta_sum += 0.5 * q_beta_ln_q;
        if is_weighted {
            sum_log_w_occ += m_log(m_max(w_occ[i], MIN_KDE_WEIGHT));
        }

        add_outer(&mut s_u, p, 2.0 * c_q, &u);
        for k in 0..p {
            let g_uk = 2.0 * c_q * v_vec[k] - mills * alpha[k];
            g_out[k] -= g_uk / sigma[k];
            g_out[p + k] -= g_uk * u[k];
            g_out[2 * p + n_v + k] -= mills * u[k];
        }
    }

    let mut den_val = 0.0;
    let mut po_const = 0.0;
    if is_weighted {
        let mut max_a = f64::NEG_INFINITY;
        for j in 0..n_den {
            let row = &m_den[j * p..(j + 1) * p];
            let mut z = 0.0;
            for k in 0..p {
                u[k] = (row[k] - mu[k]) / sigma[k];
                z += alpha[k] * u[k];
            }
            solve_lower_vec(&l_corr, p, &u, &mut y);
            let mut q = 0.0;
            for &yk in &y[..p] {
                q += yk * yk;
            }
            let aj = if q <= 1.0e-300 {
                let (lp, _) = log_pnorm_and_ratio(z);
                m_log(m_max(w_den[j], MIN_KDE_WEIGHT)) + lp
            } else {
                let ln_q = m_log(q);
                if beta * ln_q > 709.0 {
                    f64::NEG_INFINITY
                } else {
                    let (lp, _) = log_pnorm_and_ratio(z);
                    m_log(m_max(w_den[j], MIN_KDE_WEIGHT)) + lp - 0.5 * m_exp(beta * ln_q)
                }
            };
            a_buf[j] = aj;
            if aj > max_a {
                max_a = aj;
            }
        }
        if !max_a.is_finite() {
            zero_grad(&mut g_out[..n_theta]);
            return OPTIM_PENALTY;
        }
        let mut sum_exp = 0.0;
        for &aj in &a_buf[..n_den] {
            sum_exp += m_exp(aj - max_a);
        }
        let n_occ_f = n_occ as f64;
        den_val = n_occ_f * (max_a + m_log(sum_exp));

        for j in 0..n_den {
            let pi_j = m_exp(a_buf[j] - max_a) / sum_exp;
            if pi_j == 0.0 {
                continue;
            }
            let wj = n_occ_f * pi_j;
            let row = &m_den[j * p..(j + 1) * p];
            let mut z = 0.0;
            for k in 0..p {
                u[k] = (row[k] - mu[k]) / sigma[k];
                z += alpha[k] * u[k];
            }
            solve_lower_vec(&l_corr, p, &u, &mut y);
            solve_upper_t_vec(&l_corr, p, &y, &mut v_vec);
            let mut q = 0.0;
            for &yk in &y[..p] {
                q += yk * yk;
            }
            let (c_q, q_beta_ln_q) = if q <= 1.0e-300 {
                (0.0, 0.0)
            } else {
                let ln_q = m_log(q);
                let qb = m_exp(beta * ln_q);
                let cq = 0.5 * beta * m_exp((beta - 1.0) * ln_q);
                (cq, qb * ln_q)
            };
            let (_, mills) = log_pnorm_and_ratio(z);
            g_beta_sum -= 0.5 * wj * q_beta_ln_q;
            add_outer(&mut s_u, p, -2.0 * wj * c_q, &u);
            for k in 0..p {
                let g_uk = 2.0 * c_q * v_vec[k] - mills * alpha[k];
                g_out[k] += wj * g_uk / sigma[k];
                g_out[p + k] += wj * g_uk * u[k];
                g_out[2 * p + n_v + k] += wj * mills * u[k];
            }
        }
    } else {
        let n_f = n_occ as f64;
        let mut log_det = 0.0;
        for i in 0..p {
            log_det += m_log(l_cov[i * p + i]);
            g_out[p + i] += n_f;
        }
        po_const = n_f * (log_det + c_pe_norm(beta, p));
        g_beta_sum += n_f * dc_pe_dbeta(beta, p);
    }

    g_out[3 * p + n_v] += beta_dot * g_beta_sum;

    let c_det = if is_weighted { 0.0 } else { n_occ as f64 };
    if n_v > 0
        && !compute_v_grad_from_sufficient(
            &l_corr,
            &s_u,
            c_det,
            &theta[2 * p..2 * p + n_v],
            p,
            eta,
            &mut g_out[2 * p..2 * p + n_v],
        )
    {
        zero_grad(&mut g_out[..n_theta]);
        return OPTIM_PENALTY;
    }

    prior_penalty_grad_add_for_kind(lik_kind, theta, p, pp, g_out);
    let pen = prior_penalty_value_for_kind(lik_kind, theta, p, pp);
    let f = po_const + sum_occ - sum_log_w_occ + den_val + pen;
    if !f.is_finite() {
        zero_grad(&mut g_out[..n_theta]);
        return OPTIM_PENALTY;
    }
    for g in g_out[..n_theta].iter_mut() {
        if !g.is_finite() {
            *g = 0.0;
        }
    }
    f
}

/// Value-only NLL for `shifted_ncst` (`12`) and `shifted_ncst_weighted` (`13`).
#[allow(clippy::too_many_arguments)]
pub fn loglik_shifted_ncst_family(
    theta: &[f64],
    env_occ: &[f64],
    n_occ: usize,
    m_den: &[f64],
    n_den: usize,
    w_occ: &[f64],
    w_den: &[f64],
    p: usize,
    eta: f64,
    is_weighted: bool,
    pp: &PriorParams<'_>,
    a_buf: &mut [f64],
) -> f64 {
    let n_v = p * (p - 1) / 2;
    let n_theta = 4 * p + n_v + 1;
    let lik_kind = if is_weighted { 13 } else { 12 };
    if p == 0
        || p > MAX_DIM
        || theta.len() != n_theta
        || env_occ.len() < n_occ * p
        || (is_weighted
            && (n_den == 0
                || m_den.len() < n_den * p
                || w_occ.len() < n_occ
                || w_den.len() < n_den
                || a_buf.len() < n_den))
    {
        return OPTIM_PENALTY;
    }

    let log_r = theta[3 * p + n_v];
    if !log_r.is_finite() || log_r > 40.0 {
        return OPTIM_PENALTY;
    }
    let r = m_exp(log_r);
    if !r.is_finite() || r <= 0.0 {
        return OPTIM_PENALTY;
    }

    let (mut mu, mut sigma) = ([0.0; MAX_DIM], [0.0; MAX_DIM]);
    let (mut l_corr, mut l_cov) = ([0.0; MAX_DIM * MAX_DIM], [0.0; MAX_DIM * MAX_DIM]);
    if !build_l_cov(theta, p, eta, &mut mu, &mut sigma, &mut l_corr, &mut l_cov) {
        return OPTIM_PENALTY;
    }
    let alpha = &theta[2 * p + n_v..3 * p + n_v];
    let delta_t = &theta[3 * p + n_v + 1..4 * p + n_v + 1];

    let mut y_delta = [0.0; MAX_DIM];
    solve_lower_vec(&l_corr, p, delta_t, &mut y_delta);
    let mut q_delta = 0.0;
    let mut z_delta = 0.0;
    for k in 0..p {
        q_delta += y_delta[k] * y_delta[k];
        z_delta += alpha[k] * delta_t[k];
    }

    let mut u = [0.0; MAX_DIM];
    let mut y_u = [0.0; MAX_DIM];
    let mut sum_log_i_occ = 0.0;
    let mut sum_log_w_occ = 0.0;

    for i in 0..n_occ {
        let row = &env_occ[i * p..(i + 1) * p];
        let mut z_u = 0.0;
        for k in 0..p {
            u[k] = (row[k] - mu[k]) / sigma[k];
            z_u += alpha[k] * u[k];
        }
        solve_lower_vec(&l_corr, p, &u, &mut y_u);
        let (mut q_u, mut cross) = (0.0, 0.0);
        for k in 0..p {
            q_u += y_u[k] * y_u[k];
            cross += y_u[k] * y_delta[k];
        }
        let (log_i, _, _, _, _, _, _) =
            log_ncst_saddlepoint_and_grads(q_u, cross, q_delta, z_u, z_delta, r, p, false);
        sum_log_i_occ += log_i;
        if is_weighted {
            sum_log_w_occ += m_log(m_max(w_occ[i], MIN_KDE_WEIGHT));
        }
    }

    let mut den_val = 0.0;
    let mut po_const = 0.0;
    if is_weighted {
        let mut max_a = f64::NEG_INFINITY;
        for j in 0..n_den {
            let row = &m_den[j * p..(j + 1) * p];
            let mut z_u = 0.0;
            for k in 0..p {
                u[k] = (row[k] - mu[k]) / sigma[k];
                z_u += alpha[k] * u[k];
            }
            solve_lower_vec(&l_corr, p, &u, &mut y_u);
            let (mut q_u, mut cross) = (0.0, 0.0);
            for k in 0..p {
                q_u += y_u[k] * y_u[k];
                cross += y_u[k] * y_delta[k];
            }
            let (log_i, _, _, _, _, _, _) =
                log_ncst_saddlepoint_and_grads(q_u, cross, q_delta, z_u, z_delta, r, p, false);
            let aj = m_log(m_max(w_den[j], MIN_KDE_WEIGHT)) + log_i;
            a_buf[j] = aj;
            if aj > max_a {
                max_a = aj;
            }
        }
        let mut sum_exp = 0.0;
        for &aj in &a_buf[..n_den] {
            sum_exp += m_exp(aj - max_a);
        }
        den_val = (n_occ as f64) * (max_a + m_log(sum_exp));
    } else {
        let n_f = n_occ as f64;
        let mut log_det = 0.0;
        for i in 0..p {
            log_det += m_log(l_cov[i * p + i]);
        }
        log_det *= 2.0;
        po_const = 0.5 * n_f * log_det + 0.5 * n_f * (p as f64) * log_r + n_f * m_lgamma(0.5 * r);
    }

    let pen = prior_penalty_value_for_kind(lik_kind, theta, p, pp);
    let f = po_const - sum_log_i_occ - sum_log_w_occ + den_val + pen;
    if f.is_finite() {
        f
    } else {
        OPTIM_PENALTY
    }
}

/// 1-pass exact analytic gradient for `shifted_ncst` (`12`) and `shifted_ncst_weighted` (`13`).
#[allow(clippy::too_many_arguments)]
pub fn grad_shifted_ncst_family(
    theta: &[f64],
    env_occ: &[f64],
    n_occ: usize,
    m_den: &[f64],
    n_den: usize,
    w_occ: &[f64],
    w_den: &[f64],
    p: usize,
    eta: f64,
    is_weighted: bool,
    pp: &PriorParams<'_>,
    a_buf: &mut [f64],
    g_out: &mut [f64],
) -> f64 {
    let n_v = p * (p - 1) / 2;
    let n_theta = 4 * p + n_v + 1;
    let lik_kind = if is_weighted { 13 } else { 12 };
    if p == 0
        || p > MAX_DIM
        || theta.len() != n_theta
        || g_out.len() < n_theta
        || env_occ.len() < n_occ * p
        || (is_weighted
            && (n_den == 0
                || m_den.len() < n_den * p
                || w_occ.len() < n_occ
                || w_den.len() < n_den
                || a_buf.len() < n_den))
    {
        let g_len = g_out.len().min(n_theta);
        zero_grad(&mut g_out[..g_len]);
        return OPTIM_PENALTY;
    }

    let log_r = theta[3 * p + n_v];
    if !log_r.is_finite() || log_r > 40.0 {
        zero_grad(&mut g_out[..n_theta]);
        return OPTIM_PENALTY;
    }
    let r = m_exp(log_r);
    if !r.is_finite() || r <= 0.0 {
        zero_grad(&mut g_out[..n_theta]);
        return OPTIM_PENALTY;
    }

    let (mut mu, mut sigma) = ([0.0; MAX_DIM], [0.0; MAX_DIM]);
    let (mut l_corr, mut l_cov) = ([0.0; MAX_DIM * MAX_DIM], [0.0; MAX_DIM * MAX_DIM]);
    if !build_l_cov(theta, p, eta, &mut mu, &mut sigma, &mut l_corr, &mut l_cov) {
        zero_grad(&mut g_out[..n_theta]);
        return OPTIM_PENALTY;
    }
    let alpha = &theta[2 * p + n_v..3 * p + n_v];
    let delta_t = &theta[3 * p + n_v + 1..4 * p + n_v + 1];

    let mut y_delta = [0.0; MAX_DIM];
    let mut v_delta = [0.0; MAX_DIM];
    solve_lower_vec(&l_corr, p, delta_t, &mut y_delta);
    solve_upper_t_vec(&l_corr, p, &y_delta, &mut v_delta);
    let mut q_delta = 0.0;
    let mut z_delta = 0.0;
    for k in 0..p {
        q_delta += y_delta[k] * y_delta[k];
        z_delta += alpha[k] * delta_t[k];
    }

    let mut u = [0.0; MAX_DIM];
    let mut y_u = [0.0; MAX_DIM];
    let mut v_u = [0.0; MAX_DIM];
    let mut s_uu = [0.0; MAX_DIM * MAX_DIM];
    let mut s_udelta = [0.0; MAX_DIM];
    let mut c_dd = 0.0;
    zero_grad(&mut g_out[..n_theta]);

    let delta_off = 3 * p + n_v + 1;
    let mut sum_log_i_occ = 0.0;
    let mut sum_log_w_occ = 0.0;

    for i in 0..n_occ {
        let row = &env_occ[i * p..(i + 1) * p];
        let mut z_u = 0.0;
        for k in 0..p {
            u[k] = (row[k] - mu[k]) / sigma[k];
            z_u += alpha[k] * u[k];
        }
        solve_lower_vec(&l_corr, p, &u, &mut y_u);
        solve_upper_t_vec(&l_corr, p, &y_u, &mut v_u);
        let (mut q_u, mut cross) = (0.0, 0.0);
        for k in 0..p {
            q_u += y_u[k] * y_u[k];
            cross += y_u[k] * y_delta[k];
        }
        let (log_i, d_qu, d_cr, d_qdelta, d_zu, d_zdelta, d_r) =
            log_ncst_saddlepoint_and_grads(q_u, cross, q_delta, z_u, z_delta, r, p, true);
        sum_log_i_occ += log_i;
        if is_weighted {
            sum_log_w_occ += m_log(m_max(w_occ[i], MIN_KDE_WEIGHT));
        }

        // NLL weight omega = -1
        add_outer(&mut s_uu, p, -2.0 * d_qu, &u);
        c_dd -= 2.0 * d_qdelta;
        for k in 0..p {
            s_udelta[k] -= d_cr * u[k];
            let g_uk = 2.0 * d_qu * v_u[k] + d_cr * v_delta[k] + d_zu * alpha[k];
            g_out[k] += g_uk / sigma[k];
            g_out[p + k] += g_uk * u[k];
            g_out[2 * p + n_v + k] -= d_zu * u[k] + d_zdelta * delta_t[k];
            g_out[delta_off + k] -=
                d_cr * v_u[k] + 2.0 * d_qdelta * v_delta[k] + d_zdelta * alpha[k];
        }
        g_out[3 * p + n_v] -= r * d_r;
    }

    let mut den_val = 0.0;
    if is_weighted {
        let mut max_a = f64::NEG_INFINITY;
        for j in 0..n_den {
            let row = &m_den[j * p..(j + 1) * p];
            let mut z_u = 0.0;
            for k in 0..p {
                u[k] = (row[k] - mu[k]) / sigma[k];
                z_u += alpha[k] * u[k];
            }
            solve_lower_vec(&l_corr, p, &u, &mut y_u);
            let (mut q_u, mut cross) = (0.0, 0.0);
            for k in 0..p {
                q_u += y_u[k] * y_u[k];
                cross += y_u[k] * y_delta[k];
            }
            let (log_i, _, _, _, _, _, _) =
                log_ncst_saddlepoint_and_grads(q_u, cross, q_delta, z_u, z_delta, r, p, false);
            let aj = m_log(m_max(w_den[j], MIN_KDE_WEIGHT)) + log_i;
            a_buf[j] = aj;
            if aj > max_a {
                max_a = aj;
            }
        }
        let mut sum_exp = 0.0;
        for &aj in &a_buf[..n_den] {
            sum_exp += m_exp(aj - max_a);
        }
        let n_occ_f = n_occ as f64;
        den_val = n_occ_f * (max_a + m_log(sum_exp));

        for j in 0..n_den {
            let pi_j = m_exp(a_buf[j] - max_a) / sum_exp;
            if pi_j == 0.0 {
                continue;
            }
            let wj = n_occ_f * pi_j;
            let row = &m_den[j * p..(j + 1) * p];
            let mut z_u = 0.0;
            for k in 0..p {
                u[k] = (row[k] - mu[k]) / sigma[k];
                z_u += alpha[k] * u[k];
            }
            solve_lower_vec(&l_corr, p, &u, &mut y_u);
            solve_upper_t_vec(&l_corr, p, &y_u, &mut v_u);
            let (mut q_u, mut cross) = (0.0, 0.0);
            for k in 0..p {
                q_u += y_u[k] * y_u[k];
                cross += y_u[k] * y_delta[k];
            }
            let (_, d_qu, d_cr, d_qdelta, d_zu, d_zdelta, d_r) =
                log_ncst_saddlepoint_and_grads(q_u, cross, q_delta, z_u, z_delta, r, p, true);

            add_outer(&mut s_uu, p, 2.0 * wj * d_qu, &u);
            c_dd += 2.0 * wj * d_qdelta;
            for k in 0..p {
                s_udelta[k] += wj * d_cr * u[k];
                let g_uk = 2.0 * d_qu * v_u[k] + d_cr * v_delta[k] + d_zu * alpha[k];
                g_out[k] -= wj * g_uk / sigma[k];
                g_out[p + k] -= wj * g_uk * u[k];
                g_out[2 * p + n_v + k] += wj * (d_zu * u[k] + d_zdelta * delta_t[k]);
                g_out[delta_off + k] +=
                    wj * (d_cr * v_u[k] + 2.0 * d_qdelta * v_delta[k] + d_zdelta * alpha[k]);
            }
            g_out[3 * p + n_v] += wj * r * d_r;
        }
    }

    let mut po_const = 0.0;
    if !is_weighted {
        let n_f = n_occ as f64;
        let mut log_det = 0.0;
        for i in 0..p {
            log_det += m_log(l_cov[i * p + i]);
            g_out[p + i] += n_f;
        }
        log_det *= 2.0;
        po_const = 0.5 * n_f * log_det + 0.5 * n_f * (p as f64) * log_r + n_f * m_lgamma(0.5 * r);
        g_out[3 * p + n_v] += n_f * 0.5 * ((p as f64) + r * m_digamma(0.5 * r));
    }

    let mut s_sncst = [0.0; MAX_DIM * MAX_DIM];
    for r_i in 0..p {
        for c_i in 0..p {
            s_sncst[r_i * p + c_i] = s_uu[r_i * p + c_i]
                + (s_udelta[r_i] * delta_t[c_i] + delta_t[r_i] * s_udelta[c_i])
                + c_dd * delta_t[r_i] * delta_t[c_i];
        }
    }

    let c_det = if is_weighted { 0.0 } else { n_occ as f64 };
    if n_v > 0
        && !compute_v_grad_from_sufficient(
            &l_corr,
            &s_sncst,
            c_det,
            &theta[2 * p..2 * p + n_v],
            p,
            eta,
            &mut g_out[2 * p..2 * p + n_v],
        )
    {
        zero_grad(&mut g_out[..n_theta]);
        return OPTIM_PENALTY;
    }

    prior_penalty_grad_add_for_kind(lik_kind, theta, p, pp, g_out);
    let pen = prior_penalty_value_for_kind(lik_kind, theta, p, pp);
    let f = po_const - sum_log_i_occ - sum_log_w_occ + den_val + pen;
    if !f.is_finite() {
        zero_grad(&mut g_out[..n_theta]);
        return OPTIM_PENALTY;
    }
    for g in g_out[..n_theta].iter_mut() {
        if !g.is_finite() {
            *g = 0.0;
        }
    }
    f
}
