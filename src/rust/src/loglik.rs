//! Gaussian ellipsoidal niche log-likelihood kernels and hybrid analytic gradients.

use crate::cvine::{build_l_cov, solve_lower_vec, solve_upper_t_vec, MAX_DIM};
use crate::math::{m_abs, m_exp, m_log, m_max};

pub const OPTIM_PENALTY: f64 = 1.0e300;
pub const MIN_KDE_WEIGHT: f64 = 1.0e-300;
pub const MAX_THETA: usize = 4 * MAX_DIM + MAX_DIM * (MAX_DIM - 1) / 2 + 1;

#[derive(Clone, Copy)]
pub struct PriorParams<'a> {
    pub mu_center: &'a [f64],
    pub mu_lambda: f64,
    pub log_sigma_center: &'a [f64],
    pub log_sigma_lambda: f64,
    pub v_lambda: f64,
    pub alpha_lambda: f64,
    pub log_r_center: f64,
    pub log_r_lambda: f64,
    pub beta_lambda: f64,
    pub delta_lambda: f64,
}

impl<'a> PriorParams<'a> {
    pub const fn none() -> Self {
        Self {
            mu_center: &[],
            mu_lambda: 0.0,
            log_sigma_center: &[],
            log_sigma_lambda: 0.0,
            v_lambda: 0.0,
            alpha_lambda: 0.0,
            log_r_center: core::f64::consts::LN_10,
            log_r_lambda: 0.0,
            beta_lambda: 0.0,
            delta_lambda: 0.0,
        }
    }
}

pub fn prior_penalty_value_for_kind(
    lik_kind: i32,
    theta: &[f64],
    p: usize,
    pp: &PriorParams<'_>,
) -> f64 {
    let n_v = p * (p - 1) / 2;
    let has_alpha = matches!(lik_kind, 4..=13);
    let has_log_r = matches!(lik_kind, 6 | 7 | 8 | 9 | 12 | 13);
    let has_beta = matches!(lik_kind, 10 | 11);
    let has_delta = matches!(lik_kind, 12 | 13);
    let mut pen = 0.0;
    if pp.mu_lambda > 0.0 && pp.mu_center.len() == p && pp.log_sigma_center.len() == p {
        let mut s = 0.0;
        for k in 0..p {
            let scale = m_exp(pp.log_sigma_center[k]);
            let d = (theta[k] - pp.mu_center[k]) / scale;
            s += d * d;
        }
        pen += pp.mu_lambda * s;
    }
    if pp.log_sigma_lambda > 0.0 && pp.log_sigma_center.len() == p {
        let mut s = 0.0;
        for k in 0..p {
            let d = theta[p + k] - pp.log_sigma_center[k];
            s += d * d;
        }
        pen += pp.log_sigma_lambda * s;
    }
    if pp.v_lambda > 0.0 && n_v > 0 {
        let mut s = 0.0;
        for k in 0..n_v {
            let vk = theta[2 * p + k];
            s += vk * vk;
        }
        pen += pp.v_lambda * s;
    }
    if has_alpha && pp.alpha_lambda > 0.0 {
        let alpha_off = 2 * p + n_v;
        let mut s = 0.0;
        for k in 0..p {
            let a = theta[alpha_off + k];
            s += a * a;
        }
        pen += pp.alpha_lambda * s;
    }
    if has_log_r && pp.log_r_lambda > 0.0 {
        let d = theta[3 * p + n_v] - pp.log_r_center;
        pen += pp.log_r_lambda * d * d;
    }
    if has_beta && pp.beta_lambda > 0.0 {
        const LN_HALF: f64 = -core::f64::consts::LN_2;
        let d = theta[3 * p + n_v] - LN_HALF;
        pen += pp.beta_lambda * d * d;
    }
    if has_delta && pp.delta_lambda > 0.0 {
        let delta_off = 3 * p + n_v + 1;
        let mut s = 0.0;
        for k in 0..p {
            let dk = theta[delta_off + k];
            s += dk * dk;
        }
        pen += pp.delta_lambda * s;
    }
    pen
}

pub fn prior_penalty_grad_add_for_kind(
    lik_kind: i32,
    theta: &[f64],
    p: usize,
    pp: &PriorParams<'_>,
    g: &mut [f64],
) {
    let n_v = p * (p - 1) / 2;
    let has_alpha = matches!(lik_kind, 4..=13);
    let has_log_r = matches!(lik_kind, 6 | 7 | 8 | 9 | 12 | 13);
    let has_beta = matches!(lik_kind, 10 | 11);
    let has_delta = matches!(lik_kind, 12 | 13);
    if pp.mu_lambda > 0.0 && pp.mu_center.len() == p && pp.log_sigma_center.len() == p {
        for k in 0..p {
            let scale = m_exp(pp.log_sigma_center[k]);
            let d = (theta[k] - pp.mu_center[k]) / scale;
            g[k] += 2.0 * pp.mu_lambda * d / scale;
        }
    }
    if pp.log_sigma_lambda > 0.0 && pp.log_sigma_center.len() == p {
        for k in 0..p {
            let d = theta[p + k] - pp.log_sigma_center[k];
            g[p + k] += 2.0 * pp.log_sigma_lambda * d;
        }
    }
    if pp.v_lambda > 0.0 && n_v > 0 {
        for k in 0..n_v {
            g[2 * p + k] += 2.0 * pp.v_lambda * theta[2 * p + k];
        }
    }
    if has_alpha && pp.alpha_lambda > 0.0 {
        let alpha_off = 2 * p + n_v;
        for k in 0..p {
            g[alpha_off + k] += 2.0 * pp.alpha_lambda * theta[alpha_off + k];
        }
    }
    if has_log_r && pp.log_r_lambda > 0.0 {
        let idx = 3 * p + n_v;
        g[idx] += 2.0 * pp.log_r_lambda * (theta[idx] - pp.log_r_center);
    }
    if has_beta && pp.beta_lambda > 0.0 {
        const LN_HALF: f64 = -core::f64::consts::LN_2;
        let idx = 3 * p + n_v;
        g[idx] += 2.0 * pp.beta_lambda * (theta[idx] - LN_HALF);
    }
    if has_delta && pp.delta_lambda > 0.0 {
        let delta_off = 3 * p + n_v + 1;
        for k in 0..p {
            g[delta_off + k] += 2.0 * pp.delta_lambda * theta[delta_off + k];
        }
    }
}

pub fn prior_penalty_value(
    theta: &[f64],
    p: usize,
    n_v: usize,
    has_alpha: bool,
    pp: &PriorParams<'_>,
) -> f64 {
    let kind = if theta.len() > 3 * p + n_v {
        6
    } else if has_alpha {
        4
    } else {
        3
    };
    prior_penalty_value_for_kind(kind, theta, p, pp)
}

pub fn prior_penalty_grad_add(
    theta: &[f64],
    p: usize,
    n_v: usize,
    has_alpha: bool,
    pp: &PriorParams<'_>,
    g: &mut [f64],
) {
    let kind = if theta.len() > 3 * p + n_v {
        6
    } else if has_alpha {
        4
    } else {
        3
    };
    prior_penalty_grad_add_for_kind(kind, theta, p, pp, g);
}

pub fn loglik_presence_only(
    theta: &[f64],
    env_occ: &[f64],
    n_occ: usize,
    p: usize,
    eta: f64,
) -> f64 {
    let n_v = p * (p - 1) / 2;
    if p == 0 || p > MAX_DIM || theta.len() != 2 * p + n_v || env_occ.len() < n_occ * p {
        return OPTIM_PENALTY;
    }

    let mut mu = [0.0f64; MAX_DIM];
    let mut sigma = [0.0f64; MAX_DIM];
    let mut l_corr = [0.0f64; MAX_DIM * MAX_DIM];
    let mut l_cov = [0.0f64; MAX_DIM * MAX_DIM];
    if !build_l_cov(theta, p, eta, &mut mu, &mut sigma, &mut l_corr, &mut l_cov) {
        return OPTIM_PENALTY;
    }

    let mut diff = [0.0f64; MAX_DIM];
    let mut y = [0.0f64; MAX_DIM];
    let mut sum_q = 0.0;
    for i in 0..n_occ {
        let row = &env_occ[i * p..(i + 1) * p];
        for k in 0..p {
            diff[k] = row[k] - mu[k];
        }
        solve_lower_vec(&l_cov, p, &diff, &mut y);
        for &yk in &y[..p] {
            sum_q += yk * yk;
        }
    }

    let mut log_det = 0.0;
    for i in 0..p {
        log_det += m_log(l_cov[i * p + i]);
    }
    log_det *= 2.0;

    let neg_log = 0.5 * (n_occ as f64) * log_det + 0.5 * sum_q;
    if neg_log.is_finite() {
        neg_log
    } else {
        OPTIM_PENALTY
    }
}

#[allow(clippy::too_many_arguments)]
pub fn loglik_weighted_family(
    theta: &[f64],
    env_occ: &[f64],
    n_occ: usize,
    m_den: &[f64],
    n_den: usize,
    w_occ: &[f64],
    w_den: &[f64],
    p: usize,
    eta: f64,
    is_paper_eq5: bool,
    pp: &PriorParams<'_>,
    a_buf: &mut [f64],
) -> f64 {
    let n_v = p * (p - 1) / 2;
    if p == 0
        || p > MAX_DIM
        || theta.len() != 2 * p + n_v
        || env_occ.len() < n_occ * p
        || m_den.len() < n_den * p
        || w_occ.len() < n_occ
        || w_den.len() < n_den
        || a_buf.len() < n_den
        || n_den == 0
    {
        return OPTIM_PENALTY;
    }

    let mut mu = [0.0f64; MAX_DIM];
    let mut sigma = [0.0f64; MAX_DIM];
    let mut l_corr = [0.0f64; MAX_DIM * MAX_DIM];
    let mut l_cov = [0.0f64; MAX_DIM * MAX_DIM];
    if !build_l_cov(theta, p, eta, &mut mu, &mut sigma, &mut l_corr, &mut l_cov) {
        return OPTIM_PENALTY;
    }

    let mut diff = [0.0f64; MAX_DIM];
    let mut y = [0.0f64; MAX_DIM];
    let mut sum_q1 = 0.0;
    let mut sum_log_w_occ = 0.0;
    for i in 0..n_occ {
        let row = &env_occ[i * p..(i + 1) * p];
        for k in 0..p {
            diff[k] = row[k] - mu[k];
        }
        solve_lower_vec(&l_cov, p, &diff, &mut y);
        for &yk in &y[..p] {
            sum_q1 += yk * yk;
        }
        sum_log_w_occ += m_log(m_max(w_occ[i], MIN_KDE_WEIGHT));
    }

    let mut max_a = f64::NEG_INFINITY;
    for j in 0..n_den {
        let row = &m_den[j * p..(j + 1) * p];
        for k in 0..p {
            diff[k] = row[k] - mu[k];
        }
        solve_lower_vec(&l_cov, p, &diff, &mut y);
        let mut q2 = 0.0;
        for &yk in &y[..p] {
            q2 += yk * yk;
        }
        let log_wd = m_log(m_max(w_den[j], MIN_KDE_WEIGHT));
        let aj = if is_paper_eq5 {
            log_wd - 0.5 * q2
        } else {
            -0.5 * q2 - log_wd
        };
        a_buf[j] = aj;
        if aj > max_a {
            max_a = aj;
        }
    }

    let mut sum_exp = 0.0;
    for &aj in &a_buf[..n_den] {
        sum_exp += m_exp(aj - max_a);
    }
    let log_sum_exp = max_a + m_log(sum_exp);
    let penalty = if is_paper_eq5 {
        prior_penalty_value(theta, p, n_v, false, pp)
    } else {
        0.0
    };
    let w_occ_term = if is_paper_eq5 {
        -sum_log_w_occ
    } else {
        sum_log_w_occ
    };

    let neg_log = 0.5 * sum_q1 + w_occ_term + (n_occ as f64) * log_sum_exp + penalty;
    if neg_log.is_finite() {
        neg_log
    } else {
        OPTIM_PENALTY
    }
}

#[allow(clippy::too_many_arguments)]
pub fn loglik_weighted_family_grad(
    theta: &[f64],
    env_occ: &[f64],
    n_occ: usize,
    m_den: &[f64],
    n_den: usize,
    w_occ: &[f64],
    w_den: &[f64],
    p: usize,
    eta: f64,
    is_paper_eq5: bool,
    pp: &PriorParams<'_>,
    gradstep_rel: f64,
    gradstep_abs: f64,
    a_buf: &mut [f64],
    g_out: &mut [f64],
) -> f64 {
    let n_v = p * (p - 1) / 2;
    let n_theta = 2 * p + n_v;
    if p == 0
        || p > MAX_DIM
        || theta.len() != n_theta
        || g_out.len() < n_theta
        || env_occ.len() < n_occ * p
        || m_den.len() < n_den * p
        || w_occ.len() < n_occ
        || w_den.len() < n_den
        || a_buf.len() < n_den
        || n_den == 0
    {
        return OPTIM_PENALTY;
    }

    let mut mu = [0.0f64; MAX_DIM];
    let mut sigma = [0.0f64; MAX_DIM];
    let mut l_corr = [0.0f64; MAX_DIM * MAX_DIM];
    let mut l_cov = [0.0f64; MAX_DIM * MAX_DIM];
    if !build_l_cov(theta, p, eta, &mut mu, &mut sigma, &mut l_corr, &mut l_cov) {
        for g in g_out[..n_theta].iter_mut() {
            *g = 0.0;
        }
        return OPTIM_PENALTY;
    }

    let mut u = [0.0f64; MAX_DIM];
    let mut y = [0.0f64; MAX_DIM];
    let mut v = [0.0f64; MAX_DIM];

    let mut sum_q1 = 0.0;
    let mut sum_log_w_occ = 0.0;
    let mut sum_d_occ = [0.0f64; MAX_DIM];
    let mut term_pres = [0.0f64; MAX_DIM];

    for i in 0..n_occ {
        let row = &env_occ[i * p..(i + 1) * p];
        for k in 0..p {
            let dk = row[k] - mu[k];
            sum_d_occ[k] += dk;
            u[k] = dk / sigma[k];
        }
        solve_lower_vec(&l_corr, p, &u, &mut y);
        solve_upper_t_vec(&l_corr, p, &y, &mut v);
        for k in 0..p {
            sum_q1 += y[k] * y[k];
            term_pres[k] += u[k] * v[k];
        }
        sum_log_w_occ += m_log(m_max(w_occ[i], MIN_KDE_WEIGHT));
    }

    let mut max_a = f64::NEG_INFINITY;
    for j in 0..n_den {
        let row = &m_den[j * p..(j + 1) * p];
        for k in 0..p {
            u[k] = (row[k] - mu[k]) / sigma[k];
        }
        solve_lower_vec(&l_corr, p, &u, &mut y);
        let mut q2 = 0.0;
        for &yk in &y[..p] {
            q2 += yk * yk;
        }
        let log_wd = m_log(m_max(w_den[j], MIN_KDE_WEIGHT));
        let aj = if is_paper_eq5 {
            log_wd - 0.5 * q2
        } else {
            -0.5 * q2 - log_wd
        };
        a_buf[j] = aj;
        if aj > max_a {
            max_a = aj;
        }
    }

    let mut sum_exp = 0.0;
    for &aj in &a_buf[..n_den] {
        sum_exp += m_exp(aj - max_a);
    }
    let log_sum_exp = max_a + m_log(sum_exp);
    let penalty = if is_paper_eq5 {
        prior_penalty_value(theta, p, n_v, false, pp)
    } else {
        0.0
    };
    let w_occ_term = if is_paper_eq5 {
        -sum_log_w_occ
    } else {
        sum_log_w_occ
    };
    let f = 0.5 * sum_q1 + w_occ_term + (n_occ as f64) * log_sum_exp + penalty;
    if !f.is_finite() {
        for g in g_out[..n_theta].iter_mut() {
            *g = 0.0;
        }
        return OPTIM_PENALTY;
    }

    // Second pass over M_den to accumulate weighted means and U*V
    let mut m_pi = [0.0f64; MAX_DIM];
    let mut term_den = [0.0f64; MAX_DIM];
    for j in 0..n_den {
        let pi_j = m_exp(a_buf[j] - max_a) / sum_exp;
        let row = &m_den[j * p..(j + 1) * p];
        for k in 0..p {
            m_pi[k] += row[k] * pi_j;
            u[k] = (row[k] - mu[k]) / sigma[k];
        }
        solve_lower_vec(&l_corr, p, &u, &mut y);
        solve_upper_t_vec(&l_corr, p, &y, &mut v);
        for k in 0..p {
            term_den[k] += pi_j * u[k] * v[k];
        }
    }

    let n_occ_f = n_occ as f64;
    let mut rhs = [0.0f64; MAX_DIM];
    for k in 0..p {
        rhs[k] = -sum_d_occ[k] + n_occ_f * (m_pi[k] - mu[k]);
    }
    solve_lower_vec(&l_cov, p, &rhs, &mut y);
    solve_upper_t_vec(&l_cov, p, &y, &mut v);
    for k in 0..p {
        g_out[k] = v[k];
        g_out[p + k] = -term_pres[k] + n_occ_f * term_den[k];
    }

    let mut theta_pert = [0.0f64; MAX_THETA];
    theta_pert[..n_theta].copy_from_slice(theta);
    for k in 0..n_v {
        let idx = 2 * p + k;
        let xk = theta_pert[idx];
        let dx = m_abs(xk) * gradstep_rel + gradstep_abs;

        theta_pert[idx] = xk + dx;
        let f_plus = loglik_weighted_family(
            &theta_pert[..n_theta],
            env_occ,
            n_occ,
            m_den,
            n_den,
            w_occ,
            w_den,
            p,
            eta,
            is_paper_eq5,
            pp,
            a_buf,
        );

        theta_pert[idx] = xk - dx;
        let f_minus = loglik_weighted_family(
            &theta_pert[..n_theta],
            env_occ,
            n_occ,
            m_den,
            n_den,
            w_occ,
            w_den,
            p,
            eta,
            is_paper_eq5,
            pp,
            a_buf,
        );

        theta_pert[idx] = xk;
        g_out[idx] = (f_plus - f_minus) / (2.0 * dx);
    }

    if is_paper_eq5 {
        prior_penalty_grad_add(theta, p, n_v, false, pp, g_out);
    }

    for g in g_out[..n_theta].iter_mut() {
        if !g.is_finite() {
            *g = 0.0;
        }
    }
    f
}
