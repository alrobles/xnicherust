//! Unweighted Gaussian, Skew-Normal, Skew-t, and NCST niche log-likelihood kernels.

use crate::cvine::{build_l_cov, solve_lower_vec, MAX_DIM};
use crate::loglik::{prior_penalty_value, PriorParams, MIN_KDE_WEIGHT, OPTIM_PENALTY};
use crate::math::{log_pnorm, m_exp, m_lgamma, m_log, m_max, m_sqrt};

const GLQ: usize = 32;

#[allow(clippy::excessive_precision)]
const GL_NODES_32: [f64; GLQ] = [
    4.448936583326738858e-02,
    2.345261095196182477e-01,
    5.768846293018863314e-01,
    1.072448753817818012e+00,
    1.722408776444645628e+00,
    2.528336706425794222e+00,
    3.492213273021993913e+00,
    4.616456769749767375e+00,
    5.903958504174243949e+00,
    7.358126733186240997e+00,
    8.982940924212597267e+00,
    1.078301863253997084e+01,
    1.276369798674272538e+01,
    1.493113975552255823e+01,
    1.729245433671531629e+01,
    1.985586094033605420e+01,
    2.263088901319677504e+01,
    2.562863602245924710e+01,
    2.886210181632347371e+01,
    3.234662915396473437e+01,
    3.610049480575197123e+01,
    4.014571977153944005e+01,
    4.450920799575494158e+01,
    4.922439498730864216e+01,
    5.433372133339690890e+01,
    5.989250916213401865e+01,
    6.597537728793504641e+01,
    7.268762809066271302e+01,
    8.018744697791352394e+01,
    8.873534041789240234e+01,
    9.882954286828397983e+01,
    1.117513980979376953e+02,
];

#[allow(clippy::excessive_precision)]
const GL_WEIGHTS_32: [f64; GLQ] = [
    1.092183419524251492e-01,
    2.104431079387923953e-01,
    2.352132296698429825e-01,
    1.959033359728735435e-01,
    1.299837862860684090e-01,
    7.057862386571556179e-02,
    3.176091250917396913e-02,
    1.191821483483820367e-02,
    3.738816294611417134e-03,
    9.808033066149245659e-04,
    2.148649188013577994e-04,
    3.920341967987801200e-05,
    5.934541612868447911e-06,
    7.416404578667340129e-07,
    7.604567879120552326e-08,
    6.350602226625617791e-09,
    4.281382971040738227e-10,
    2.305899491891237043e-11,
    9.799379288726772448e-13,
    3.237801657729156650e-14,
    8.171823443420548711e-16,
    1.542133833393811132e-17,
    2.119792290163546927e-19,
    2.054429673788003569e-21,
    1.346982586637361709e-23,
    5.661294130397462134e-26,
    1.418560545462968432e-28,
    1.913375494453994255e-31,
    1.192248760098201249e-34,
    2.671511219239662518e-38,
    1.338616942106424308e-42,
    4.510536193898778441e-48,
];

#[inline]
pub const fn expected_theta_len(lik_kind: i32, p: usize) -> Option<usize> {
    let n_v = p * (p - 1) / 2;
    match lik_kind {
        0..=3 => Some(2 * p + n_v),
        4 | 5 => Some(3 * p + n_v),
        6..=9 => Some(3 * p + n_v + 1),
        _ => None,
    }
}

#[inline]
fn log_sum_exp(buf: &[f64]) -> f64 {
    let mut max_v = f64::NEG_INFINITY;
    for &x in buf {
        if x > max_v {
            max_v = x;
        }
    }
    if !max_v.is_finite() {
        return f64::NEG_INFINITY;
    }
    let mut sum_exp = 0.0;
    for &x in buf {
        sum_exp += m_exp(x - max_v);
    }
    max_v + m_log(sum_exp)
}

#[inline]
fn finish_nll(val: f64) -> f64 {
    if val.is_finite() {
        val
    } else {
        OPTIM_PENALTY
    }
}

pub fn log_skew_t_integral(q: f64, z: f64, r: f64, p: usize) -> f64 {
    crate::quadrature::log_skew_t_exact_and_grads(q, z, r, p).0
}

pub fn log_ncst_integral(
    qt: f64,
    cross: f64,
    qxi: f64,
    zt: f64,
    zxi: f64,
    r: f64,
    p: usize,
) -> f64 {
    crate::quadrature::log_ncst_saddlepoint_and_grads(qt, cross, qxi, zt, zxi, r, p, false).0
}

pub fn log_skew_t_integral_gl32(q: f64, z: f64, r: f64, p: usize) -> f64 {
    let a_val = 1.0 + q / r;
    let a_exp = 0.5 * (p as f64 + r) - 1.0;
    let inv_ar = 1.0 / (a_val * r);
    let mut terms = [f64::NEG_INFINITY; GLQ];
    for idx in 0..GLQ {
        let u = GL_NODES_32[idx];
        let w_q = GL_WEIGHTS_32[idx];
        if w_q > 0.0 {
            let arg = z * m_sqrt(2.0 * u * inv_ar);
            terms[idx] = m_log(w_q) + a_exp * m_log(u) + log_pnorm(arg);
        }
    }
    log_sum_exp(&terms)
}

pub fn log_ncst_integral_gl32(
    qt: f64,
    cross: f64,
    qxi: f64,
    zt: f64,
    zxi: f64,
    r: f64,
    p: usize,
) -> f64 {
    let a_exp = 0.5 * (p as f64 + r) - 1.0;
    let mut terms = [f64::NEG_INFINITY; GLQ];
    for idx in 0..GLQ {
        let u = GL_NODES_32[idx];
        let w_q = GL_WEIGHTS_32[idx];
        if w_q > 0.0 {
            let s_q = m_sqrt(2.0 * u / r);
            let q_iq = s_q * s_q * qt - 2.0 * s_q * cross + qxi;
            let z_iq = s_q * zt - zxi;
            terms[idx] = m_log(w_q) + a_exp * m_log(u) - 0.5 * q_iq + log_pnorm(z_iq);
        }
    }
    log_sum_exp(&terms)
}

#[allow(clippy::too_many_arguments)]
pub fn loglik_unweighted(
    theta: &[f64],
    env_occ: &[f64],
    n_occ: usize,
    m_den: &[f64],
    n_den: usize,
    p: usize,
    eta: f64,
    a_buf: &mut [f64],
) -> f64 {
    let n_v = p * (p - 1) / 2;
    if p == 0
        || p > MAX_DIM
        || theta.len() != 2 * p + n_v
        || env_occ.len() < n_occ * p
        || m_den.len() < n_den * p
        || a_buf.len() < n_den
        || n_den == 0
    {
        return OPTIM_PENALTY;
    }
    let (mut mu, mut sigma) = ([0.0; MAX_DIM], [0.0; MAX_DIM]);
    let (mut l_corr, mut l_cov) = ([0.0; MAX_DIM * MAX_DIM], [0.0; MAX_DIM * MAX_DIM]);
    if !build_l_cov(theta, p, eta, &mut mu, &mut sigma, &mut l_corr, &mut l_cov) {
        return OPTIM_PENALTY;
    }
    let (mut diff, mut y) = ([0.0; MAX_DIM], [0.0; MAX_DIM]);
    let mut sum_q1 = 0.0;
    for i in 0..n_occ {
        let row = &env_occ[i * p..(i + 1) * p];
        for k in 0..p {
            diff[k] = row[k] - mu[k];
        }
        solve_lower_vec(&l_cov, p, &diff, &mut y);
        for &yk in &y[..p] {
            sum_q1 += yk * yk;
        }
    }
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
        a_buf[j] = -0.5 * q2;
    }
    finish_nll(0.5 * sum_q1 + (n_occ as f64) * log_sum_exp(&a_buf[..n_den]))
}

pub fn loglik_skew_normal(
    theta: &[f64],
    env_occ: &[f64],
    n_occ: usize,
    p: usize,
    eta: f64,
    pp: &PriorParams<'_>,
) -> f64 {
    let n_v = p * (p - 1) / 2;
    if p == 0 || p > MAX_DIM || theta.len() != 3 * p + n_v || env_occ.len() < n_occ * p {
        return OPTIM_PENALTY;
    }
    let (mut mu, mut sigma) = ([0.0; MAX_DIM], [0.0; MAX_DIM]);
    let (mut l_corr, mut l_cov) = ([0.0; MAX_DIM * MAX_DIM], [0.0; MAX_DIM * MAX_DIM]);
    if !build_l_cov(theta, p, eta, &mut mu, &mut sigma, &mut l_corr, &mut l_cov) {
        return OPTIM_PENALTY;
    }
    let alpha = &theta[2 * p + n_v..3 * p + n_v];
    let (mut diff, mut y) = ([0.0; MAX_DIM], [0.0; MAX_DIM]);
    let mut sum_q = 0.0;
    let mut sum_log_phi = 0.0;
    for i in 0..n_occ {
        let row = &env_occ[i * p..(i + 1) * p];
        let mut z_i = 0.0;
        for k in 0..p {
            let dk = row[k] - mu[k];
            diff[k] = dk;
            z_i += (alpha[k] / sigma[k]) * dk;
        }
        solve_lower_vec(&l_cov, p, &diff, &mut y);
        for &yk in &y[..p] {
            sum_q += yk * yk;
        }
        sum_log_phi += log_pnorm(z_i);
    }
    let mut log_det = 0.0;
    for i in 0..p {
        log_det += m_log(l_cov[i * p + i]);
    }
    log_det *= 2.0;
    let pen = prior_penalty_value(theta, p, n_v, true, pp);
    finish_nll(0.5 * (n_occ as f64) * log_det + 0.5 * sum_q - sum_log_phi + pen)
}

#[allow(clippy::too_many_arguments)]
pub fn loglik_skew_normal_weighted(
    theta: &[f64],
    env_occ: &[f64],
    n_occ: usize,
    m_den: &[f64],
    n_den: usize,
    w_occ: &[f64],
    w_den: &[f64],
    p: usize,
    eta: f64,
    pp: &PriorParams<'_>,
    a_buf: &mut [f64],
) -> f64 {
    let n_v = p * (p - 1) / 2;
    if p == 0
        || p > MAX_DIM
        || theta.len() != 3 * p + n_v
        || env_occ.len() < n_occ * p
        || m_den.len() < n_den * p
        || w_occ.len() < n_occ
        || w_den.len() < n_den
        || a_buf.len() < n_den
        || n_den == 0
    {
        return OPTIM_PENALTY;
    }
    let (mut mu, mut sigma) = ([0.0; MAX_DIM], [0.0; MAX_DIM]);
    let (mut l_corr, mut l_cov) = ([0.0; MAX_DIM * MAX_DIM], [0.0; MAX_DIM * MAX_DIM]);
    if !build_l_cov(theta, p, eta, &mut mu, &mut sigma, &mut l_corr, &mut l_cov) {
        return OPTIM_PENALTY;
    }
    let alpha = &theta[2 * p + n_v..3 * p + n_v];
    let (mut diff, mut y) = ([0.0; MAX_DIM], [0.0; MAX_DIM]);
    let mut sum_q1 = 0.0;
    let mut sum_log_phi_occ = 0.0;
    let mut sum_log_w_occ = 0.0;
    for i in 0..n_occ {
        let row = &env_occ[i * p..(i + 1) * p];
        let mut z_i = 0.0;
        for k in 0..p {
            let dk = row[k] - mu[k];
            diff[k] = dk;
            z_i += (alpha[k] / sigma[k]) * dk;
        }
        solve_lower_vec(&l_cov, p, &diff, &mut y);
        for &yk in &y[..p] {
            sum_q1 += yk * yk;
        }
        sum_log_phi_occ += log_pnorm(z_i);
        sum_log_w_occ += m_log(m_max(w_occ[i], MIN_KDE_WEIGHT));
    }
    for j in 0..n_den {
        let row = &m_den[j * p..(j + 1) * p];
        let mut z_j = 0.0;
        for k in 0..p {
            let dk = row[k] - mu[k];
            diff[k] = dk;
            z_j += (alpha[k] / sigma[k]) * dk;
        }
        solve_lower_vec(&l_cov, p, &diff, &mut y);
        let mut q2 = 0.0;
        for &yk in &y[..p] {
            q2 += yk * yk;
        }
        let log_wd = m_log(m_max(w_den[j], MIN_KDE_WEIGHT));
        a_buf[j] = log_wd + log_pnorm(z_j) - 0.5 * q2;
    }
    let pen = prior_penalty_value(theta, p, n_v, true, pp);
    finish_nll(
        0.5 * sum_q1 - sum_log_phi_occ - sum_log_w_occ
            + (n_occ as f64) * log_sum_exp(&a_buf[..n_den])
            + pen,
    )
}

pub fn loglik_skew_t(
    theta: &[f64],
    env_occ: &[f64],
    n_occ: usize,
    p: usize,
    eta: f64,
    pp: &PriorParams<'_>,
) -> f64 {
    let n_v = p * (p - 1) / 2;
    if p == 0 || p > MAX_DIM || theta.len() != 3 * p + n_v + 1 || env_occ.len() < n_occ * p {
        return OPTIM_PENALTY;
    }
    let log_r = theta[3 * p + n_v];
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
    let half_kpr = 0.5 * (p as f64 + r);
    let (mut diff, mut y) = ([0.0; MAX_DIM], [0.0; MAX_DIM]);
    let mut sum_log_a = 0.0;
    let mut sum_log_i = 0.0;
    for i in 0..n_occ {
        let row = &env_occ[i * p..(i + 1) * p];
        let mut z_i = 0.0;
        for k in 0..p {
            let dk = row[k] - mu[k];
            diff[k] = dk;
            z_i += (alpha[k] / sigma[k]) * dk;
        }
        solve_lower_vec(&l_cov, p, &diff, &mut y);
        let mut q_i = 0.0;
        for &yk in &y[..p] {
            q_i += yk * yk;
        }
        sum_log_a += m_log(1.0 + q_i / r);
        sum_log_i += log_skew_t_integral(q_i, z_i, r, p);
    }
    let mut log_det = 0.0;
    for i in 0..p {
        log_det += m_log(l_cov[i * p + i]);
    }
    log_det *= 2.0;
    let n = n_occ as f64;
    let pen = prior_penalty_value(theta, p, n_v, true, pp);
    finish_nll(
        0.5 * n * log_det
            + 0.5 * n * (p as f64) * log_r
            + n * m_lgamma(0.5 * r)
            + half_kpr * sum_log_a
            - sum_log_i
            + pen,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn loglik_skew_t_weighted(
    theta: &[f64],
    env_occ: &[f64],
    n_occ: usize,
    m_den: &[f64],
    n_den: usize,
    w_occ: &[f64],
    w_den: &[f64],
    p: usize,
    eta: f64,
    pp: &PriorParams<'_>,
    a_buf: &mut [f64],
) -> f64 {
    let n_v = p * (p - 1) / 2;
    if p == 0
        || p > MAX_DIM
        || theta.len() != 3 * p + n_v + 1
        || env_occ.len() < n_occ * p
        || m_den.len() < n_den * p
        || w_occ.len() < n_occ
        || w_den.len() < n_den
        || a_buf.len() < n_den
        || n_den == 0
    {
        return OPTIM_PENALTY;
    }
    let log_r = theta[3 * p + n_v];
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
    let half_kpr = 0.5 * (p as f64 + r);
    let (mut diff, mut y) = ([0.0; MAX_DIM], [0.0; MAX_DIM]);
    let mut sum_log_a_occ = 0.0;
    let mut sum_log_i_occ = 0.0;
    let mut sum_log_w_occ = 0.0;
    for i in 0..n_occ {
        let row = &env_occ[i * p..(i + 1) * p];
        let mut z_i = 0.0;
        for k in 0..p {
            let dk = row[k] - mu[k];
            diff[k] = dk;
            z_i += (alpha[k] / sigma[k]) * dk;
        }
        solve_lower_vec(&l_cov, p, &diff, &mut y);
        let mut q_i = 0.0;
        for &yk in &y[..p] {
            q_i += yk * yk;
        }
        sum_log_a_occ += m_log(1.0 + q_i / r);
        sum_log_i_occ += log_skew_t_integral(q_i, z_i, r, p);
        sum_log_w_occ += m_log(m_max(w_occ[i], MIN_KDE_WEIGHT));
    }
    for j in 0..n_den {
        let row = &m_den[j * p..(j + 1) * p];
        let mut z_j = 0.0;
        for k in 0..p {
            let dk = row[k] - mu[k];
            diff[k] = dk;
            z_j += (alpha[k] / sigma[k]) * dk;
        }
        solve_lower_vec(&l_cov, p, &diff, &mut y);
        let mut q_j = 0.0;
        for &yk in &y[..p] {
            q_j += yk * yk;
        }
        let log_wd = m_log(m_max(w_den[j], MIN_KDE_WEIGHT));
        a_buf[j] = log_wd - half_kpr * m_log(1.0 + q_j / r) + log_skew_t_integral(q_j, z_j, r, p);
    }
    let pen = prior_penalty_value(theta, p, n_v, true, pp);
    finish_nll(
        half_kpr * sum_log_a_occ - sum_log_i_occ - sum_log_w_occ
            + (n_occ as f64) * log_sum_exp(&a_buf[..n_den])
            + pen,
    )
}

pub fn loglik_ncst(
    theta: &[f64],
    env_occ: &[f64],
    n_occ: usize,
    p: usize,
    eta: f64,
    pp: &PriorParams<'_>,
) -> f64 {
    let n_v = p * (p - 1) / 2;
    if p == 0 || p > MAX_DIM || theta.len() != 3 * p + n_v + 1 || env_occ.len() < n_occ * p {
        return OPTIM_PENALTY;
    }
    let log_r = theta[3 * p + n_v];
    let r = m_exp(log_r);
    if !r.is_finite() || r <= 0.0 {
        return OPTIM_PENALTY;
    }
    let (mut xi, mut sigma) = ([0.0; MAX_DIM], [0.0; MAX_DIM]);
    let (mut l_corr, mut l_cov) = ([0.0; MAX_DIM * MAX_DIM], [0.0; MAX_DIM * MAX_DIM]);
    if !build_l_cov(theta, p, eta, &mut xi, &mut sigma, &mut l_corr, &mut l_cov) {
        return OPTIM_PENALTY;
    }
    let alpha = &theta[2 * p + n_v..3 * p + n_v];
    let mut y_xi = [0.0; MAX_DIM];
    solve_lower_vec(&l_cov, p, &xi, &mut y_xi);
    let mut qxi = 0.0;
    let mut zxi = 0.0;
    let mut a_over_s = [0.0; MAX_DIM];
    for k in 0..p {
        qxi += y_xi[k] * y_xi[k];
        a_over_s[k] = alpha[k] / sigma[k];
        zxi += a_over_s[k] * xi[k];
    }
    let mut y_t = [0.0; MAX_DIM];
    let mut sum_log_i = 0.0;
    for i in 0..n_occ {
        let t_i = &env_occ[i * p..(i + 1) * p];
        solve_lower_vec(&l_cov, p, t_i, &mut y_t);
        let (mut qt, mut cross, mut zt) = (0.0, 0.0, 0.0);
        for k in 0..p {
            qt += y_t[k] * y_t[k];
            cross += y_t[k] * y_xi[k];
            zt += a_over_s[k] * t_i[k];
        }
        sum_log_i += log_ncst_integral(qt, cross, qxi, zt, zxi, r, p);
    }
    let mut log_det = 0.0;
    for i in 0..p {
        log_det += m_log(l_cov[i * p + i]);
    }
    log_det *= 2.0;
    let n = n_occ as f64;
    let pen = prior_penalty_value(theta, p, n_v, true, pp);
    finish_nll(
        0.5 * n * log_det + 0.5 * n * (p as f64) * log_r + n * m_lgamma(0.5 * r) - sum_log_i + pen,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn loglik_ncst_weighted(
    theta: &[f64],
    env_occ: &[f64],
    n_occ: usize,
    m_den: &[f64],
    n_den: usize,
    w_occ: &[f64],
    w_den: &[f64],
    p: usize,
    eta: f64,
    pp: &PriorParams<'_>,
    a_buf: &mut [f64],
) -> f64 {
    let n_v = p * (p - 1) / 2;
    if p == 0
        || p > MAX_DIM
        || theta.len() != 3 * p + n_v + 1
        || env_occ.len() < n_occ * p
        || m_den.len() < n_den * p
        || w_occ.len() < n_occ
        || w_den.len() < n_den
        || a_buf.len() < n_den
        || n_den == 0
    {
        return OPTIM_PENALTY;
    }
    let log_r = theta[3 * p + n_v];
    let r = m_exp(log_r);
    if !r.is_finite() || r <= 0.0 {
        return OPTIM_PENALTY;
    }
    let (mut xi, mut sigma) = ([0.0; MAX_DIM], [0.0; MAX_DIM]);
    let (mut l_corr, mut l_cov) = ([0.0; MAX_DIM * MAX_DIM], [0.0; MAX_DIM * MAX_DIM]);
    if !build_l_cov(theta, p, eta, &mut xi, &mut sigma, &mut l_corr, &mut l_cov) {
        return OPTIM_PENALTY;
    }
    let alpha = &theta[2 * p + n_v..3 * p + n_v];
    let mut y_xi = [0.0; MAX_DIM];
    solve_lower_vec(&l_cov, p, &xi, &mut y_xi);
    let (mut qxi, mut zxi) = (0.0, 0.0);
    let mut a_over_s = [0.0; MAX_DIM];
    for k in 0..p {
        qxi += y_xi[k] * y_xi[k];
        a_over_s[k] = alpha[k] / sigma[k];
        zxi += a_over_s[k] * xi[k];
    }
    let mut y_t = [0.0; MAX_DIM];
    let mut sum_log_i_occ = 0.0;
    let mut sum_log_w_occ = 0.0;
    for i in 0..n_occ {
        let t_i = &env_occ[i * p..(i + 1) * p];
        solve_lower_vec(&l_cov, p, t_i, &mut y_t);
        let (mut qt, mut cross, mut zt) = (0.0, 0.0, 0.0);
        for k in 0..p {
            qt += y_t[k] * y_t[k];
            cross += y_t[k] * y_xi[k];
            zt += a_over_s[k] * t_i[k];
        }
        sum_log_i_occ += log_ncst_integral(qt, cross, qxi, zt, zxi, r, p);
        sum_log_w_occ += m_log(m_max(w_occ[i], MIN_KDE_WEIGHT));
    }
    for j in 0..n_den {
        let t_j = &m_den[j * p..(j + 1) * p];
        solve_lower_vec(&l_cov, p, t_j, &mut y_t);
        let (mut qt, mut cross, mut zt) = (0.0, 0.0, 0.0);
        for k in 0..p {
            qt += y_t[k] * y_t[k];
            cross += y_t[k] * y_xi[k];
            zt += a_over_s[k] * t_j[k];
        }
        let log_wd = m_log(m_max(w_den[j], MIN_KDE_WEIGHT));
        a_buf[j] = log_wd + log_ncst_integral(qt, cross, qxi, zt, zxi, r, p);
    }
    let pen = prior_penalty_value(theta, p, n_v, true, pp);
    finish_nll(-sum_log_i_occ - sum_log_w_occ + (n_occ as f64) * log_sum_exp(&a_buf[..n_den]) + pen)
}
