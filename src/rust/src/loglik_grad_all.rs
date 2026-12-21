//! Unified 1-pass exact analytic gradients for all 10 niche likelihood families.

use crate::cvine::{
    build_l_cov, compute_v_grad_from_sufficient, solve_lower_vec, solve_upper_t_vec, MAX_DIM,
};
use crate::loglik::{
    prior_penalty_grad_add_for_kind, prior_penalty_value_for_kind, PriorParams, MIN_KDE_WEIGHT,
    OPTIM_PENALTY,
};
use crate::loglik_gen::{grad_power_exp_skew_family, grad_shifted_ncst_family};
use crate::math::{log_pnorm_and_ratio, m_digamma, m_exp, m_lgamma, m_log, m_max};
use crate::quadrature::{log_ncst_saddlepoint_and_grads, log_skew_t_exact_and_grads};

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

/// Evaluate NLL and exact 1-pass analytic gradient for `lik_kind in 0..=13`.
#[allow(clippy::too_many_arguments)]
pub fn eval_loglik_and_grad_analytic(
    lik_kind: i32,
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
    g_out: &mut [f64],
) -> f64 {
    if matches!(lik_kind, 10 | 11) {
        return grad_power_exp_skew_family(
            theta,
            env_occ,
            n_occ,
            m_den,
            n_den,
            w_occ,
            w_den,
            p,
            eta,
            lik_kind == 11,
            pp,
            a_buf,
            g_out,
        );
    }
    if matches!(lik_kind, 12 | 13) {
        return grad_shifted_ncst_family(
            theta,
            env_occ,
            n_occ,
            m_den,
            n_den,
            w_occ,
            w_den,
            p,
            eta,
            lik_kind == 13,
            pp,
            a_buf,
            g_out,
        );
    }
    let n_v = p * (p - 1) / 2;
    let is_skew = matches!(lik_kind, 4..=9);
    let is_st_or_ncst = matches!(lik_kind, 6..=9);
    let is_ncst = matches!(lik_kind, 8 | 9);
    let has_den = matches!(lik_kind, 0 | 1 | 3 | 5 | 7 | 9);
    let has_weights = matches!(lik_kind, 1 | 3 | 5 | 7 | 9);
    let is_po = !has_den;
    let has_prior = matches!(lik_kind, 3..=9);
    let n_theta = 2 * p + n_v + if is_skew { p } else { 0 } + if is_st_or_ncst { 1 } else { 0 };

    if p == 0
        || p > MAX_DIM
        || theta.len() != n_theta
        || g_out.len() < n_theta
        || env_occ.len() < n_occ * p
        || (has_den && (n_den == 0 || m_den.len() < n_den * p || a_buf.len() < n_den))
        || (has_weights && (w_occ.len() < n_occ || w_den.len() < n_den))
    {
        let g_len = g_out.len().min(n_theta);
        zero_grad(&mut g_out[..g_len]);
        return OPTIM_PENALTY;
    }

    if is_ncst {
        return eval_ncst_analytic(
            lik_kind == 9,
            theta,
            env_occ,
            n_occ,
            m_den,
            n_den,
            w_occ,
            w_den,
            p,
            eta,
            pp,
            a_buf,
            g_out,
        );
    }

    let (mut mu, mut sigma) = ([0.0; MAX_DIM], [0.0; MAX_DIM]);
    let (mut l_corr, mut l_cov) = ([0.0; MAX_DIM * MAX_DIM], [0.0; MAX_DIM * MAX_DIM]);
    if !build_l_cov(theta, p, eta, &mut mu, &mut sigma, &mut l_corr, &mut l_cov) {
        zero_grad(&mut g_out[..n_theta]);
        return OPTIM_PENALTY;
    }

    let alpha = if is_skew {
        &theta[2 * p + n_v..3 * p + n_v]
    } else {
        &[][..]
    };
    let r = if is_st_or_ncst {
        m_exp(theta[3 * p + n_v])
    } else {
        0.0
    };
    if is_st_or_ncst && (!r.is_finite() || r <= 0.0) {
        zero_grad(&mut g_out[..n_theta]);
        return OPTIM_PENALTY;
    }

    let mut u = [0.0; MAX_DIM];
    let mut y = [0.0; MAX_DIM];
    let mut v_vec = [0.0; MAX_DIM];
    let mut s_u = [0.0; MAX_DIM * MAX_DIM];

    zero_grad(&mut g_out[..n_theta]);
    let mut occ_val = 0.0;
    let mut sum_log_w_occ = 0.0;

    for i in 0..n_occ {
        let row = &env_occ[i * p..(i + 1) * p];
        let mut z_i = 0.0;
        for k in 0..p {
            let uk = (row[k] - mu[k]) / sigma[k];
            u[k] = uk;
            if is_skew {
                z_i += alpha[k] * uk;
            }
        }
        solve_lower_vec(&l_corr, p, &u, &mut y);
        solve_upper_t_vec(&l_corr, p, &y, &mut v_vec);
        let mut q_i = 0.0;
        for &yk in &y[..p] {
            q_i += yk * yk;
        }

        let (c_q, c_z) = if is_st_or_ncst {
            let (log_i, d_dq, d_dz, d_dr) = log_skew_t_exact_and_grads(q_i, z_i, r, p);
            let half_kpr = 0.5 * ((p as f64) + r);
            let log_a = m_log(1.0 + q_i / r);
            occ_val += half_kpr * log_a - log_i;
            g_out[3 * p + n_v] += r * (0.5 * log_a - half_kpr * q_i / (r * (r + q_i)) - d_dr);
            (half_kpr / (r + q_i) - d_dq, -d_dz)
        } else if is_skew {
            let (lp, ratio) = log_pnorm_and_ratio(z_i);
            occ_val += 0.5 * q_i - lp;
            (0.5, -ratio)
        } else {
            occ_val += 0.5 * q_i;
            (0.5, 0.0)
        };

        add_outer(&mut s_u, p, 2.0 * c_q, &u);
        for k in 0..p {
            let ak = if is_skew { alpha[k] } else { 0.0 };
            let d_dk = (2.0 * c_q * v_vec[k] + c_z * ak) / sigma[k];
            g_out[k] -= d_dk;
            g_out[p + k] -= (2.0 * c_q * v_vec[k] + c_z * ak) * u[k];
            if is_skew {
                g_out[2 * p + n_v + k] += c_z * u[k];
            }
        }
        if has_weights {
            sum_log_w_occ += m_log(m_max(w_occ[i], MIN_KDE_WEIGHT));
        }
    }

    let mut den_val = 0.0;
    if has_den {
        let mut max_a = f64::NEG_INFINITY;
        for j in 0..n_den {
            let row = &m_den[j * p..(j + 1) * p];
            let mut z_j = 0.0;
            for k in 0..p {
                let uk = (row[k] - mu[k]) / sigma[k];
                u[k] = uk;
                if is_skew {
                    z_j += alpha[k] * uk;
                }
            }
            solve_lower_vec(&l_corr, p, &u, &mut y);
            let mut q_j = 0.0;
            for &yk in &y[..p] {
                q_j += yk * yk;
            }

            let log_w = if lik_kind == 0 {
                0.0
            } else {
                let lw = m_log(m_max(w_den[j], MIN_KDE_WEIGHT));
                if lik_kind == 1 {
                    -lw
                } else {
                    lw
                }
            };
            let kernel_j = if is_st_or_ncst {
                let (log_i, _, _, _) = log_skew_t_exact_and_grads(q_j, z_j, r, p);
                -0.5 * ((p as f64) + r) * m_log(1.0 + q_j / r) + log_i
            } else if is_skew {
                -0.5 * q_j + log_pnorm_and_ratio(z_j).0
            } else {
                -0.5 * q_j
            };
            let aj = log_w + kernel_j;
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
        let n_occ_f = n_occ as f64;
        den_val = n_occ_f * log_sum_exp;

        for j in 0..n_den {
            let pi_j = m_exp(a_buf[j] - max_a) / sum_exp;
            let row = &m_den[j * p..(j + 1) * p];
            let mut z_j = 0.0;
            for k in 0..p {
                let uk = (row[k] - mu[k]) / sigma[k];
                u[k] = uk;
                if is_skew {
                    z_j += alpha[k] * uk;
                }
            }
            solve_lower_vec(&l_corr, p, &u, &mut y);
            solve_upper_t_vec(&l_corr, p, &y, &mut v_vec);
            let mut q_j = 0.0;
            for &yk in &y[..p] {
                q_j += yk * yk;
            }

            let (c_q, c_z) = if is_st_or_ncst {
                let (_, d_dq, d_dz, d_dr) = log_skew_t_exact_and_grads(q_j, z_j, r, p);
                let half_kpr = 0.5 * ((p as f64) + r);
                let log_a = m_log(1.0 + q_j / r);
                g_out[3 * p + n_v] +=
                    n_occ_f * pi_j * r * (-0.5 * log_a + half_kpr * q_j / (r * (r + q_j)) + d_dr);
                (-half_kpr / (r + q_j) + d_dq, d_dz)
            } else if is_skew {
                let (_, ratio) = log_pnorm_and_ratio(z_j);
                (-0.5, ratio)
            } else {
                (-0.5, 0.0)
            };

            add_outer(&mut s_u, p, 2.0 * n_occ_f * pi_j * c_q, &u);
            for k in 0..p {
                let ak = if is_skew { alpha[k] } else { 0.0 };
                let d_dk = (2.0 * c_q * v_vec[k] + c_z * ak) / sigma[k];
                g_out[k] -= n_occ_f * pi_j * d_dk;
                g_out[p + k] -= n_occ_f * pi_j * (2.0 * c_q * v_vec[k] + c_z * ak) * u[k];
                if is_skew {
                    g_out[2 * p + n_v + k] += n_occ_f * pi_j * c_z * u[k];
                }
            }
        }
    }

    let mut po_const = 0.0;
    if is_po {
        let n_f = n_occ as f64;
        let mut log_det = 0.0;
        for i in 0..p {
            log_det += m_log(l_cov[i * p + i]);
            g_out[p + i] += n_f;
        }
        log_det *= 2.0;
        po_const = 0.5 * n_f * log_det;
        if is_st_or_ncst {
            let log_r = theta[3 * p + n_v];
            po_const += 0.5 * n_f * (p as f64) * log_r + n_f * m_lgamma(0.5 * r);
            g_out[3 * p + n_v] += n_f * 0.5 * ((p as f64) + r * m_digamma(0.5 * r));
        }
    }

    let c_det = if is_po { n_occ as f64 } else { 0.0 };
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

    let w_occ_term = if lik_kind == 1 {
        sum_log_w_occ
    } else if has_weights {
        -sum_log_w_occ
    } else {
        0.0
    };
    let pen = if has_prior {
        prior_penalty_grad_add_for_kind(lik_kind, theta, p, pp, g_out);
        prior_penalty_value_for_kind(lik_kind, theta, p, pp)
    } else {
        0.0
    };
    let f = po_const + occ_val + w_occ_term + den_val + pen;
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

#[allow(clippy::too_many_arguments)]
fn eval_ncst_analytic(
    is_weighted: bool,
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
    g_out: &mut [f64],
) -> f64 {
    let n_v = p * (p - 1) / 2;
    let n_theta = 3 * p + n_v + 1;
    let log_r = theta[3 * p + n_v];
    let r = m_exp(log_r);
    if !r.is_finite() || r <= 0.0 {
        zero_grad(&mut g_out[..n_theta]);
        return OPTIM_PENALTY;
    }

    let (mut xi, mut sigma) = ([0.0; MAX_DIM], [0.0; MAX_DIM]);
    let (mut l_corr, mut l_cov) = ([0.0; MAX_DIM * MAX_DIM], [0.0; MAX_DIM * MAX_DIM]);
    if !build_l_cov(theta, p, eta, &mut xi, &mut sigma, &mut l_corr, &mut l_cov) {
        zero_grad(&mut g_out[..n_theta]);
        return OPTIM_PENALTY;
    }
    let alpha = &theta[2 * p + n_v..3 * p + n_v];

    let mut xi_t = [0.0; MAX_DIM];
    let mut y_xi = [0.0; MAX_DIM];
    let mut v_xi = [0.0; MAX_DIM];
    let mut qxi = 0.0;
    let mut zxi = 0.0;
    for k in 0..p {
        xi_t[k] = xi[k] / sigma[k];
        zxi += alpha[k] * xi_t[k];
    }
    solve_lower_vec(&l_corr, p, &xi_t, &mut y_xi);
    solve_upper_t_vec(&l_corr, p, &y_xi, &mut v_xi);
    for &yk in &y_xi[..p] {
        qxi += yk * yk;
    }

    zero_grad(&mut g_out[..n_theta]);
    let mut s_tt = [0.0; MAX_DIM * MAX_DIM];
    let mut s_txi = [0.0; MAX_DIM];
    let mut c_xixi = 0.0;

    let mut t_tilde = [0.0; MAX_DIM];
    let mut y_t = [0.0; MAX_DIM];
    let mut v_t = [0.0; MAX_DIM];

    let mut sum_log_i_occ = 0.0;
    let mut sum_log_w_occ = 0.0;

    for i in 0..n_occ {
        let row = &env_occ[i * p..(i + 1) * p];
        let mut zt = 0.0;
        for k in 0..p {
            t_tilde[k] = row[k] / sigma[k];
            zt += alpha[k] * t_tilde[k];
        }
        solve_lower_vec(&l_corr, p, &t_tilde, &mut y_t);
        solve_upper_t_vec(&l_corr, p, &y_t, &mut v_t);
        let (mut qt, mut cross) = (0.0, 0.0);
        for k in 0..p {
            qt += y_t[k] * y_t[k];
            cross += y_t[k] * y_xi[k];
        }
        let (log_i, d_qt, d_cr, d_qxi, d_zt, d_zxi, d_r) =
            log_ncst_saddlepoint_and_grads(qt, cross, qxi, zt, zxi, r, p, true);
        sum_log_i_occ += log_i;
        if is_weighted {
            sum_log_w_occ += m_log(m_max(w_occ[i], MIN_KDE_WEIGHT));
        }

        // Accumulate NLL = -sum_log_i_occ gradients (sign = -1)
        add_outer(&mut s_tt, p, -2.0 * d_qt, &t_tilde);
        for k in 0..p {
            s_txi[k] -= d_cr * t_tilde[k];
        }
        c_xixi += -2.0 * d_qxi;

        for k in 0..p {
            let d_xi_s = (d_cr * v_t[k] + 2.0 * d_qxi * v_xi[k] + d_zxi * alpha[k]) / sigma[k];
            g_out[k] -= d_xi_s;
            let d_sig_k = -2.0 * d_qt * t_tilde[k] * v_t[k]
                - d_cr * (t_tilde[k] * v_xi[k] + xi_t[k] * v_t[k])
                - 2.0 * d_qxi * xi_t[k] * v_xi[k]
                - (d_zt * t_tilde[k] + d_zxi * xi_t[k]) * alpha[k];
            g_out[p + k] -= d_sig_k;
            g_out[2 * p + n_v + k] -= d_zt * t_tilde[k] + d_zxi * xi_t[k];
        }
        g_out[3 * p + n_v] -= r * d_r;
    }

    let mut den_val = 0.0;
    if is_weighted {
        let mut max_a = f64::NEG_INFINITY;
        for j in 0..n_den {
            let row = &m_den[j * p..(j + 1) * p];
            let mut zt = 0.0;
            for k in 0..p {
                t_tilde[k] = row[k] / sigma[k];
                zt += alpha[k] * t_tilde[k];
            }
            solve_lower_vec(&l_corr, p, &t_tilde, &mut y_t);
            let (mut qt, mut cross) = (0.0, 0.0);
            for k in 0..p {
                qt += y_t[k] * y_t[k];
                cross += y_t[k] * y_xi[k];
            }
            let (log_i, _, _, _, _, _, _) =
                log_ncst_saddlepoint_and_grads(qt, cross, qxi, zt, zxi, r, p, false);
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
            let row = &m_den[j * p..(j + 1) * p];
            let mut zt = 0.0;
            for k in 0..p {
                t_tilde[k] = row[k] / sigma[k];
                zt += alpha[k] * t_tilde[k];
            }
            solve_lower_vec(&l_corr, p, &t_tilde, &mut y_t);
            solve_upper_t_vec(&l_corr, p, &y_t, &mut v_t);
            let (mut qt, mut cross) = (0.0, 0.0);
            for k in 0..p {
                qt += y_t[k] * y_t[k];
                cross += y_t[k] * y_xi[k];
            }
            let (_, d_qt, d_cr, d_qxi, d_zt, d_zxi, d_r) =
                log_ncst_saddlepoint_and_grads(qt, cross, qxi, zt, zxi, r, p, true);
            let wj = n_occ_f * pi_j;

            add_outer(&mut s_tt, p, 2.0 * wj * d_qt, &t_tilde);
            for k in 0..p {
                s_txi[k] += wj * d_cr * t_tilde[k];
            }
            c_xixi += wj * (2.0 * d_qxi);

            for k in 0..p {
                let d_xi_s = (d_cr * v_t[k] + 2.0 * d_qxi * v_xi[k] + d_zxi * alpha[k]) / sigma[k];
                g_out[k] += wj * d_xi_s;
                let d_sig_k = -2.0 * d_qt * t_tilde[k] * v_t[k]
                    - d_cr * (t_tilde[k] * v_xi[k] + xi_t[k] * v_t[k])
                    - 2.0 * d_qxi * xi_t[k] * v_xi[k]
                    - (d_zt * t_tilde[k] + d_zxi * xi_t[k]) * alpha[k];
                g_out[p + k] += wj * d_sig_k;
                g_out[2 * p + n_v + k] += wj * (d_zt * t_tilde[k] + d_zxi * xi_t[k]);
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

    // S_NCST = S_tt + (s_txi * xi_t^T + xi_t * s_txi^T) + c_xixi * xi_t * xi_t^T
    let mut s_ncst = [0.0; MAX_DIM * MAX_DIM];
    for r_i in 0..p {
        for c_i in 0..p {
            s_ncst[r_i * p + c_i] = s_tt[r_i * p + c_i]
                + (s_txi[r_i] * xi_t[c_i] + xi_t[r_i] * s_txi[c_i])
                + c_xixi * xi_t[r_i] * xi_t[c_i];
        }
    }

    let c_det = if is_weighted { 0.0 } else { n_occ as f64 };
    if n_v > 0
        && !compute_v_grad_from_sufficient(
            &l_corr,
            &s_ncst,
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

    let lik_kind_ncst = if is_weighted { 9 } else { 8 };
    prior_penalty_grad_add_for_kind(lik_kind_ncst, theta, p, pp, g_out);
    let pen = prior_penalty_value_for_kind(lik_kind_ncst, theta, p, pp);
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
