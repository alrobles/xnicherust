//! LKJ C-vine correlation Cholesky factor and triangular linear algebra.

use crate::math::{m_clamp, m_exp, m_lgamma, m_log, m_max, m_sqrt, qbeta_sym};

pub const MAX_DIM: usize = 32;

/// Compute the row-major `d x d` lower-triangular Cholesky factor `L_out`
/// of a correlation matrix from unconstrained C-vine parameters `v` (length `d*(d-1)/2`).
pub fn cvine_cholesky(v: &[f64], d: usize, eta: f64, l_out: &mut [f64]) -> bool {
    if d == 0 || d > MAX_DIM || eta <= 0.0 || !eta.is_finite() {
        return false;
    }
    let m_needed = d * (d - 1) / 2;
    if v.len() != m_needed || l_out.len() < d * d {
        return false;
    }

    for entry in l_out[..d * d].iter_mut() {
        *entry = 0.0;
    }
    for i in 0..d {
        l_out[i * d + i] = 1.0;
    }
    if d == 1 {
        return true;
    }

    let eps = 1e-12;
    let eps15 = 1e-15;
    let mut p_mat = [0.0f64; MAX_DIM * MAX_DIM];

    let mut idx = 0usize;
    for k in 0..(d - 1) {
        let phi_k = eta + ((d - k - 2) as f64) / 2.0;
        for ell in (k + 1)..d {
            let u = m_clamp(1.0 / (1.0 + m_exp(-v[idx])), eps, 1.0 - eps);
            idx += 1;
            let val = 2.0 * qbeta_sym(u, phi_k) - 1.0;
            p_mat[k * d + ell] = m_clamp(val, -1.0 + eps15, 1.0 - eps15);
        }
    }

    let mut r_vec = [0.0f64; MAX_DIM];
    let mut g_vec = [0.0f64; MAX_DIM];

    for j in 1..d {
        r_vec[0] = p_mat[j];
        for i in 1..j {
            let mut rij = p_mat[i * d + j];
            let mut m = i;
            while m > 0 {
                m -= 1;
                let rim = p_mat[m * d + i];
                let rjm = p_mat[m * d + j];
                let inner = (1.0 - rim * rim) * (1.0 - rjm * rjm);
                rij = rij * m_sqrt(m_max(0.0, inner)) + rim * rjm;
            }
            r_vec[i] = rij;
        }

        for i in 0..j {
            let mut s = r_vec[i];
            for k in 0..i {
                s -= l_out[i * d + k] * g_vec[k];
            }
            let diag = l_out[i * d + i];
            g_vec[i] = if diag != 0.0 { s / diag } else { 0.0 };
        }

        let mut g_sq_sum = 0.0;
        for col in 0..j {
            l_out[j * d + col] = g_vec[col];
            g_sq_sum += g_vec[col] * g_vec[col];
        }
        let one_minus = 1.0 - g_sq_sum;
        if !one_minus.is_finite() || one_minus <= 1.0e-30 {
            return false;
        }
        l_out[j * d + j] = m_sqrt(one_minus);
    }

    true
}

/// Build `sigma`, `l_corr`, and `l_cov = diag(sigma) * l_corr` (row-major `p x p`).
pub fn build_l_cov(
    theta: &[f64],
    p: usize,
    eta: f64,
    mu_out: &mut [f64],
    sigma_out: &mut [f64],
    l_corr: &mut [f64],
    l_cov: &mut [f64],
) -> bool {
    let n_v = p * (p - 1) / 2;
    if p == 0 || p > MAX_DIM || theta.len() < 2 * p + n_v {
        return false;
    }
    for i in 0..p {
        mu_out[i] = theta[i];
        let s = m_exp(theta[p + i]);
        if !s.is_finite() || s <= 1.0e-150 {
            return false;
        }
        sigma_out[i] = s;
    }
    if !cvine_cholesky(&theta[2 * p..2 * p + n_v], p, eta, l_corr) {
        return false;
    }
    for r in 0..p {
        let s = sigma_out[r];
        for c in 0..p {
            l_cov[r * p + c] = l_corr[r * p + c] * s;
        }
        if !l_cov[r * p + r].is_finite() || l_cov[r * p + r] <= 1.0e-150 {
            return false;
        }
    }
    true
}

/// Forward substitution `L * y = b` for row-major `p x p` lower-triangular `L`.
#[inline]
pub fn solve_lower_vec(l_mat: &[f64], p: usize, b: &[f64], y: &mut [f64]) {
    for i in 0..p {
        let mut s = b[i];
        let row = i * p;
        for k in 0..i {
            s -= l_mat[row + k] * y[k];
        }
        y[i] = s / l_mat[row + i];
    }
}

/// Back substitution `L^T * v = y` for row-major `p x p` lower-triangular `L`.
#[inline]
pub fn solve_upper_t_vec(l_mat: &[f64], p: usize, y: &[f64], v: &mut [f64]) {
    let mut i = p;
    while i > 0 {
        i -= 1;
        let mut s = y[i];
        for k in (i + 1)..p {
            s -= l_mat[k * p + i] * v[k];
        }
        v[i] = s / l_mat[i * p + i];
    }
}

/// Reverse-mode AD through `cvine_cholesky`: given `l_bar` (lower triangle), compute `v_bar`.
pub fn cvine_cholesky_vjp(v: &[f64], d: usize, eta: f64, l_bar: &[f64], v_bar: &mut [f64]) -> bool {
    if d == 0 || d > MAX_DIM || eta <= 0.0 || !eta.is_finite() {
        return false;
    }
    let m_needed = d * (d - 1) / 2;
    if v.len() != m_needed || l_bar.len() < d * d || v_bar.len() < m_needed {
        return false;
    }
    for entry in v_bar[..m_needed].iter_mut() {
        *entry = 0.0;
    }
    if d == 1 {
        return true;
    }

    let eps = 1e-12;
    let eps15 = 1e-15;
    let mut p_mat = [0.0f64; MAX_DIM * MAX_DIM];
    let mut u_vals = [0.0f64; MAX_DIM * (MAX_DIM - 1) / 2];
    let mut x_vals = [0.0f64; MAX_DIM * (MAX_DIM - 1) / 2];
    let mut phi_vals = [0.0f64; MAX_DIM * (MAX_DIM - 1) / 2];

    let mut idx = 0usize;
    for k in 0..(d - 1) {
        let phi_k = eta + ((d - k - 2) as f64) / 2.0;
        for ell in (k + 1)..d {
            let u = m_clamp(1.0 / (1.0 + m_exp(-v[idx])), eps, 1.0 - eps);
            let x = qbeta_sym(u, phi_k);
            let val = 2.0 * x - 1.0;
            p_mat[k * d + ell] = m_clamp(val, -1.0 + eps15, 1.0 - eps15);
            u_vals[idx] = u;
            x_vals[idx] = x;
            phi_vals[idx] = phi_k;
            idx += 1;
        }
    }

    let mut l_out = [0.0f64; MAX_DIM * MAX_DIM];
    for i in 0..d {
        l_out[i * d + i] = 1.0;
    }

    // Store per-column intermediates for reverse sweep
    let mut r_hist = [0.0f64; MAX_DIM * MAX_DIM];
    let mut g_hist = [0.0f64; MAX_DIM * MAX_DIM];
    for j in 1..d {
        r_hist[j * d] = p_mat[j];
        for i in 1..j {
            let mut rij = p_mat[i * d + j];
            let mut m = i;
            while m > 0 {
                m -= 1;
                let rim = p_mat[m * d + i];
                let rjm = p_mat[m * d + j];
                let inner = (1.0 - rim * rim) * (1.0 - rjm * rjm);
                rij = rij * m_sqrt(m_max(0.0, inner)) + rim * rjm;
            }
            r_hist[j * d + i] = rij;
        }
        for i in 0..j {
            let mut s = r_hist[j * d + i];
            for k in 0..i {
                s -= l_out[i * d + k] * g_hist[j * d + k];
            }
            let diag = l_out[i * d + i];
            g_hist[j * d + i] = if diag != 0.0 { s / diag } else { 0.0 };
        }
        let mut g_sq_sum = 0.0;
        for col in 0..j {
            let gc = g_hist[j * d + col];
            l_out[j * d + col] = gc;
            g_sq_sum += gc * gc;
        }
        let one_minus = 1.0 - g_sq_sum;
        if !one_minus.is_finite() || one_minus <= 1.0e-30 {
            return false;
        }
        l_out[j * d + j] = m_sqrt(one_minus);
    }

    let mut l_adj = [0.0f64; MAX_DIM * MAX_DIM];
    for i in 0..d {
        for j in 0..=i {
            l_adj[i * d + j] = l_bar[i * d + j];
        }
    }
    let mut p_bar = [0.0f64; MAX_DIM * MAX_DIM];

    let mut j = d;
    while j > 1 {
        j -= 1;
        let ljj = l_out[j * d + j];
        let mut g_bar = [0.0f64; MAX_DIM];
        let d_bar = l_adj[j * d + j];
        for col in 0..j {
            g_bar[col] = l_adj[j * d + col] - d_bar * (g_hist[j * d + col] / ljj);
        }

        let mut r_bar = [0.0f64; MAX_DIM];
        let mut i = j;
        while i > 0 {
            i -= 1;
            let diag = l_out[i * d + i];
            let s_bar = if diag != 0.0 { g_bar[i] / diag } else { 0.0 };
            l_adj[i * d + i] -= s_bar * g_hist[j * d + i];
            for k in 0..i {
                l_adj[i * d + k] -= s_bar * g_hist[j * d + k];
                g_bar[k] -= s_bar * l_out[i * d + k];
            }
            r_bar[i] = s_bar;
        }

        let mut i2 = j;
        while i2 > 1 {
            i2 -= 1;
            let mut rij_bar = r_bar[i2];
            // Forward-reconstruct partial stages for m = 0..i2 to reverse-sweep cleanly
            let mut stages = [0.0f64; MAX_DIM];
            let mut cur = p_mat[i2 * d + j];
            let mut m = i2;
            while m > 0 {
                m -= 1;
                stages[m] = cur;
                let rim = p_mat[m * d + i2];
                let rjm = p_mat[m * d + j];
                let inner = m_max(0.0, (1.0 - rim * rim) * (1.0 - rjm * rjm));
                cur = cur * m_sqrt(inner) + rim * rjm;
            }
            for m_rev in 0..i2 {
                let rim = p_mat[m_rev * d + i2];
                let rjm = p_mat[m_rev * d + j];
                let prev = stages[m_rev];
                let a = m_max(1.0e-30, 1.0 - rim * rim);
                let b = m_max(1.0e-30, 1.0 - rjm * rjm);
                let s_ab = m_sqrt(a * b);
                let d_rim = rjm - prev * rim * (b / s_ab);
                let d_rjm = rim - prev * rjm * (a / s_ab);
                p_bar[m_rev * d + i2] += rij_bar * d_rim;
                p_bar[m_rev * d + j] += rij_bar * d_rjm;
                rij_bar *= s_ab;
            }
            p_bar[i2 * d + j] += rij_bar;
        }
        p_bar[j] += r_bar[0];
    }

    idx = 0;
    for k in 0..(d - 1) {
        for ell in (k + 1)..d {
            let sig = 1.0 / (1.0 + m_exp(-v[idx]));
            if sig > eps && sig < 1.0 - eps {
                let x = m_clamp(x_vals[idx], 1.0e-15, 1.0 - 1.0e-15);
                let phi_k = phi_vals[idx];
                let log_beta = 2.0 * m_lgamma(phi_k) - m_lgamma(2.0 * phi_k);
                let dx_du =
                    m_exp(log_beta - (phi_k - 1.0) * m_log(x) - (phi_k - 1.0) * m_log(1.0 - x));
                let dv_d = 2.0 * dx_du * sig * (1.0 - sig);
                v_bar[idx] = p_bar[k * d + ell] * dv_d;
            }
            idx += 1;
        }
    }
    true
}

/// Compute `v_bar` in `O(p^3)` from sufficient-statistic matrix `s_u` (`p x p` row-major).
/// Evaluates `L_corr_bar = tril(L_corr^{-T} (c_det * I - L_corr^{-1} S_u L_corr^{-T}))` then VJP.
pub fn compute_v_grad_from_sufficient(
    l_corr: &[f64],
    s_u: &[f64],
    c_det: f64,
    v: &[f64],
    p: usize,
    eta: f64,
    v_bar: &mut [f64],
) -> bool {
    if p <= 1 {
        return true;
    }
    // W = L_corr^{-1} S_u (column by column)
    let mut w_mat = [0.0f64; MAX_DIM * MAX_DIM];
    let mut col_b = [0.0f64; MAX_DIM];
    let mut col_y = [0.0f64; MAX_DIM];
    for c in 0..p {
        for r in 0..p {
            col_b[r] = s_u[r * p + c];
        }
        solve_lower_vec(l_corr, p, &col_b, &mut col_y);
        for r in 0..p {
            w_mat[r * p + c] = col_y[r];
        }
    }
    // Z = W L_corr^{-T} = (L_corr^{-1} W^T)^T
    let mut z_mat = [0.0f64; MAX_DIM * MAX_DIM];
    for r in 0..p {
        for c in 0..p {
            col_b[c] = w_mat[r * p + c];
        }
        solve_lower_vec(l_corr, p, &col_b, &mut col_y);
        for c in 0..p {
            z_mat[r * p + c] = col_y[c];
        }
    }
    // M = c_det * I - Z, then L_bar = L_corr^{-T} * M (column by column)
    let mut l_bar = [0.0f64; MAX_DIM * MAX_DIM];
    for c in 0..p {
        for r in 0..p {
            col_b[r] = if r == c {
                c_det - z_mat[r * p + c]
            } else {
                -z_mat[r * p + c]
            };
        }
        solve_upper_t_vec(l_corr, p, &col_b, &mut col_y);
        for r in c..p {
            l_bar[r * p + c] = col_y[r];
        }
    }
    cvine_cholesky_vjp(v, p, eta, &l_bar, v_bar)
}
