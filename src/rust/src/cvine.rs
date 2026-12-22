//! LKJ C-vine correlation Cholesky factor and triangular linear algebra,
//! delegating the `O(d^2)` spherical forward and reverse-mode kernels to `lkj-core`.

use crate::math::m_exp;
use lkj_core::{cvine_cholesky_scratch, cvine_cholesky_vjp_scratch, LkjLink, MatrixOrder};

pub const MAX_DIM: usize = 32;
const MAX_EDGES: usize = MAX_DIM * (MAX_DIM - 1) / 2;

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
    let mut s_rem = [1.0f64; MAX_DIM];
    if cvine_cholesky_scratch(
        v,
        d,
        eta,
        LkjLink::BetaPit,
        MatrixOrder::RowMajor,
        &mut s_rem[..d],
        &mut l_out[..d * d],
    )
    .is_err()
    {
        return false;
    }
    (0..d).all(|i| {
        let diag = l_out[i * d + i];
        diag.is_finite() && diag > 1.0e-15
    })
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
    let mut p_buf = [0.0f64; MAX_EDGES];
    let mut dp_buf = [0.0f64; MAX_EDGES];
    let mut s_hist = [1.0f64; MAX_DIM * MAX_DIM];
    cvine_cholesky_vjp_scratch(
        v,
        d,
        eta,
        LkjLink::BetaPit,
        MatrixOrder::RowMajor,
        &l_bar[..d * d],
        &mut p_buf[..m_needed],
        &mut dp_buf[..m_needed],
        &mut s_hist[..d * d],
        &mut v_bar[..m_needed],
    )
    .is_ok()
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
