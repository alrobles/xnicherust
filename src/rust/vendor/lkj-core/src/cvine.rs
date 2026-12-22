//! O(d^2) C-vine LKJ bijection, exact inverse, log-Jacobian, and reverse-mode VJP.

#[cfg(feature = "std")]
use crate::density::chol_corr_lower;
use crate::math_backend::{m_exp, m_ln, m_ln_1p, m_sqrt, m_tanh};
use crate::special::{EPS_OPEN, EPS_UNIT, lbeta, qbeta, sigmoid_clamped};
#[cfg(feature = "std")]
use crate::special::{logit_clamped, pbeta};
use crate::{JacobianTarget, LkjError, LkjLink, MatrixOrder, mat_idx, validate_d_eta};
use core::f64::consts::LN_2;

/// Number of unconstrained parameters for a `d x d` C-vine correlation matrix.
#[inline]
pub fn cvine_param_count(d: usize) -> usize {
    if d <= 1 { 0 } else { d * (d - 1) / 2 }
}

/// Closed-form index of C-vine edge `(k, j)` (`0 <= k < j < d`) in the flat parameter vector `v`.
#[inline]
pub fn cvine_edge_index(k: usize, j: usize, d: usize) -> usize {
    (k * (2 * d - k - 1)) / 2 + (j - k - 1)
}

#[inline]
fn partial_from_v(v: f64, phi_k: f64, link: LkjLink) -> (f64, f64) {
    match link {
        LkjLink::BetaPit => {
            let u = sigmoid_clamped(v);
            let x = qbeta(u, phi_k, phi_k);
            let p = (2.0 * x - 1.0).clamp(-1.0 + EPS_OPEN, 1.0 - EPS_OPEN);
            let dp_dv = if u > EPS_UNIT && u < 1.0 - EPS_UNIT {
                let xc = x.clamp(EPS_OPEN, 1.0 - EPS_OPEN);
                let lb = lbeta(phi_k, phi_k);
                let dx_du = m_exp(lb - (phi_k - 1.0) * m_ln(xc) - (phi_k - 1.0) * m_ln_1p(-xc));
                2.0 * dx_du * u * (1.0 - u)
            } else {
                0.0
            };
            (p, dp_dv)
        }
        LkjLink::TanhCpc => {
            let p = m_tanh(v).clamp(-1.0 + EPS_OPEN, 1.0 - EPS_OPEN);
            (p, (1.0 - p * p).max(0.0))
        }
    }
}

#[cfg(feature = "std")]
#[inline]
fn v_from_partial(p: f64, phi_k: f64, link: LkjLink) -> f64 {
    let pc = p.clamp(-1.0 + EPS_OPEN, 1.0 - EPS_OPEN);
    match link {
        LkjLink::BetaPit => {
            let u = pbeta(0.5 * (pc + 1.0), phi_k, phi_k);
            logit_clamped(u)
        }
        LkjLink::TanhCpc => 0.5 * m_ln((1.0 + pc) / (1.0 - pc)),
    }
}

/// Zero-allocation `O(d^2)` C-vine Cholesky factor using caller-provided `s_rem_scratch` (`len >= d`).
pub fn cvine_cholesky_scratch(
    v: &[f64],
    d: usize,
    eta: f64,
    link: LkjLink,
    order: MatrixOrder,
    s_rem_scratch: &mut [f64],
    l_out: &mut [f64],
) -> Result<(), LkjError> {
    validate_d_eta(d, eta)?;
    let m_needed = cvine_param_count(d);
    if v.len() != m_needed {
        return Err(LkjError::InvalidLength {
            expected: m_needed,
            got: v.len(),
        });
    }
    if l_out.len() != d * d {
        return Err(LkjError::InvalidLength {
            expected: d * d,
            got: l_out.len(),
        });
    }
    if s_rem_scratch.len() < d {
        return Err(LkjError::InvalidLength {
            expected: d,
            got: s_rem_scratch.len(),
        });
    }
    l_out.fill(0.0);
    if d == 1 {
        l_out[0] = 1.0;
        return Ok(());
    }

    s_rem_scratch[..d].fill(1.0);
    let mut idx = 0usize;
    for k in 0..(d - 1) {
        let phi_k = eta + 0.5 * ((d - k - 2) as f64);
        l_out[mat_idx(k, k, d, order)] = s_rem_scratch[k];
        for j in (k + 1)..d {
            let (p, _) = partial_from_v(v[idx], phi_k, link);
            idx += 1;
            l_out[mat_idx(j, k, d, order)] = p * s_rem_scratch[j];
            s_rem_scratch[j] *= m_sqrt((1.0 - p * p).max(1.0e-30));
        }
    }
    l_out[mat_idx(d - 1, d - 1, d, order)] = s_rem_scratch[d - 1];
    Ok(())
}

/// Build lower-triangular Cholesky factor `L` of a correlation matrix in `O(d^2)`.
#[cfg(feature = "std")]
pub fn cvine_cholesky_into(
    v: &[f64],
    d: usize,
    eta: f64,
    link: LkjLink,
    order: MatrixOrder,
    l_out: &mut [f64],
) -> Result<(), LkjError> {
    let mut s_rem = vec![1.0_f64; d];
    cvine_cholesky_scratch(v, d, eta, link, order, &mut s_rem, l_out)
}

/// Inverse C-vine mapping from lower-triangular Cholesky factor `L` to `v` in `O(d^2)`.
#[cfg(feature = "std")]
pub fn cvine_inverse_from_chol(
    l: &[f64],
    d: usize,
    eta: f64,
    link: LkjLink,
    order: MatrixOrder,
) -> Result<Vec<f64>, LkjError> {
    validate_d_eta(d, eta)?;
    if l.len() != d * d {
        return Err(LkjError::InvalidLength {
            expected: d * d,
            got: l.len(),
        });
    }
    if d == 1 {
        return Ok(Vec::new());
    }
    for i in 0..d {
        let diag = l[mat_idx(i, i, d, order)];
        if !diag.is_finite() || diag <= 0.0 {
            return Err(LkjError::NotPositiveDefinite);
        }
        let mut norm2 = diag * diag;
        for k in 0..i {
            let val = l[mat_idx(i, k, d, order)];
            norm2 += val * val;
        }
        if (norm2 - 1.0).abs() > 1.0e-7 {
            return Err(LkjError::NotCorrelationMatrix(
                "Cholesky rows must have unit norm",
            ));
        }
    }

    let m = cvine_param_count(d);
    let mut v = Vec::with_capacity(m);
    let mut s_rem = vec![1.0_f64; d];
    for k in 0..(d - 1) {
        let phi_k = eta + 0.5 * ((d - k - 2) as f64);
        for j in (k + 1)..d {
            let ljk = l[mat_idx(j, k, d, order)];
            let p = if s_rem[j] > 1.0e-15 {
                (ljk / s_rem[j]).clamp(-1.0 + EPS_OPEN, 1.0 - EPS_OPEN)
            } else {
                0.0
            };
            s_rem[j] *= m_sqrt((1.0 - p * p).max(1.0e-30));
            v.push(v_from_partial(p, phi_k, link));
        }
    }
    Ok(v)
}

/// Inverse C-vine mapping from correlation matrix `R` to `v`.
#[cfg(feature = "std")]
pub fn cvine_inverse_from_corr(
    r: &[f64],
    d: usize,
    eta: f64,
    link: LkjLink,
    order: MatrixOrder,
) -> Result<Vec<f64>, LkjError> {
    validate_d_eta(d, eta)?;
    let l = chol_corr_lower(r, d, order)?;
    cvine_inverse_from_chol(&l, d, eta, link, MatrixOrder::RowMajor)
}

/// Exact log-abs-Jacobian determinant of `v -> R_tril` (`CorrelationR`) or `v -> L_tril` (`CholeskyL`).
pub fn cvine_log_jacobian(
    v: &[f64],
    d: usize,
    eta: f64,
    link: LkjLink,
    target: JacobianTarget,
) -> Result<f64, LkjError> {
    validate_d_eta(d, eta)?;
    let m_needed = cvine_param_count(d);
    if v.len() != m_needed {
        return Err(LkjError::InvalidLength {
            expected: m_needed,
            got: v.len(),
        });
    }
    if d == 1 {
        return Ok(0.0);
    }

    let mut log_jac = 0.0_f64;
    let mut idx = 0usize;
    for k in 0..(d - 1) {
        let phi_k = eta + 0.5 * ((d - k - 2) as f64);
        let lb = lbeta(phi_k, phi_k);
        for j in (k + 1)..d {
            let vi = v[idx];
            idx += 1;
            let (p, ln_dp_dv) = match link {
                LkjLink::BetaPit => {
                    let u = sigmoid_clamped(vi);
                    let x = qbeta(u, phi_k, phi_k).clamp(EPS_OPEN, 1.0 - EPS_OPEN);
                    let p = (2.0 * x - 1.0).clamp(-1.0 + EPS_OPEN, 1.0 - EPS_OPEN);
                    let ln_d =
                        LN_2 + lb - (phi_k - 1.0) * (m_ln(x) + m_ln_1p(-x)) + m_ln(u) + m_ln_1p(-u);
                    (p, ln_d)
                }
                LkjLink::TanhCpc => {
                    let p = m_tanh(vi).clamp(-1.0 + EPS_OPEN, 1.0 - EPS_OPEN);
                    let ln_d = m_ln((1.0 - p * p).max(1.0e-30));
                    (p, ln_d)
                }
            };
            let geom_mult = match target {
                JacobianTarget::CorrelationR => 0.5 * ((d - 2 - k) as f64),
                JacobianTarget::CholeskyL => 0.5 * ((j - 1 - k) as f64),
            };
            log_jac += ln_dp_dv + geom_mult * m_ln((1.0 - p * p).max(1.0e-30));
        }
    }
    Ok(log_jac)
}

/// Zero-allocation `O(d^2)` reverse-mode VJP through `cvine_cholesky`.
#[allow(clippy::too_many_arguments)]
pub fn cvine_cholesky_vjp_scratch(
    v: &[f64],
    d: usize,
    eta: f64,
    link: LkjLink,
    order: MatrixOrder,
    l_bar: &[f64],
    p_scratch: &mut [f64],
    dp_scratch: &mut [f64],
    s_hist_scratch: &mut [f64],
    v_bar: &mut [f64],
) -> Result<(), LkjError> {
    validate_d_eta(d, eta)?;
    let m_needed = cvine_param_count(d);
    if v.len() != m_needed || v_bar.len() != m_needed {
        return Err(LkjError::InvalidLength {
            expected: m_needed,
            got: v.len().min(v_bar.len()),
        });
    }
    if l_bar.len() != d * d || s_hist_scratch.len() < d * d {
        return Err(LkjError::InvalidLength {
            expected: d * d,
            got: l_bar.len().min(s_hist_scratch.len()),
        });
    }
    if p_scratch.len() < m_needed || dp_scratch.len() < m_needed {
        return Err(LkjError::InvalidLength {
            expected: m_needed,
            got: p_scratch.len().min(dp_scratch.len()),
        });
    }
    v_bar.fill(0.0);
    if d == 1 {
        return Ok(());
    }

    s_hist_scratch[..d * d].fill(1.0);
    let mut idx = 0usize;
    for k in 0..(d - 1) {
        let phi_k = eta + 0.5 * ((d - k - 2) as f64);
        for j in (k + 1)..d {
            let (p, deriv) = partial_from_v(v[idx], phi_k, link);
            p_scratch[idx] = p;
            dp_scratch[idx] = deriv;
            idx += 1;
            let s_prev = s_hist_scratch[j * d + k];
            s_hist_scratch[j * d + k + 1] = s_prev * m_sqrt((1.0 - p * p).max(1.0e-30));
        }
    }

    for j in 1..d {
        let mut s_bar = l_bar[mat_idx(j, j, d, order)];
        for k in (0..j).rev() {
            let e = cvine_edge_index(k, j, d);
            let p = p_scratch[e];
            let c = m_sqrt((1.0 - p * p).max(1.0e-30));
            let ljk_bar = l_bar[mat_idx(j, k, d, order)];
            let s_kj = s_hist_scratch[j * d + k];
            let p_bar = s_kj * (ljk_bar - s_bar * (p / c));
            s_bar = ljk_bar * p + s_bar * c;
            v_bar[e] = p_bar * dp_scratch[e];
        }
    }
    Ok(())
}

/// Exact `O(d^2)` reverse-mode autodiff (VJP) through `cvine_cholesky` for arbitrary `d`.
#[cfg(feature = "std")]
pub fn cvine_cholesky_vjp(
    v: &[f64],
    d: usize,
    eta: f64,
    link: LkjLink,
    order: MatrixOrder,
    l_bar: &[f64],
    v_bar: &mut [f64],
) -> Result<(), LkjError> {
    let m_needed = cvine_param_count(d);
    let mut p_vals = vec![0.0_f64; m_needed];
    let mut dp_dv = vec![0.0_f64; m_needed];
    let mut s_hist = vec![1.0_f64; d * d];
    cvine_cholesky_vjp_scratch(
        v,
        d,
        eta,
        link,
        order,
        l_bar,
        &mut p_vals,
        &mut dp_dv,
        &mut s_hist,
        v_bar,
    )
}
