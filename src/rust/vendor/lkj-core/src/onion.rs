//! Extended Onion LKJ bijection, canonical inverse, and reverse-mode VJP.

use crate::density::chol_corr_lower;
use crate::special::{
    EPS_OPEN, EPS_UNIT, lbeta, logit_clamped, pbeta, pnorm, qbeta, qnorm, sigmoid_clamped,
};
use crate::{LkjError, MatrixOrder, mat_idx, validate_d_eta};
use std::f64::consts::LN_2;

const INV_SQRT_2PI: f64 = 0.398_942_280_401_432_7;

/// Number of unconstrained parameters for a `d x d` extended-onion mapping.
#[inline]
pub fn onion_param_count(d: usize) -> usize {
    if d <= 1 {
        0
    } else if d == 2 {
        1
    } else {
        d * (d + 1) / 2 - 2
    }
}

/// Build lower-triangular Cholesky factor `L` via the extended onion method.
pub fn onion_cholesky_into(
    v: &[f64],
    d: usize,
    eta: f64,
    order: MatrixOrder,
    l_out: &mut [f64],
) -> Result<(), LkjError> {
    validate_d_eta(d, eta)?;
    let m_needed = onion_param_count(d);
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
    l_out.fill(0.0);
    l_out[mat_idx(0, 0, d, order)] = 1.0;
    if d == 1 {
        return Ok(());
    }

    let mut beta = eta + 0.5 * ((d - 2) as f64);
    let u0 = sigmoid_clamped(v[0]);
    let r12 = (2.0 * qbeta(u0, beta, beta) - 1.0).clamp(-1.0 + EPS_OPEN, 1.0 - EPS_OPEN);
    l_out[mat_idx(1, 0, d, order)] = r12;
    l_out[mat_idx(1, 1, d, order)] = (1.0 - r12 * r12).max(0.0).sqrt();
    if d == 2 {
        return Ok(());
    }

    let mut idx = 1usize;
    let mut z_buf = Vec::with_capacity(d);
    for k in 2..d {
        beta -= 0.5;
        let u_y = sigmoid_clamped(v[idx]);
        idx += 1;
        let y = qbeta(u_y, 0.5 * (k as f64), beta).clamp(EPS_OPEN, 1.0 - EPS_OPEN);

        z_buf.clear();
        let mut norm2 = 0.0_f64;
        for _ in 0..k {
            let z = qnorm(sigmoid_clamped(v[idx]));
            idx += 1;
            norm2 += z * z;
            z_buf.push(z);
        }
        let norm = norm2.sqrt();
        let sqrt_y = y.sqrt();
        if norm < 1.0e-12 {
            l_out[mat_idx(k, 0, d, order)] = sqrt_y;
        } else {
            let scale = sqrt_y / norm;
            for (j, &zj) in z_buf.iter().enumerate() {
                l_out[mat_idx(k, j, d, order)] = scale * zj;
            }
        }
        l_out[mat_idx(k, k, d, order)] = (1.0 - y).max(0.0).sqrt();
    }
    Ok(())
}

/// Canonical inverse extended-onion mapping from lower-triangular Cholesky factor `L` to `v`.
pub fn onion_inverse_from_chol(
    l: &[f64],
    d: usize,
    eta: f64,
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

    let mut v = Vec::with_capacity(onion_param_count(d));
    let mut beta = eta + 0.5 * ((d - 2) as f64);
    let r12 = l[mat_idx(1, 0, d, order)].clamp(-1.0 + EPS_OPEN, 1.0 - EPS_OPEN);
    v.push(logit_clamped(pbeta(0.5 * (r12 + 1.0), beta, beta)));
    if d == 2 {
        return Ok(v);
    }

    for k in 2..d {
        beta -= 0.5;
        let mut sum_sq = 0.0_f64;
        for j in 0..k {
            let val = l[mat_idx(k, j, d, order)];
            sum_sq += val * val;
        }
        let y = sum_sq.clamp(EPS_OPEN, 1.0 - EPS_OPEN);
        v.push(logit_clamped(pbeta(y, 0.5 * (k as f64), beta)));
        let inv_sqrt_y = if sum_sq > 1.0e-24 {
            1.0 / sum_sq.sqrt()
        } else {
            0.0
        };
        for j in 0..k {
            let uj = if inv_sqrt_y > 0.0 {
                l[mat_idx(k, j, d, order)] * inv_sqrt_y
            } else if j == 0 {
                1.0
            } else {
                0.0
            };
            v.push(logit_clamped(pnorm(uj)));
        }
    }
    Ok(v)
}

/// Canonical inverse extended-onion mapping from correlation matrix `R` to `v`.
pub fn onion_inverse_from_corr(
    r: &[f64],
    d: usize,
    eta: f64,
    order: MatrixOrder,
) -> Result<Vec<f64>, LkjError> {
    validate_d_eta(d, eta)?;
    let l = chol_corr_lower(r, d, order)?;
    onion_inverse_from_chol(&l, d, eta, MatrixOrder::RowMajor)
}

/// Exact log-Jacobian for `onion_cholesky` (`d <= 2` only; `d >= 3` is overparameterized).
pub fn onion_log_jacobian(v: &[f64], d: usize, eta: f64) -> Result<f64, LkjError> {
    validate_d_eta(d, eta)?;
    let m_needed = onion_param_count(d);
    if v.len() != m_needed {
        return Err(LkjError::InvalidLength {
            expected: m_needed,
            got: v.len(),
        });
    }
    if d == 1 {
        return Ok(0.0);
    }
    if d >= 3 {
        return Err(LkjError::NumericalFailure(
            "onion parameterization has d(d+1)/2 - 2 > d(d-1)/2 parameters for d >= 3",
        ));
    }
    let u = sigmoid_clamped(v[0]);
    let x = qbeta(u, eta, eta).clamp(EPS_OPEN, 1.0 - EPS_OPEN);
    Ok(LN_2 + lbeta(eta, eta) - (eta - 1.0) * (x.ln() + (-x).ln_1p()) + u.ln() + (1.0 - u).ln())
}

/// Reverse-mode autodiff (VJP) through `onion_cholesky`.
pub fn onion_cholesky_vjp(
    v: &[f64],
    d: usize,
    eta: f64,
    order: MatrixOrder,
    l_bar: &[f64],
    v_bar: &mut [f64],
) -> Result<(), LkjError> {
    validate_d_eta(d, eta)?;
    let m_needed = onion_param_count(d);
    if v.len() != m_needed || v_bar.len() != m_needed {
        return Err(LkjError::InvalidLength {
            expected: m_needed,
            got: v.len().min(v_bar.len()),
        });
    }
    if l_bar.len() != d * d {
        return Err(LkjError::InvalidLength {
            expected: d * d,
            got: l_bar.len(),
        });
    }
    v_bar.fill(0.0);
    if d == 1 {
        return Ok(());
    }

    let mut beta = eta + 0.5 * ((d - 2) as f64);
    let u0 = sigmoid_clamped(v[0]);
    let x0 = qbeta(u0, beta, beta);
    let r12 = (2.0 * x0 - 1.0).clamp(-1.0 + EPS_OPEN, 1.0 - EPS_OPEN);
    let l11 = (1.0 - r12 * r12).max(1.0e-30).sqrt();
    let dr_dv0 = if u0 > EPS_UNIT && u0 < 1.0 - EPS_UNIT {
        let xc = x0.clamp(EPS_OPEN, 1.0 - EPS_OPEN);
        let dx_du = (lbeta(beta, beta) - (beta - 1.0) * (xc.ln() + (-xc).ln_1p())).exp();
        2.0 * dx_du * u0 * (1.0 - u0)
    } else {
        0.0
    };
    let r_bar = l_bar[mat_idx(1, 0, d, order)] - l_bar[mat_idx(1, 1, d, order)] * (r12 / l11);
    v_bar[0] = r_bar * dr_dv0;
    if d == 2 {
        return Ok(());
    }

    let mut idx = 1usize;
    let mut z_buf = Vec::with_capacity(d);
    let mut uz_buf = Vec::with_capacity(d);
    for k in 2..d {
        beta -= 0.5;
        let idx_y = idx;
        let a = 0.5 * (k as f64);
        let u_y = sigmoid_clamped(v[idx_y]);
        let y = qbeta(u_y, a, beta).clamp(EPS_OPEN, 1.0 - EPS_OPEN);
        idx += 1;

        z_buf.clear();
        uz_buf.clear();
        let mut norm2 = 0.0_f64;
        for _ in 0..k {
            let uz = sigmoid_clamped(v[idx]);
            let z = qnorm(uz);
            uz_buf.push(uz);
            z_buf.push(z);
            norm2 += z * z;
            idx += 1;
        }
        let norm = norm2.sqrt();
        let sqrt_y = y.sqrt();
        let sqrt_1my = (1.0 - y).max(1.0e-30).sqrt();

        let mut dot_u_ubar = 0.0_f64;
        let mut y_bar = -l_bar[mat_idx(k, k, d, order)] / (2.0 * sqrt_1my);
        for j in 0..k {
            let uj = if norm < 1.0e-12 {
                if j == 0 { 1.0 } else { 0.0 }
            } else {
                z_buf[j] / norm
            };
            let lkj_bar = l_bar[mat_idx(k, j, d, order)];
            y_bar += lkj_bar * uj / (2.0 * sqrt_y);
            dot_u_ubar += uj * (sqrt_y * lkj_bar);
        }

        if u_y > EPS_UNIT && u_y < 1.0 - EPS_UNIT {
            let dy_du = (lbeta(a, beta) - (a - 1.0) * y.ln() - (beta - 1.0) * (-y).ln_1p()).exp();
            v_bar[idx_y] = y_bar * dy_du * u_y * (1.0 - u_y);
        }

        if norm >= 1.0e-12 {
            for j in 0..k {
                let uz = uz_buf[j];
                if uz > EPS_UNIT && uz < 1.0 - EPS_UNIT {
                    let uj = z_buf[j] / norm;
                    let u_bar_j = sqrt_y * l_bar[mat_idx(k, j, d, order)];
                    let z_bar_j = (u_bar_j - dot_u_ubar * uj) / norm;
                    let pdf_z = INV_SQRT_2PI * (-0.5 * z_buf[j] * z_buf[j]).exp();
                    let dz_dv = (uz * (1.0 - uz)) / pdf_z.max(1.0e-300);
                    v_bar[idx_y + 1 + j] = z_bar_j * dz_dv;
                }
            }
        }
    }
    Ok(())
}
