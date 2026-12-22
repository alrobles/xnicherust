//! Cholesky decomposition / validation for correlation matrices and exact LKJ density.

use crate::special::lgamma;
use crate::{LkjError, MatrixOrder, mat_idx, validate_d_eta};
use std::f64::consts::LN_2;

/// Validate a correlation matrix `R` and return its row-major lower-triangular Cholesky factor `L`.
pub fn chol_corr_lower(r: &[f64], d: usize, order: MatrixOrder) -> Result<Vec<f64>, LkjError> {
    if d == 0 {
        return Err(LkjError::InvalidDimension);
    }
    let expected = d * d;
    if r.len() != expected {
        return Err(LkjError::InvalidLength {
            expected,
            got: r.len(),
        });
    }
    for i in 0..d {
        let diag = r[mat_idx(i, i, d, order)];
        if !diag.is_finite() || (diag - 1.0).abs() > 1.0e-8 {
            return Err(LkjError::NotCorrelationMatrix("unit diagonal required"));
        }
        for j in 0..i {
            let rij = r[mat_idx(i, j, d, order)];
            let rji = r[mat_idx(j, i, d, order)];
            if !rij.is_finite() || !rji.is_finite() || (rij - rji).abs() > 1.0e-8 {
                return Err(LkjError::NotCorrelationMatrix("matrix must be symmetric"));
            }
        }
    }
    let mut l = vec![0.0_f64; expected];
    for i in 0..d {
        for j in 0..=i {
            let mut sum = r[mat_idx(i, j, d, order)];
            for k in 0..j {
                sum -= l[i * d + k] * l[j * d + k];
            }
            if i == j {
                if !sum.is_finite() || sum <= 1.0e-15 {
                    return Err(LkjError::NotPositiveDefinite);
                }
                l[i * d + j] = sum.sqrt();
            } else {
                l[i * d + j] = sum / l[j * d + j];
            }
        }
    }
    Ok(l)
}

/// Compute `R = L * L^T` from a lower-triangular factor `L` in `order` layout.
pub fn chol_to_corr(
    l: &[f64],
    d: usize,
    order: MatrixOrder,
    out: &mut [f64],
) -> Result<(), LkjError> {
    if d == 0 {
        return Err(LkjError::InvalidDimension);
    }
    let expected = d * d;
    if l.len() != expected || out.len() != expected {
        return Err(LkjError::InvalidLength {
            expected,
            got: l.len().min(out.len()),
        });
    }
    for i in 0..d {
        out[mat_idx(i, i, d, order)] = 1.0;
        for j in 0..i {
            let mut sum = 0.0;
            for k in 0..=j {
                sum += l[mat_idx(i, k, d, order)] * l[mat_idx(j, k, d, order)];
            }
            out[mat_idx(i, j, d, order)] = sum;
            out[mat_idx(j, i, d, order)] = sum;
        }
    }
    Ok(())
}

/// Exact log normalizing constant `ln c_d(eta)` of the LKJ(eta) distribution (LKJ 2009, Thm 1).
pub fn lkj_log_norm_const(d: usize, eta: f64) -> Result<f64, LkjError> {
    validate_d_eta(d, eta)?;
    if d == 1 {
        return Ok(0.0);
    }
    let mut ln_c = 0.0_f64;
    for k in 0..(d - 1) {
        let phi_k = eta + 0.5 * ((d - k - 2) as f64);
        let mult = (d - 1 - k) as f64;
        let ln_beta_k = 2.0 * lgamma(phi_k) - lgamma(2.0 * phi_k);
        ln_c += mult * ((1.0 - 2.0 * phi_k) * LN_2 - ln_beta_k);
    }
    Ok(ln_c)
}

/// Exact LKJ(eta) density (or log-density) evaluated at a correlation matrix `R`.
pub fn dlkj_from_corr(
    r: &[f64],
    d: usize,
    eta: f64,
    order: MatrixOrder,
    log_density: bool,
) -> Result<f64, LkjError> {
    validate_d_eta(d, eta)?;
    let l = chol_corr_lower(r, d, order)?;
    let mut log_det = 0.0_f64;
    for i in 0..d {
        log_det += 2.0 * l[i * d + i].ln();
    }
    let lp = lkj_log_norm_const(d, eta)? + (eta - 1.0) * log_det;
    Ok(if log_density { lp } else { lp.exp() })
}

/// Exact LKJ(eta) density (or log-density) evaluated at a lower-triangular Cholesky factor `L`.
pub fn dlkj_from_chol(
    l: &[f64],
    d: usize,
    eta: f64,
    order: MatrixOrder,
    log_density: bool,
) -> Result<f64, LkjError> {
    validate_d_eta(d, eta)?;
    let expected = d * d;
    if l.len() != expected {
        return Err(LkjError::InvalidLength {
            expected,
            got: l.len(),
        });
    }
    let mut log_det = 0.0_f64;
    for i in 0..d {
        let diag = l[mat_idx(i, i, d, order)];
        if !diag.is_finite() || diag <= 0.0 {
            return Err(LkjError::NotPositiveDefinite);
        }
        let mut row_norm2 = diag * diag;
        for k in 0..i {
            let v = l[mat_idx(i, k, d, order)];
            row_norm2 += v * v;
        }
        if (row_norm2 - 1.0).abs() > 1.0e-7 {
            return Err(LkjError::NotCorrelationMatrix(
                "Cholesky rows must have unit norm",
            ));
        }
        log_det += 2.0 * diag.ln();
    }
    let lp = lkj_log_norm_const(d, eta)? + (eta - 1.0) * log_det;
    Ok(if log_density { lp } else { lp.exp() })
}
