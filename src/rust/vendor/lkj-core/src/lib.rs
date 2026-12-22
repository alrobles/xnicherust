#![cfg_attr(feature = "std", forbid(unsafe_code))]
#![cfg_attr(not(feature = "std"), no_std)]
//! Pure-Rust Lewandowski-Kurowicka-Joe (2009) correlation matrix mathematics:
//! C-vine and extended-onion bijections, exact inverses, densities, log-Jacobians,
//! reverse-mode vector-Jacobian products, vectorized samplers, and pivoted
//! `K`-truncated C-vine correlation factor solvers.

use core::fmt;

pub mod cvine;
#[cfg(feature = "std")]
pub mod density;
#[cfg(feature = "std")]
pub mod factor;
pub(crate) mod math_backend;
#[cfg(feature = "std")]
pub mod onion;
#[cfg(feature = "std")]
pub mod sample;
pub mod special;

#[cfg(feature = "std")]
pub use cvine::{
    cvine_cholesky_into, cvine_cholesky_vjp, cvine_inverse_from_chol, cvine_inverse_from_corr,
};
pub use cvine::{
    cvine_cholesky_scratch, cvine_cholesky_vjp_scratch, cvine_edge_index, cvine_log_jacobian,
    cvine_param_count,
};
#[cfg(feature = "std")]
pub use density::{
    chol_corr_lower, chol_to_corr, dlkj_from_chol, dlkj_from_corr, lkj_log_norm_const,
};
#[cfg(feature = "std")]
pub use factor::CVineFactor;
#[cfg(feature = "std")]
pub use onion::{
    onion_cholesky_into, onion_cholesky_vjp, onion_inverse_from_chol, onion_inverse_from_corr,
    onion_log_jacobian, onion_param_count,
};
#[cfg(feature = "std")]
pub use sample::{LkjSample, generate_lkj_single, lkj_transform, rlkj_batch};

/// Construction method for LKJ correlation matrices.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LkjMethod {
    CVine,
    Onion,
}

/// Unconstrained-to-partial-correlation link function for C-vine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LkjLink {
    /// Exact probability integral transform `p = 2 * qbeta(sigmoid(v), phi_k, phi_k) - 1`.
    BetaPit,
    /// Hyperbolic tangent link `p = tanh(v)` (Stan-style CPC parameterization).
    TanhCpc,
}

/// Memory layout of square `d x d` matrices.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MatrixOrder {
    /// `M(i, j) = data[i * d + j]` (C, C++, Python/NumPy).
    RowMajor,
    /// `M(i, j) = data[j * d + i]` (R, Fortran).
    ColMajor,
}

/// Target parameterization for `cvine_log_jacobian`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JacobianTarget {
    /// Map `v -> R_tril` (strictly lower triangle of correlation matrix `R`).
    CorrelationR,
    /// Map `v -> L_tril` (strictly lower triangle of Cholesky factor `L`).
    CholeskyL,
}

/// Errors returned by `lkj-core`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LkjError {
    InvalidDimension,
    InvalidEta,
    InvalidLength { expected: usize, got: usize },
    NotCorrelationMatrix(&'static str),
    NotPositiveDefinite,
    NumericalFailure(&'static str),
}

impl fmt::Display for LkjError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDimension => write!(f, "d must be >= 1"),
            Self::InvalidEta => write!(f, "eta must be finite and > 0"),
            Self::InvalidLength { expected, got } => {
                write!(f, "invalid vector length: expected {expected}, got {got}")
            }
            Self::NotCorrelationMatrix(msg) => write!(f, "not a correlation matrix: {msg}"),
            Self::NotPositiveDefinite => write!(f, "matrix is not positive definite"),
            Self::NumericalFailure(msg) => write!(f, "numerical failure: {msg}"),
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for LkjError {}

#[inline]
pub(crate) fn mat_idx(row: usize, col: usize, d: usize, order: MatrixOrder) -> usize {
    match order {
        MatrixOrder::RowMajor => row * d + col,
        MatrixOrder::ColMajor => col * d + row,
    }
}

#[inline]
pub(crate) fn validate_d_eta(d: usize, eta: f64) -> Result<(), LkjError> {
    if d == 0 {
        return Err(LkjError::InvalidDimension);
    }
    if !eta.is_finite() || eta <= 0.0 {
        return Err(LkjError::InvalidEta);
    }
    Ok(())
}
