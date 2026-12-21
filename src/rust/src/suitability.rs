//! Standardized multivariate-normal habitat suitability kernel.

use crate::cvine::MAX_DIM;
use crate::math::m_exp;

/// Evaluate `S(x) = exp(-0.5 * ||L_inv * (x - mu)||^2)` for each location `l in 0..n_loc`.
/// `env_colmajor` has length `n_loc * p` (`env_colmajor[l + n_loc * k]`).
/// `l_inv_colmajor` has length `p * p` (`l_inv_colmajor[i + p * j]`).
#[allow(clippy::too_many_arguments)]
pub fn niche_suitability_colmajor(
    env_colmajor: &[f64],
    n_loc: usize,
    p: usize,
    mu: &[f64],
    l_inv_colmajor: &[f64],
    return_log: bool,
    na_value: f64,
    out: &mut [f64],
) -> bool {
    if p == 0
        || p > MAX_DIM
        || env_colmajor.len() < n_loc * p
        || mu.len() < p
        || l_inv_colmajor.len() < p * p
        || out.len() < n_loc
    {
        return false;
    }

    let mut r = [0.0f64; MAX_DIM];
    for l in 0..n_loc {
        let mut any_nonfinite = false;
        for i in 0..p {
            let xi = env_colmajor[l + n_loc * i];
            if !xi.is_finite() {
                any_nonfinite = true;
                break;
            }
            r[i] = xi - mu[i];
        }
        if any_nonfinite {
            out[l] = na_value;
            continue;
        }

        let mut m = 0.0;
        for i in 0..p {
            let mut zi = 0.0;
            for j in 0..=i {
                zi += l_inv_colmajor[i + p * j] * r[j];
            }
            m += zi * zi;
        }

        let v = -0.5 * m;
        out[l] = if return_log { v } else { m_exp(v) };
    }

    true
}
