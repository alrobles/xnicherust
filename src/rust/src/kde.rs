//! Multivariate Gaussian Kernel Density Estimation (Scott's rule).

use crate::cvine::MAX_DIM;
use crate::math::{m_exp, m_log, m_pow, m_sqrt};

const TWO_PI: f64 = 2.0 * core::f64::consts::PI;

/// Evaluate multivariate Gaussian KDE with Scott's rule bandwidth at `x_rowmajor` (`n_eval x p`)
/// using reference sample `data_rowmajor` (`n_data x p`).
pub fn kde_gaussian(
    x_rowmajor: &[f64],
    n_eval: usize,
    data_rowmajor: &[f64],
    n_data: usize,
    p: usize,
    out: &mut [f64],
) -> bool {
    if p == 0
        || p > MAX_DIM
        || n_data == 0
        || x_rowmajor.len() < n_eval * p
        || data_rowmajor.len() < n_data * p
        || out.len() < n_eval
    {
        return false;
    }

    let nf = m_pow(n_data as f64, -1.0 / (p as f64 + 4.0));
    let mut inv_bw = [0.0f64; MAX_DIM];
    let mut prod_bw = 1.0;

    for j in 0..p {
        let mut sum = 0.0;
        for i in 0..n_data {
            sum += data_rowmajor[i * p + j];
        }
        let mean = sum / (n_data as f64);

        let mut var_sum = 0.0;
        for i in 0..n_data {
            let d = data_rowmajor[i * p + j] - mean;
            var_sum += d * d;
        }
        let mut s = m_sqrt(var_sum / (n_data as f64));
        if s <= 0.0 {
            s = 1e-8;
        }
        let bw = s * nf;
        inv_bw[j] = 1.0 / bw;
        prod_bw *= bw;
    }

    if prod_bw <= 0.0 {
        prod_bw = 1e-32;
    }
    let log_const = -0.5 * (p as f64) * m_log(TWO_PI) - m_log(prod_bw);
    let const_kernel = m_exp(log_const);
    let inv_n = 1.0 / (n_data as f64);

    for i in 0..n_eval {
        let xi = &x_rowmajor[i * p..(i + 1) * p];
        let mut k_sum = 0.0;
        for m in 0..n_data {
            let dm = &data_rowmajor[m * p..(m + 1) * p];
            let mut dist2 = 0.0;
            for j in 0..p {
                let diff = (xi[j] - dm[j]) * inv_bw[j];
                dist2 += diff * diff;
            }
            k_sum += m_exp(-0.5 * dist2);
        }
        out[i] = const_kernel * (k_sum * inv_n);
    }

    true
}
