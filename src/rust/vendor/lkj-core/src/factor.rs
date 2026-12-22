//! Pivoted `K`-truncated LKJ C-vine correlation factor `R_vine = W * W^T`
//! with `O(m * K)` triangular solve and matrix-vector product.

use crate::{LkjError, MatrixOrder, mat_idx};

/// Pivoted `K`-truncated LKJ C-vine correlation factor `R_vine = W * W^T`.
#[derive(Debug, Clone)]
pub struct CVineFactor {
    pub m: usize,
    pub k: usize,
    pub perm: Vec<usize>,
    pub is_pivot: Vec<bool>,
    pub sigma: Vec<f64>,
    /// `k` columns of length `m`: `w_cols[l * m + a] = W_{a, l}`.
    pub w_cols: Vec<f64>,
    /// Residual diagonal `W_{a, a}` for non-pivot indices `a`.
    pub d_rem: Vec<f64>,
}

impl CVineFactor {
    /// Build `CVineFactor` lazily from standard deviations `sigma` and an on-demand
    /// covariance column callback `cov_column(pivot, targets, out)`.
    pub fn build_lazy<F>(
        sigma: &[f64],
        max_rank: usize,
        lkj_eta: f64,
        mut cov_column: F,
    ) -> Result<Self, LkjError>
    where
        F: FnMut(usize, &[usize], &mut [f64]) -> Result<(), String>,
    {
        let m = sigma.len();
        if m == 0 {
            return Err(LkjError::InvalidDimension);
        }
        if !lkj_eta.is_finite() || lkj_eta <= 0.0 {
            return Err(LkjError::InvalidEta);
        }
        let k_cap = max_rank.max(1).min(m);
        let eta_excess = (lkj_eta - 1.0).max(1.0e-6);
        let gamma = (1.0 / (1.0 + 2.0 * eta_excess / (m.max(2) as f64))).clamp(0.5, 0.999_999);

        let mut rem_var = vec![1.0_f64; m];
        let mut is_pivot = vec![false; m];
        let mut perm = Vec::with_capacity(k_cap);
        let mut w_cols = vec![0.0_f64; m * k_cap];
        let mut cov_buf = Vec::new();

        for l in 0..k_cap {
            let mut best_a = usize::MAX;
            let mut best_score = 0.0_f64;
            for a in 0..m {
                if !is_pivot[a] && sigma[a] > 1.0e-12 {
                    let score = sigma[a] * sigma[a] * rem_var[a];
                    if score > best_score {
                        best_score = score;
                        best_a = a;
                    }
                }
            }
            if best_a == usize::MAX || rem_var[best_a] <= 1.0e-12 {
                break;
            }
            is_pivot[best_a] = true;
            perm.push(best_a);
            let w_pp = rem_var[best_a].sqrt();
            w_cols[l * m + best_a] = w_pp;

            let rem_idx: Vec<usize> = (0..m)
                .filter(|&a| !is_pivot[a] && sigma[a] > 1.0e-12)
                .collect();
            if rem_idx.is_empty() {
                continue;
            }
            cov_buf.resize(rem_idx.len(), 0.0);
            cov_column(best_a, &rem_idx, &mut cov_buf)
                .map_err(|_| LkjError::NumericalFailure("covariance callback failed"))?;

            for (t, &a) in rem_idx.iter().enumerate() {
                let r_pa = cov_buf[t] / (sigma[best_a] * sigma[a]);
                let mut dot_prev = 0.0_f64;
                for j in 0..l {
                    dot_prev += w_cols[j * m + best_a] * w_cols[j * m + a];
                }
                let w_al_raw = (r_pa - dot_prev) / w_pp;
                let r_a_sqrt = rem_var[a].sqrt();
                let pi_tilde = (gamma * (w_al_raw / r_a_sqrt)).clamp(-0.999_999, 0.999_999);
                w_cols[l * m + a] = pi_tilde * r_a_sqrt;
                rem_var[a] *= (1.0 - pi_tilde * pi_tilde).max(1.0e-12);
            }
        }

        let k = perm.len();
        w_cols.truncate(m * k);
        let mut d_rem = vec![0.0_f64; m];
        for a in 0..m {
            if !is_pivot[a] {
                d_rem[a] = rem_var[a].max(1.0e-12).sqrt();
            }
        }

        Ok(Self {
            m,
            k,
            perm,
            is_pivot,
            sigma: sigma.to_vec(),
            w_cols,
            d_rem,
        })
    }

    /// Build `CVineFactor` from a dense `m x m` covariance matrix.
    pub fn from_cov_matrix(
        cov: &[f64],
        m: usize,
        max_rank: usize,
        lkj_eta: f64,
        order: MatrixOrder,
    ) -> Result<Self, LkjError> {
        if m == 0 {
            return Err(LkjError::InvalidDimension);
        }
        if cov.len() != m * m {
            return Err(LkjError::InvalidLength {
                expected: m * m,
                got: cov.len(),
            });
        }
        let mut sigma = vec![0.0_f64; m];
        for i in 0..m {
            let v = cov[mat_idx(i, i, m, order)];
            if !v.is_finite() || v < 0.0 {
                return Err(LkjError::NotPositiveDefinite);
            }
            sigma[i] = v.sqrt();
        }
        Self::build_lazy(&sigma, max_rank, lkj_eta, |pivot, targets, out| {
            for (t, &a) in targets.iter().enumerate() {
                out[t] = cov[mat_idx(pivot, a, m, order)];
            }
            Ok(())
        })
    }

    /// Build `CVineFactor` from a dense `m x m` correlation matrix.
    pub fn from_corr_matrix(
        corr: &[f64],
        m: usize,
        max_rank: usize,
        lkj_eta: f64,
        order: MatrixOrder,
    ) -> Result<Self, LkjError> {
        if m == 0 {
            return Err(LkjError::InvalidDimension);
        }
        if corr.len() != m * m {
            return Err(LkjError::InvalidLength {
                expected: m * m,
                got: corr.len(),
            });
        }
        for i in 0..m {
            let d = corr[mat_idx(i, i, m, order)];
            if !d.is_finite() || (d - 1.0).abs() > 1.0e-8 {
                return Err(LkjError::NotCorrelationMatrix("unit diagonal required"));
            }
        }
        let sigma = vec![1.0_f64; m];
        Self::build_lazy(&sigma, max_rank, lkj_eta, |pivot, targets, out| {
            for (t, &a) in targets.iter().enumerate() {
                out[t] = corr[mat_idx(pivot, a, m, order)];
            }
            Ok(())
        })
    }

    /// Exact `O(m * k)` triangular solve `(W * W^T) x = rhs` without Cholesky.
    pub fn solve_corr(&self, rhs: &[f64]) -> Result<Vec<f64>, LkjError> {
        if rhs.len() != self.m {
            return Err(LkjError::InvalidLength {
                expected: self.m,
                got: rhs.len(),
            });
        }
        let mut y = vec![0.0_f64; self.m];
        for (l, &p) in self.perm.iter().enumerate() {
            let mut sum = 0.0_f64;
            for (j, &pj) in self.perm.iter().enumerate().take(l) {
                sum += self.w_cols[j * self.m + p] * y[pj];
            }
            let w_pp = self.w_cols[l * self.m + p];
            y[p] = if w_pp > 1.0e-15 {
                (rhs[p] - sum) / w_pp
            } else {
                0.0
            };
        }
        for a in 0..self.m {
            if !self.is_pivot[a] {
                let mut sum = 0.0_f64;
                for (j, &pj) in self.perm.iter().enumerate() {
                    sum += self.w_cols[j * self.m + a] * y[pj];
                }
                y[a] = (rhs[a] - sum) / self.d_rem[a];
            }
        }

        let mut x = vec![0.0_f64; self.m];
        let mut acc = vec![0.0_f64; self.k];
        for a in 0..self.m {
            if !self.is_pivot[a] {
                x[a] = y[a] / self.d_rem[a];
                for l in 0..self.k {
                    acc[l] += self.w_cols[l * self.m + a] * x[a];
                }
            }
        }
        for l in (0..self.k).rev() {
            let p = self.perm[l];
            let mut sum = acc[l];
            for j in (l + 1)..self.k {
                let pj = self.perm[j];
                sum += self.w_cols[l * self.m + pj] * x[pj];
            }
            let w_pp = self.w_cols[l * self.m + p];
            x[p] = if w_pp > 1.0e-15 {
                (y[p] - sum) / w_pp
            } else {
                0.0
            };
        }
        Ok(x)
    }

    /// Exact `O(m * k)` matrix-vector product `out = (W * W^T) x`.
    pub fn matvec_corr(&self, x: &[f64], out: &mut [f64]) -> Result<(), LkjError> {
        if x.len() != self.m || out.len() != self.m {
            return Err(LkjError::InvalidLength {
                expected: self.m,
                got: x.len().min(out.len()),
            });
        }
        let mut s = vec![0.0_f64; self.k];
        for l in 0..self.k {
            let mut sum = 0.0_f64;
            for a in 0..self.m {
                sum += self.w_cols[l * self.m + a] * x[a];
            }
            s[l] = sum;
        }
        for a in 0..self.m {
            let mut val = if !self.is_pivot[a] {
                self.d_rem[a] * self.d_rem[a] * x[a]
            } else {
                0.0
            };
            for l in 0..self.k {
                val += self.w_cols[l * self.m + a] * s[l];
            }
            out[a] = val;
        }
        Ok(())
    }

    /// Exact log-determinant `ln det(W * W^T)`.
    pub fn log_det_corr(&self) -> f64 {
        let mut ld = 0.0_f64;
        for (l, &p) in self.perm.iter().enumerate() {
            ld += 2.0 * self.w_cols[l * self.m + p].ln();
        }
        for a in 0..self.m {
            if !self.is_pivot[a] {
                ld += 2.0 * self.d_rem[a].ln();
            }
        }
        ld
    }

    /// Materialize the dense `m x m` correlation matrix `W * W^T`.
    pub fn to_dense_corr(&self, order: MatrixOrder) -> Vec<f64> {
        let mut r = vec![0.0_f64; self.m * self.m];
        for i in 0..self.m {
            for j in 0..=i {
                let mut sum = if i == j && !self.is_pivot[i] {
                    self.d_rem[i] * self.d_rem[i]
                } else {
                    0.0
                };
                for l in 0..self.k {
                    sum += self.w_cols[l * self.m + i] * self.w_cols[l * self.m + j];
                }
                r[mat_idx(i, j, self.m, order)] = sum;
                r[mat_idx(j, i, self.m, order)] = sum;
            }
        }
        r
    }
}
