//! Family-aware 64-pixel stack-tiled habitat suitability projection kernel.

use crate::cvine::{solve_lower_vec, MAX_DIM};
use crate::math::{m_log1p, m_pow, m_sqrt};
use crate::quadrature::log_ncst_saddlepoint_val;
use crate::simd_math::{fast_exp_f64, log_pnorm_val_f64, PtPrecomp};
use crate::suitability_mode::{find_whitened_mode, ProjKind};

const TILE: usize = 64;

/// Precomputed projection plan (immutable across OpenMP threads).
#[derive(Clone, Copy)]
pub struct PreparedSuitability {
    pub p: usize,
    pub kind: ProjKind,
    pub proj_type: i32, // 0=kernel, 1=ellipsoid, 2=log_kernel, 3=mahalanobis
    pub return_log: bool,
    pub mu: [f64; MAX_DIM],
    pub mu_ellip: [f64; MAX_DIM],
    pub l_inv: [f64; MAX_DIM * MAX_DIM], // col-major p x p
    pub alpha_tilde: [f64; MAX_DIM],
    pub y_delta: [f64; MAX_DIM],
    pub q_delta: f64,
    pub z_delta: f64,
    pub r: f64,
    pub beta: f64,
    pub x_mode: [f64; MAX_DIM],
    pub l_mode: f64,
    pub pt: PtPrecomp,
    pub ncst_is_skew_t: bool,
}

impl PreparedSuitability {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        p: usize,
        kind_code: i32,
        proj_type: i32,
        return_log: bool,
        mu: &[f64],
        l_inv_colmajor: &[f64],
        alpha: &[f64],
        r: f64,
        beta: f64,
        delta: &[f64],
    ) -> Option<Self> {
        if p == 0 || p > MAX_DIM || mu.len() < p || l_inv_colmajor.len() < p * p {
            return None;
        }
        let kind = ProjKind::from_i32(kind_code)?;
        if (kind == ProjKind::SkewT || kind == ProjKind::ShiftedNcst)
            && (!r.is_finite() || r <= 0.0)
        {
            return None;
        }
        if kind == ProjKind::PowerExpSkew && (!beta.is_finite() || beta <= 0.5) {
            return None;
        }

        let mut mu_arr = [0.0f64; MAX_DIM];
        let mut mu_ellip = [0.0f64; MAX_DIM];
        let mut l_inv = [0.0f64; MAX_DIM * MAX_DIM];
        let mut l_cov_row = [0.0f64; MAX_DIM * MAX_DIM];
        let mut l_cov_col = [0.0f64; MAX_DIM * MAX_DIM];
        mu_arr[..p].copy_from_slice(&mu[..p]);
        l_inv[..p * p].copy_from_slice(&l_inv_colmajor[..p * p]);

        // Invert lower-triangular L_inv (col-major) -> L_cov (row-major & col-major)
        let mut rhs = [0.0f64; MAX_DIM];
        let mut col = [0.0f64; MAX_DIM];
        let mut l_inv_row = [0.0f64; MAX_DIM * MAX_DIM];
        for i in 0..p {
            for j in 0..p {
                l_inv_row[i * p + j] = l_inv[i + p * j];
            }
        }
        for j in 0..p {
            for (k, r_slot) in rhs.iter_mut().enumerate().take(p) {
                *r_slot = if k == j { 1.0 } else { 0.0 };
            }
            solve_lower_vec(&l_inv_row, p, &rhs, &mut col);
            for i in 0..p {
                l_cov_col[i + p * j] = col[i];
                l_cov_row[i * p + j] = col[i];
            }
        }

        let mut sigma = [0.0f64; MAX_DIM];
        for i in 0..p {
            let mut s2 = 0.0;
            for j in 0..=i {
                let v = l_cov_row[i * p + j];
                s2 += v * v;
            }
            sigma[i] = m_sqrt(s2);
            if sigma[i] <= 0.0 {
                return None;
            }
        }

        // alpha_tilde = L_corr^T * alpha = L_cov^T * (D_sigma^-1 * alpha)
        let mut alpha_std = [0.0f64; MAX_DIM];
        if alpha.len() >= p {
            for k in 0..p {
                alpha_std[k] = alpha[k] / sigma[k];
            }
        }
        let mut alpha_tilde = [0.0f64; MAX_DIM];
        for j in 0..p {
            let mut s = 0.0;
            for i in j..p {
                s += l_cov_row[i * p + j] * alpha_std[i];
            }
            alpha_tilde[j] = s;
        }

        // delta (covariate units) -> y_delta = L_inv * delta
        let mut delta_arr = [0.0f64; MAX_DIM];
        if delta.len() >= p {
            delta_arr[..p].copy_from_slice(&delta[..p]);
        }
        for k in 0..p {
            mu_ellip[k] = mu_arr[k] + delta_arr[k];
        }
        let mut y_delta = [0.0f64; MAX_DIM];
        solve_lower_vec(&l_inv_row, p, &delta_arr, &mut y_delta);
        let mut q_delta = 0.0;
        let mut z_delta = 0.0;
        for k in 0..p {
            q_delta += y_delta[k] * y_delta[k];
            z_delta += alpha_tilde[k] * y_delta[k];
        }

        let nu = (p as f64) + if r > 0.0 { r } else { 1.0 };
        let pt = PtPrecomp::new(nu);
        let ncst_is_skew_t =
            kind == ProjKind::ShiftedNcst && (q_delta + z_delta * z_delta) < 1.0e-28;

        let (y_mode, l_mode) = find_whitened_mode(
            kind,
            p,
            &alpha_tilde,
            &y_delta,
            q_delta,
            z_delta,
            r,
            beta,
            Some(&pt),
        );
        let mut x_mode = [0.0f64; MAX_DIM];
        for i in 0..p {
            let mut s = mu_arr[i];
            for j in 0..=i {
                s += l_cov_row[i * p + j] * y_mode[j];
            }
            x_mode[i] = s;
        }

        Some(Self {
            p,
            kind,
            proj_type,
            return_log,
            mu: mu_arr,
            mu_ellip,
            l_inv,
            alpha_tilde,
            y_delta,
            q_delta,
            z_delta,
            r,
            beta,
            x_mode,
            l_mode,
            pt,
            ncst_is_skew_t,
        })
    }

    /// Evaluate a contiguous pixel range `[start .. start + count)` from column-major `env_colmajor[n_loc * p]`.
    pub fn eval_range(
        &self,
        env_colmajor: &[f64],
        n_loc: usize,
        start: usize,
        count: usize,
        na_value: f64,
        out: &mut [f64],
    ) {
        let p = self.p;
        let na_bits = na_value.to_bits();
        let use_ellip_center = self.proj_type == 1 || self.proj_type == 3;
        let mu_use = if use_ellip_center {
            &self.mu_ellip
        } else {
            &self.mu
        };

        let mut x_tile = [[0.0f64; TILE]; MAX_DIM];
        let mut y_tile = [[0.0f64; TILE]; MAX_DIM];

        let mut offset = 0usize;
        while offset < count {
            let len = (count - offset).min(TILE);
            let base = start + offset;
            let mut valid_mask: u64 = if len == 64 {
                u64::MAX
            } else {
                (1u64 << len) - 1
            };

            for k in 0..p {
                let col_slice = &env_colmajor[base + k * n_loc..base + len + k * n_loc];
                let mk = mu_use[k];
                for t in 0..len {
                    let v = col_slice[t];
                    if !v.is_finite() {
                        valid_mask &= !(1u64 << t);
                        x_tile[k][t] = 0.0;
                    } else {
                        x_tile[k][t] = v - mk;
                    }
                }
            }

            // Whitened y_tile = L_inv * x_tile
            for i in 0..p {
                let mut row_buf = [0.0f64; TILE];
                for j in 0..=i {
                    let lij = self.l_inv[i + p * j];
                    for t in 0..len {
                        row_buf[t] += lij * x_tile[j][t];
                    }
                }
                y_tile[i][..len].copy_from_slice(&row_buf[..len]);
            }

            for t in 0..len {
                if (valid_mask & (1u64 << t)) == 0 {
                    out[offset + t] = f64::from_bits(na_bits);
                    continue;
                }
                let mut q = 0.0;
                for y_row in y_tile.iter().take(p) {
                    let yi = y_row[t];
                    q += yi * yi;
                }
                let val = match self.proj_type {
                    3 => q, // mahalanobis squared
                    1 => {
                        let lv = -0.5 * q;
                        if self.return_log {
                            lv
                        } else {
                            fast_exp_f64(lv)
                        }
                    }
                    _ => {
                        let mut z = 0.0;
                        let mut cross = 0.0;
                        for i in 0..p {
                            let yi = y_tile[i][t];
                            z += self.alpha_tilde[i] * yi;
                            cross += self.y_delta[i] * yi;
                        }
                        let raw_l = match self.kind {
                            ProjKind::Gaussian => -0.5 * q,
                            ProjKind::SkewNormal => -0.5 * q + log_pnorm_val_f64(z),
                            ProjKind::PowerExpSkew => {
                                let qb = if q <= 1.0e-300 {
                                    0.0
                                } else {
                                    m_pow(q, self.beta)
                                };
                                -0.5 * qb + log_pnorm_val_f64(z)
                            }
                            ProjKind::SkewT => {
                                let nu = (p as f64) + self.r;
                                let w = z * m_sqrt(nu / (q + self.r));
                                -0.5 * nu * m_log1p(q / self.r) + self.pt.log_pt(w)
                            }
                            ProjKind::ShiftedNcst => {
                                if self.ncst_is_skew_t {
                                    let nu = (p as f64) + self.r;
                                    let w = z * m_sqrt(nu / (q + self.r));
                                    -0.5 * nu * m_log1p(q / self.r) + self.pt.log_pt(w)
                                } else {
                                    log_ncst_saddlepoint_val(
                                        q,
                                        cross,
                                        self.q_delta,
                                        z,
                                        self.z_delta,
                                        self.r,
                                        p,
                                    )
                                }
                            }
                        };
                        if self.proj_type == 2 {
                            raw_l
                        } else {
                            let l_norm = (raw_l - self.l_mode).min(0.0);
                            if self.return_log {
                                l_norm
                            } else {
                                fast_exp_f64(l_norm)
                            }
                        }
                    }
                };
                out[offset + t] = val;
            }
            offset += len;
        }
    }
}

/// Backward-compatible v0.1.0 Gaussian suitability entrypoint.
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
    if env_colmajor.len() < n_loc * p || out.len() < n_loc {
        return false;
    }
    let Some(plan) =
        PreparedSuitability::new(p, 0, 1, return_log, mu, l_inv_colmajor, &[], 0.0, 1.0, &[])
    else {
        return false;
    };
    plan.eval_range(env_colmajor, n_loc, 0, n_loc, na_value, out);
    true
}
