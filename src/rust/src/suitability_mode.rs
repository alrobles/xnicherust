//! Exact whitened-space mode finder for asymmetric suitability normalization in [0, 1].

use crate::cvine::MAX_DIM;
use crate::math::{log_pnorm_and_ratio, m_abs, m_log1p, m_pow, m_sqrt};
use crate::quadrature::{log_ncst_saddlepoint_and_grads, log_skew_t_exact_and_grads};
use crate::simd_math::{log_pnorm_val_f64, PtPrecomp};

#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum ProjKind {
    Gaussian = 0,
    SkewNormal = 1,
    SkewT = 2,
    PowerExpSkew = 3,
    ShiftedNcst = 4,
}

impl ProjKind {
    pub fn from_i32(k: i32) -> Option<Self> {
        match k {
            0 => Some(Self::Gaussian),
            1 => Some(Self::SkewNormal),
            2 => Some(Self::SkewT),
            3 => Some(Self::PowerExpSkew),
            4 => Some(Self::ShiftedNcst),
            _ => None,
        }
    }
}

/// Evaluate unnormalized log-kernel `l(y)` in whitened coordinates `y = L_cov^-1 (x - mu)`.
#[allow(clippy::too_many_arguments)]
pub fn eval_whitened_log_kernel(
    kind: ProjKind,
    y: &[f64],
    p: usize,
    alpha_tilde: &[f64],
    y_delta: &[f64],
    q_delta: f64,
    z_delta: f64,
    r: f64,
    beta: f64,
    pt: Option<&PtPrecomp>,
) -> f64 {
    let mut q = 0.0;
    let mut z = 0.0;
    let mut cross = 0.0;
    for k in 0..p {
        let yk = y[k];
        q += yk * yk;
        z += alpha_tilde[k] * yk;
        cross += y_delta[k] * yk;
    }
    match kind {
        ProjKind::Gaussian => -0.5 * q,
        ProjKind::SkewNormal => -0.5 * q + log_pnorm_val_f64(z),
        ProjKind::PowerExpSkew => {
            let qb = if q <= 1.0e-300 { 0.0 } else { m_pow(q, beta) };
            -0.5 * qb + log_pnorm_val_f64(z)
        }
        ProjKind::SkewT => {
            let nu = (p as f64) + r;
            let w = z * m_sqrt(nu / (q + r));
            let lp = if let Some(pre) = pt {
                pre.log_pt(w)
            } else {
                PtPrecomp::new(nu).log_pt(w)
            };
            -0.5 * nu * m_log1p(q / r) + lp
        }
        ProjKind::ShiftedNcst => {
            if q_delta + z_delta * z_delta < 1.0e-28 {
                let nu = (p as f64) + r;
                let w = z * m_sqrt(nu / (q + r));
                let lp = if let Some(pre) = pt {
                    pre.log_pt(w)
                } else {
                    PtPrecomp::new(nu).log_pt(w)
                };
                -0.5 * nu * m_log1p(q / r) + lp
            } else {
                crate::quadrature::log_ncst_saddlepoint_val(q, cross, q_delta, z, z_delta, r, p)
            }
        }
    }
}

/// Find whitened mode `y_mode` and `l_mode = l(y_mode)` for exact `[0, 1]` normalization.
#[allow(clippy::too_many_arguments)]
pub fn find_whitened_mode(
    kind: ProjKind,
    p: usize,
    alpha_tilde: &[f64],
    y_delta: &[f64],
    q_delta: f64,
    z_delta: f64,
    r: f64,
    beta: f64,
    pt: Option<&PtPrecomp>,
) -> ([f64; MAX_DIM], f64) {
    let mut y_mode = [0.0f64; MAX_DIM];
    let mut a_sq = 0.0;
    for &ak in &alpha_tilde[..p] {
        a_sq += ak * ak;
    }
    let a = m_sqrt(a_sq);
    let zero_l = eval_whitened_log_kernel(
        kind,
        &y_mode,
        p,
        alpha_tilde,
        y_delta,
        q_delta,
        z_delta,
        r,
        beta,
        pt,
    );

    if kind == ProjKind::Gaussian || (a < 1.0e-15 && q_delta < 1.0e-28) {
        return (y_mode, zero_l);
    }

    match kind {
        ProjKind::Gaussian => (y_mode, zero_l),
        ProjKind::SkewNormal | ProjKind::PowerExpSkew => {
            if a < 1.0e-15 {
                return (y_mode, zero_l);
            }
            let b_use = if kind == ProjKind::SkewNormal {
                1.0
            } else {
                beta
            };
            let p_pow = 2.0 * b_use - 1.0;
            let inv_p_pow = 1.0 / p_pow;
            // Root-find in u = t^(2*beta - 1): g_u(u) = -beta * u + a * mills(a * u^(1/(2*beta-1))) = 0
            let u_hi_bound = (a / b_use) * 0.7978845608028654 * 1.05 + 1.0e-9;
            let eval_gu = |u: f64| -> f64 {
                let t = if u <= 0.0 {
                    0.0
                } else if (p_pow - 1.0).abs() < 1.0e-14 {
                    u
                } else {
                    m_pow(u, inv_p_pow)
                };
                let (_, mills) = log_pnorm_and_ratio(a * t);
                -b_use * u + a * mills
            };
            let mut lo = 0.0;
            let mut hi = u_hi_bound;
            while eval_gu(hi) > 0.0 && hi < 1.0e12 {
                hi *= 2.0;
            }
            let mut mid = 0.5 * (lo + hi);
            for _ in 0..64 {
                mid = 0.5 * (lo + hi);
                let val = eval_gu(mid);
                if m_abs(val) < 1.0e-14 || (hi - lo) <= 1.0e-14 * (1.0 + mid) {
                    break;
                }
                if val > 0.0 {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            let t_star = if mid <= 0.0 {
                0.0
            } else if (p_pow - 1.0).abs() < 1.0e-14 {
                mid
            } else {
                m_pow(mid, inv_p_pow)
            };
            for k in 0..p {
                y_mode[k] = t_star * (alpha_tilde[k] / a);
            }
            let l_star = eval_whitened_log_kernel(
                kind,
                &y_mode,
                p,
                alpha_tilde,
                y_delta,
                q_delta,
                z_delta,
                r,
                beta,
                pt,
            );
            if l_star >= zero_l {
                (y_mode, l_star)
            } else {
                ([0.0; MAX_DIM], zero_l)
            }
        }
        ProjKind::SkewT => {
            if a < 1.0e-15 {
                return (y_mode, zero_l);
            }
            let nu = (p as f64) + r;
            let eval_gt = |t: f64| -> f64 {
                let q = t * t;
                let z = a * t;
                let (_, d_dq, d_dz, _) = log_skew_t_exact_and_grads(q, z, r, p);
                2.0 * t * (d_dq - 0.5 * nu / (r + q)) + a * d_dz
            };
            let mut lo = 0.0;
            let mut hi = (a * 0.7978845608028654).clamp(1.0e-3, 2.0);
            for _ in 0..32 {
                if eval_gt(hi) <= 0.0 {
                    break;
                }
                hi *= 2.0;
            }
            let mut t_star = 0.5 * (lo + hi);
            for _ in 0..60 {
                t_star = 0.5 * (lo + hi);
                let val = eval_gt(t_star);
                if m_abs(val) < 1.0e-13 || (hi - lo) <= 1.0e-13 * (1.0 + t_star) {
                    break;
                }
                if val > 0.0 {
                    lo = t_star;
                } else {
                    hi = t_star;
                }
            }
            for k in 0..p {
                y_mode[k] = t_star * (alpha_tilde[k] / a);
            }
            let l_star = eval_whitened_log_kernel(
                kind,
                &y_mode,
                p,
                alpha_tilde,
                y_delta,
                q_delta,
                z_delta,
                r,
                beta,
                pt,
            );
            if l_star >= zero_l {
                (y_mode, l_star)
            } else {
                ([0.0; MAX_DIM], zero_l)
            }
        }
        ProjKind::ShiftedNcst => {
            find_ncst_2d_mode(p, alpha_tilde, y_delta, q_delta, z_delta, r, zero_l)
        }
    }
}

fn find_ncst_2d_mode(
    p: usize,
    alpha_tilde: &[f64],
    y_delta: &[f64],
    q_delta: f64,
    z_delta: f64,
    r: f64,
    zero_l: f64,
) -> ([f64; MAX_DIM], f64) {
    // Orthonormal Gram-Schmidt basis [e1, e2] for span(y_delta, alpha_tilde)
    let mut e1 = [0.0f64; MAX_DIM];
    let mut e2 = [0.0f64; MAX_DIM];
    let mut d = 0usize;

    let norm_d = m_sqrt(q_delta);
    if norm_d > 1.0e-14 {
        for k in 0..p {
            e1[k] = y_delta[k] / norm_d;
        }
        d = 1;
    }

    let mut proj_a = [0.0f64; MAX_DIM];
    let mut dot1 = 0.0;
    if d == 1 {
        for k in 0..p {
            dot1 += alpha_tilde[k] * e1[k];
        }
    }
    let mut norm_rem_sq = 0.0;
    for k in 0..p {
        let v = alpha_tilde[k] - dot1 * e1[k];
        proj_a[k] = v;
        norm_rem_sq += v * v;
    }
    let norm_rem = m_sqrt(norm_rem_sq);
    if norm_rem > 1.0e-14 {
        if d == 0 {
            for k in 0..p {
                e1[k] = proj_a[k] / norm_rem;
            }
            d = 1;
        } else {
            for k in 0..p {
                e2[k] = proj_a[k] / norm_rem;
            }
            d = 2;
        }
    }

    let mut best_y = [0.0f64; MAX_DIM];
    let mut best_l = zero_l;
    if d == 0 {
        return (best_y, best_l);
    }

    // Eval helper on 2D coordinates (c1, c2) -> (f_neg = -log_i, grad_c = [g1, g2])
    let eval_2d = |c1: f64, c2: f64| -> (f64, f64, f64) {
        let mut y = [0.0f64; MAX_DIM];
        let mut q = 0.0;
        let mut cross = 0.0;
        let mut z = 0.0;
        for k in 0..p {
            let yk = c1 * e1[k] + c2 * e2[k];
            y[k] = yk;
            q += yk * yk;
            cross += yk * y_delta[k];
            z += yk * alpha_tilde[k];
        }
        let (log_i, d_q, d_cr, _, d_z, _, _) =
            log_ncst_saddlepoint_and_grads(q, cross, q_delta, z, z_delta, r, p, true);
        let mut g1 = 0.0;
        let mut g2 = 0.0;
        for k in 0..p {
            let gyk = -(2.0 * d_q * y[k] + d_cr * y_delta[k] + d_z * alpha_tilde[k]);
            g1 += gyk * e1[k];
            g2 += gyk * e2[k];
        }
        (-log_i, g1, g2)
    };

    // 4 multi-start seeds in the 2D subspace
    let mut a_dot_e1 = 0.0;
    let mut a_dot_e2 = 0.0;
    for k in 0..p {
        a_dot_e1 += alpha_tilde[k] * e1[k];
        a_dot_e2 += alpha_tilde[k] * e2[k];
    }
    let a_norm = m_sqrt(a_dot_e1 * a_dot_e1 + a_dot_e2 * a_dot_e2);
    let step_a = if a_norm > 1.0e-12 {
        0.7978845608 / m_sqrt(1.0 + a_norm * a_norm)
    } else {
        0.0
    };
    let u_a1 = if a_norm > 1.0e-12 {
        a_dot_e1 / a_norm
    } else {
        0.0
    };
    let u_a2 = if a_norm > 1.0e-12 {
        a_dot_e2 / a_norm
    } else {
        0.0
    };
    let scale_r = m_sqrt(r / (r + 2.0));

    let seeds = [
        (0.0, 0.0),
        (norm_d, 0.0),
        (norm_d + step_a * u_a1, step_a * u_a2),
        (scale_r * norm_d + step_a * u_a1, step_a * u_a2),
    ];

    for &(s1, s2) in &seeds {
        let mut c1 = s1;
        let mut c2 = if d == 2 { s2 } else { 0.0 };
        let (mut f, mut g1, mut g2) = eval_2d(c1, c2);
        if d == 1 {
            g2 = 0.0;
        }
        // 2x2 BFGS inverse Hessian
        let (mut h11, mut h12, mut h22) = (1.0, 0.0, 1.0);
        for _ in 0..45 {
            let gnorm = m_sqrt(g1 * g1 + g2 * g2);
            if gnorm < 1.0e-11 {
                break;
            }
            let mut d1 = -(h11 * g1 + h12 * g2);
            let mut d2 = if d == 2 { -(h12 * g1 + h22 * g2) } else { 0.0 };
            let mut slope = g1 * d1 + g2 * d2;
            if slope >= 0.0 {
                d1 = -g1;
                d2 = if d == 2 { -g2 } else { 0.0 };
                slope = -(g1 * g1 + g2 * g2);
                h11 = 1.0;
                h12 = 0.0;
                h22 = 1.0;
            }
            let mut alpha_ls = 1.0;
            let (mut nf, mut ng1, mut ng2) = (f, g1, g2);
            let mut accepted = false;
            for _ in 0..25 {
                let nc1 = c1 + alpha_ls * d1;
                let nc2 = c2 + alpha_ls * d2;
                let (tf, tg1, tg2) = eval_2d(nc1, nc2);
                if tf.is_finite() && tf <= f + 1.0e-4 * alpha_ls * slope {
                    nf = tf;
                    ng1 = tg1;
                    ng2 = if d == 2 { tg2 } else { 0.0 };
                    accepted = true;
                    break;
                }
                alpha_ls *= 0.5;
            }
            if !accepted {
                break;
            }
            let sc1 = alpha_ls * d1;
            let sc2 = alpha_ls * d2;
            let y1 = ng1 - g1;
            let y2 = ng2 - g2;
            let sy = sc1 * y1 + sc2 * y2;
            c1 += sc1;
            c2 += sc2;
            f = nf;
            g1 = ng1;
            g2 = ng2;
            if sy > 1.0e-14 {
                let rho = 1.0 / sy;
                let hy1 = h11 * y1 + h12 * y2;
                let hy2 = h12 * y1 + h22 * y2;
                let yhy = y1 * hy1 + y2 * hy2;
                let fac = rho * (1.0 + rho * yhy);
                h11 = h11 + fac * sc1 * sc1 - rho * (hy1 * sc1 + sc1 * hy1);
                h12 = h12 + fac * sc1 * sc2 - rho * (hy1 * sc2 + sc1 * hy2);
                h22 = h22 + fac * sc2 * sc2 - rho * (hy2 * sc2 + sc2 * hy2);
            }
        }
        let l_cand = -f;
        if l_cand > best_l {
            best_l = l_cand;
            for k in 0..p {
                best_y[k] = c1 * e1[k] + c2 * e2[k];
            }
        }
    }

    // Check y_delta candidate explicitly
    let l_delta = -eval_2d(norm_d, 0.0).0;
    if l_delta > best_l {
        best_l = l_delta;
        best_y[..p].copy_from_slice(&y_delta[..p]);
    }
    (best_y, best_l)
}
