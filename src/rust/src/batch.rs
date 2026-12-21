//! Thread-safe batch BFGS evaluation, penalized Hessian (`df_eff`), and chunked suitability C-ABI.

use ::core::ffi::c_void;
use ::core::slice;

use crate::loglik::{
    loglik_presence_only, loglik_weighted_family, PriorParams, MAX_THETA, OPTIM_PENALTY,
};
use crate::loglik_gen::{loglik_power_exp_skew_family, loglik_shifted_ncst_family};
use crate::loglik_grad_all::eval_loglik_and_grad_analytic;
use crate::loglik_skew::{
    loglik_ncst, loglik_ncst_weighted, loglik_skew_normal, loglik_skew_normal_weighted,
    loglik_skew_t, loglik_skew_t_weighted, loglik_unweighted,
};
use crate::math::m_abs;
use crate::suitability::PreparedSuitability;

/// Immutable shared niche optimization problem (safe to share across OpenMP threads).
#[repr(C)]
pub struct NicheProblem {
    pub p: usize,
    pub n_occ: usize,
    pub n_den: usize,
    pub eta: f64,
    pub gradstep_rel: f64,
    pub gradstep_abs: f64,
    pub lik_kind: i32,
    pub grad_mode: i32,
    pub env_occ: *const f64,
    pub m_den: *const f64,
    pub w_occ: *const f64,
    pub w_den: *const f64,
    pub mu_center: *const f64,
    pub log_sigma_center: *const f64,
    pub log_r_center: f64,
    pub mu_lambda: f64,
    pub log_sigma_lambda: f64,
    pub v_lambda: f64,
    pub alpha_lambda: f64,
    pub log_r_lambda: f64,
    pub beta_lambda: f64,
    pub delta_lambda: f64,
}

/// Private per-thread evaluation context (zero sharing across OpenMP threads).
#[repr(C)]
pub struct NicheEvalCtx {
    pub prob: *const NicheProblem,
    pub a_buf: *mut f64,
    pub x_pert: *mut f64,
}

unsafe fn build_prior_from_prob<'a>(prob: &NicheProblem) -> PriorParams<'a> {
    let mu_c = if prob.mu_center.is_null() {
        &[]
    } else {
        unsafe { slice::from_raw_parts(prob.mu_center, prob.p) }
    };
    let ls_c = if prob.log_sigma_center.is_null() {
        &[]
    } else {
        unsafe { slice::from_raw_parts(prob.log_sigma_center, prob.p) }
    };
    PriorParams {
        mu_center: mu_c,
        mu_lambda: prob.mu_lambda,
        log_sigma_center: ls_c,
        log_sigma_lambda: prob.log_sigma_lambda,
        v_lambda: prob.v_lambda,
        alpha_lambda: prob.alpha_lambda,
        log_r_center: prob.log_r_center,
        log_r_lambda: prob.log_r_lambda,
        beta_lambda: prob.beta_lambda,
        delta_lambda: prob.delta_lambda,
    }
}

pub fn eval_prob_value(theta: &[f64], prob: &NicheProblem, a_buf: &mut [f64]) -> f64 {
    let env_occ = unsafe { slice::from_raw_parts(prob.env_occ, prob.n_occ * prob.p) };
    let pp = unsafe { build_prior_from_prob(prob) };
    match prob.lik_kind {
        2 => loglik_presence_only(theta, env_occ, prob.n_occ, prob.p, prob.eta),
        4 => loglik_skew_normal(theta, env_occ, prob.n_occ, prob.p, prob.eta, &pp),
        6 => loglik_skew_t(theta, env_occ, prob.n_occ, prob.p, prob.eta, &pp),
        8 => loglik_ncst(theta, env_occ, prob.n_occ, prob.p, prob.eta, &pp),
        10 => loglik_power_exp_skew_family(
            theta,
            env_occ,
            prob.n_occ,
            &[],
            0,
            &[],
            &[],
            prob.p,
            prob.eta,
            false,
            &pp,
            a_buf,
        ),
        12 => loglik_shifted_ncst_family(
            theta,
            env_occ,
            prob.n_occ,
            &[],
            0,
            &[],
            &[],
            prob.p,
            prob.eta,
            false,
            &pp,
            a_buf,
        ),
        0 => {
            let m_den = unsafe { slice::from_raw_parts(prob.m_den, prob.n_den * prob.p) };
            loglik_unweighted(
                theta, env_occ, prob.n_occ, m_den, prob.n_den, prob.p, prob.eta, a_buf,
            )
        }
        1 | 3 | 5 | 7 | 9 | 11 | 13 => {
            let m_den = unsafe { slice::from_raw_parts(prob.m_den, prob.n_den * prob.p) };
            let w_occ = unsafe { slice::from_raw_parts(prob.w_occ, prob.n_occ) };
            let w_den = unsafe { slice::from_raw_parts(prob.w_den, prob.n_den) };
            match prob.lik_kind {
                1 | 3 => loglik_weighted_family(
                    theta,
                    env_occ,
                    prob.n_occ,
                    m_den,
                    prob.n_den,
                    w_occ,
                    w_den,
                    prob.p,
                    prob.eta,
                    prob.lik_kind == 3,
                    &pp,
                    a_buf,
                ),
                5 => loglik_skew_normal_weighted(
                    theta, env_occ, prob.n_occ, m_den, prob.n_den, w_occ, w_den, prob.p, prob.eta,
                    &pp, a_buf,
                ),
                7 => loglik_skew_t_weighted(
                    theta, env_occ, prob.n_occ, m_den, prob.n_den, w_occ, w_den, prob.p, prob.eta,
                    &pp, a_buf,
                ),
                9 => loglik_ncst_weighted(
                    theta, env_occ, prob.n_occ, m_den, prob.n_den, w_occ, w_den, prob.p, prob.eta,
                    &pp, a_buf,
                ),
                11 => loglik_power_exp_skew_family(
                    theta, env_occ, prob.n_occ, m_den, prob.n_den, w_occ, w_den, prob.p, prob.eta,
                    true, &pp, a_buf,
                ),
                _ => loglik_shifted_ncst_family(
                    theta, env_occ, prob.n_occ, m_den, prob.n_den, w_occ, w_den, prob.p, prob.eta,
                    true, &pp, a_buf,
                ),
            }
        }
        _ => OPTIM_PENALTY,
    }
}

/// # Safety
/// Re-entrant C-ABI callback for `ucminfrust_xptr_run_c` across OpenMP worker threads.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn xnicherrust_batch_eval_cb(
    n: i32,
    x: *const f64,
    f: *mut f64,
    g: *mut f64,
    ctx_ptr: *mut c_void,
) {
    if n <= 0 || x.is_null() || f.is_null() || ctx_ptr.is_null() {
        return;
    }
    let n_u = n as usize;
    let ctx = unsafe { &*(ctx_ptr as *const NicheEvalCtx) };
    if ctx.prob.is_null() {
        return;
    }
    let prob = unsafe { &*ctx.prob };
    let theta = unsafe { slice::from_raw_parts(x, n_u) };
    let a_buf = if ctx.a_buf.is_null() || prob.n_den == 0 {
        &mut []
    } else {
        unsafe { slice::from_raw_parts_mut(ctx.a_buf, prob.n_den) }
    };

    if g.is_null() {
        unsafe {
            *f = eval_prob_value(theta, prob, a_buf);
        }
        return;
    }

    let g_out = unsafe { slice::from_raw_parts_mut(g, n_u) };
    if prob.grad_mode == 0 {
        let env_occ = unsafe { slice::from_raw_parts(prob.env_occ, prob.n_occ * prob.p) };
        let m_den = if prob.m_den.is_null() || prob.n_den == 0 {
            &[]
        } else {
            unsafe { slice::from_raw_parts(prob.m_den, prob.n_den * prob.p) }
        };
        let w_occ = if prob.w_occ.is_null() {
            &[]
        } else {
            unsafe { slice::from_raw_parts(prob.w_occ, prob.n_occ) }
        };
        let w_den = if prob.w_den.is_null() || prob.n_den == 0 {
            &[]
        } else {
            unsafe { slice::from_raw_parts(prob.w_den, prob.n_den) }
        };
        let pp = unsafe { build_prior_from_prob(prob) };
        let val = eval_loglik_and_grad_analytic(
            prob.lik_kind,
            theta,
            env_occ,
            prob.n_occ,
            m_den,
            prob.n_den,
            w_occ,
            w_den,
            prob.p,
            prob.eta,
            &pp,
            a_buf,
            g_out,
        );
        unsafe {
            *f = val;
        }
        return;
    }

    let val = eval_prob_value(theta, prob, a_buf);
    unsafe {
        *f = val;
    }
    if !val.is_finite() || val >= OPTIM_PENALTY * 0.5 || ctx.x_pert.is_null() {
        for gi in g_out.iter_mut() {
            *gi = 0.0;
        }
        return;
    }
    let tmp = unsafe { slice::from_raw_parts_mut(ctx.x_pert, n_u) };
    tmp.copy_from_slice(theta);
    for i in 0..n_u {
        let xi = theta[i];
        let dx = m_abs(xi) * prob.gradstep_rel + prob.gradstep_abs;
        tmp[i] = xi + dx;
        let f_plus = eval_prob_value(tmp, prob, a_buf);
        g_out[i] = if prob.grad_mode == 1 {
            tmp[i] = xi - dx;
            let f_minus = eval_prob_value(tmp, prob, a_buf);
            (f_plus - f_minus) / (2.0 * dx)
        } else {
            (f_plus - val) / dx
        };
        tmp[i] = xi;
        if !g_out[i].is_finite() {
            g_out[i] = 0.0;
        }
    }
}

/// Evaluate penalized NLL value directly from `NicheProblem` (e.g. CV test-fold scoring).
///
/// # Safety
/// Caller must provide valid `prob` and `theta[..n_theta]`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn xnicherrust_eval_prob_c(
    prob: *const NicheProblem,
    theta: *const f64,
    n_theta: usize,
    a_buf: *mut f64,
) -> f64 {
    if prob.is_null() || theta.is_null() || n_theta > MAX_THETA {
        return OPTIM_PENALTY;
    }
    let pr = unsafe { &*prob };
    let th = unsafe { slice::from_raw_parts(theta, n_theta) };
    let ab = if a_buf.is_null() || pr.n_den == 0 {
        &mut []
    } else {
        unsafe { slice::from_raw_parts_mut(a_buf, pr.n_den) }
    };
    eval_prob_value(th, pr, ab)
}

/// Compute symmetrized penalized Hessian `H_pen` (`n_theta x n_theta`) via central FD of 1-pass analytic gradients.
///
/// # Safety
/// Caller must provide valid `prob`, `theta[..n_theta]`, `a_buf[..n_den]`, and `h_out[..n_theta*n_theta]`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn xnicherrust_pen_hessian_c(
    prob: *const NicheProblem,
    theta: *const f64,
    n_theta: usize,
    a_buf: *mut f64,
    h_out: *mut f64,
) -> i32 {
    if prob.is_null() || theta.is_null() || h_out.is_null() || n_theta == 0 || n_theta > MAX_THETA {
        return 0;
    }
    let pr = unsafe { &*prob };
    let th = unsafe { slice::from_raw_parts(theta, n_theta) };
    let h_mat = unsafe { slice::from_raw_parts_mut(h_out, n_theta * n_theta) };
    let env_occ = unsafe { slice::from_raw_parts(pr.env_occ, pr.n_occ * pr.p) };
    let m_den = if pr.m_den.is_null() || pr.n_den == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(pr.m_den, pr.n_den * pr.p) }
    };
    let w_occ = if pr.w_occ.is_null() {
        &[]
    } else {
        unsafe { slice::from_raw_parts(pr.w_occ, pr.n_occ) }
    };
    let w_den = if pr.w_den.is_null() || pr.n_den == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(pr.w_den, pr.n_den) }
    };
    let mut local_ab = [0.0f64; 1];
    let ab = if a_buf.is_null() || pr.n_den == 0 {
        &mut local_ab[..0]
    } else {
        unsafe { slice::from_raw_parts_mut(a_buf, pr.n_den) }
    };
    let pp = unsafe { build_prior_from_prob(pr) };

    let mut th_p = [0.0f64; MAX_THETA];
    th_p[..n_theta].copy_from_slice(th);
    let mut gp = [0.0f64; MAX_THETA];
    let mut gm = [0.0f64; MAX_THETA];

    for j in 0..n_theta {
        let xj = th[j];
        let hj = (1.0e-5 * m_abs(xj)).max(1.0e-7);
        th_p[j] = xj + hj;
        let fp = eval_loglik_and_grad_analytic(
            pr.lik_kind,
            &th_p[..n_theta],
            env_occ,
            pr.n_occ,
            m_den,
            pr.n_den,
            w_occ,
            w_den,
            pr.p,
            pr.eta,
            &pp,
            ab,
            &mut gp[..n_theta],
        );
        th_p[j] = xj - hj;
        let fm = eval_loglik_and_grad_analytic(
            pr.lik_kind,
            &th_p[..n_theta],
            env_occ,
            pr.n_occ,
            m_den,
            pr.n_den,
            w_occ,
            w_den,
            pr.p,
            pr.eta,
            &pp,
            ab,
            &mut gm[..n_theta],
        );
        th_p[j] = xj;
        if !fp.is_finite()
            || !fm.is_finite()
            || fp >= OPTIM_PENALTY * 0.5
            || fm >= OPTIM_PENALTY * 0.5
        {
            for v in h_mat.iter_mut() {
                *v = f64::NAN;
            }
            return 0;
        }
        let inv_2h = 0.5 / hj;
        for i in 0..n_theta {
            h_mat[i + n_theta * j] = (gp[i] - gm[i]) * inv_2h;
        }
    }
    for i in 0..n_theta {
        for j in (i + 1)..n_theta {
            let avg = 0.5 * (h_mat[i + n_theta * j] + h_mat[j + n_theta * i]);
            h_mat[i + n_theta * j] = avg;
            h_mat[j + n_theta * i] = avg;
        }
    }
    1
}

/// Byte size (with 8-byte alignment) of `PreparedSuitability` for stack/heap allocation in C.
#[unsafe(no_mangle)]
pub extern "C" fn xnicherrust_suitability_plan_bytes_c() -> usize {
    ::core::mem::size_of::<PreparedSuitability>()
}

/// Prepare a `PreparedSuitability` plan in caller-provided buffer `plan_buf` and optionally return mode.
///
/// # Safety
/// Caller must provide valid `plan_buf` of at least `xnicherrust_suitability_plan_bytes_c()` bytes.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn xnicherrust_suitability_prepare_c(
    plan_buf: *mut c_void,
    p: usize,
    kind_code: i32,
    proj_type: i32,
    return_log: i32,
    mu: *const f64,
    l_inv: *const f64,
    alpha: *const f64,
    r: f64,
    beta: f64,
    delta: *const f64,
    mode_out: *mut f64,
    l_mode_out: *mut f64,
) -> i32 {
    if plan_buf.is_null() || mu.is_null() || l_inv.is_null() {
        return 0;
    }
    let ms = unsafe { slice::from_raw_parts(mu, p) };
    let ls = unsafe { slice::from_raw_parts(l_inv, p * p) };
    let al = if alpha.is_null() {
        &[]
    } else {
        unsafe { slice::from_raw_parts(alpha, p) }
    };
    let dl = if delta.is_null() {
        &[]
    } else {
        unsafe { slice::from_raw_parts(delta, p) }
    };
    let Some(plan) = PreparedSuitability::new(
        p,
        kind_code,
        proj_type,
        return_log != 0,
        ms,
        ls,
        al,
        r,
        beta,
        dl,
    ) else {
        return 0;
    };
    unsafe {
        (plan_buf as *mut PreparedSuitability).write(plan);
    }
    if !mode_out.is_null() {
        let mo = unsafe { slice::from_raw_parts_mut(mode_out, p) };
        mo.copy_from_slice(&plan.x_mode[..p]);
    }
    if !l_mode_out.is_null() {
        unsafe {
            *l_mode_out = plan.l_mode;
        }
    }
    1
}

/// Evaluate a contiguous pixel range `[start .. start + count)` from a prepared plan (OpenMP-safe).
///
/// # Safety
/// Caller must provide valid `plan_buf`, `env`, and `out[..count]`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn xnicherrust_suitability_eval_range_c(
    plan_buf: *const c_void,
    env: *const f64,
    n_loc: usize,
    start: usize,
    count: usize,
    na_value: f64,
    out: *mut f64,
) -> i32 {
    if plan_buf.is_null() || env.is_null() || out.is_null() {
        return 0;
    }
    let plan = unsafe { &*(plan_buf as *const PreparedSuitability) };
    if start + count > n_loc {
        return 0;
    }
    let es = unsafe { slice::from_raw_parts(env, n_loc * plan.p) };
    let os = unsafe { slice::from_raw_parts_mut(out, count) };
    plan.eval_range(es, n_loc, start, count, na_value, os);
    1
}
