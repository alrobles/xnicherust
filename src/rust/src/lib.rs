//! Pure `#![no_std]` zero-dependency ecological niche modeling kernels & C-ABI exports.

#![cfg_attr(feature = "no_std_static", no_std)]

pub mod cvine;
pub mod kde;
pub mod loglik;
pub mod loglik_grad_all;
pub mod loglik_skew;
pub mod math;
pub mod quadrature;
pub mod sobol;
pub mod suitability;

use ::core::ffi::c_void;
use ::core::slice;

use crate::cvine::cvine_cholesky;
use crate::kde::kde_gaussian;
use crate::loglik::{
    loglik_presence_only, loglik_weighted_family, PriorParams, MAX_THETA, OPTIM_PENALTY,
};
use crate::loglik_grad_all::eval_loglik_and_grad_analytic;
use crate::loglik_skew::{
    loglik_ncst, loglik_ncst_weighted, loglik_skew_normal, loglik_skew_normal_weighted,
    loglik_skew_t, loglik_skew_t_weighted, loglik_unweighted,
};
use crate::math::m_abs;
use crate::sobol::sobol_fill_colmajor;
use crate::suitability::niche_suitability_colmajor;

#[cfg(feature = "no_std_static")]
#[panic_handler]
fn panic(_info: &::core::panic::PanicInfo<'_>) -> ! {
    #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
    unsafe {
        ::core::arch::asm!("ud2", options(noreturn, nostack));
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        ::core::arch::asm!("brk #0x1", options(noreturn, nostack));
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "x86", target_arch = "aarch64")))]
    loop {
        ::core::hint::spin_loop();
    }
}

/// C-compatible context passed inside `UcminfXptrWrap.ctx` for zero-allocation BFGS.
#[repr(C)]
pub struct NicheXptrCtx {
    pub p: usize,
    pub n_occ: usize,
    pub n_den: usize,
    pub eta: f64,
    pub lik_kind: i32,  // 2 = presence_only, 1 = ip_weighted, 3 = weighted
    pub grad_mode: i32, // 0 = analytic, 1 = central, 2 = forward
    pub gradstep_rel: f64,
    pub gradstep_abs: f64,
    pub env_occ: *const f64,
    pub m_den: *const f64,
    pub w_occ: *const f64,
    pub w_den: *const f64,
    pub mu_center: *const f64,
    pub mu_lambda: f64,
    pub log_sigma_center: *const f64,
    pub log_sigma_lambda: f64,
    pub alpha_lambda: f64,
    pub a_buf: *mut f64,
    pub x_pert: *mut f64,
}

unsafe fn build_prior_params<'a>(ctx: &NicheXptrCtx) -> PriorParams<'a> {
    let mu_c = if ctx.mu_center.is_null() {
        &[]
    } else {
        unsafe { slice::from_raw_parts(ctx.mu_center, ctx.p) }
    };
    let ls_c = if ctx.log_sigma_center.is_null() {
        &[]
    } else {
        unsafe { slice::from_raw_parts(ctx.log_sigma_center, ctx.p) }
    };
    PriorParams {
        mu_center: mu_c,
        mu_lambda: ctx.mu_lambda,
        log_sigma_center: ls_c,
        log_sigma_lambda: ctx.log_sigma_lambda,
        alpha_lambda: ctx.alpha_lambda,
    }
}

fn eval_ctx_value(theta: &[f64], ctx: &NicheXptrCtx, a_buf: &mut [f64]) -> f64 {
    let env_occ = unsafe { slice::from_raw_parts(ctx.env_occ, ctx.n_occ * ctx.p) };
    let pp = unsafe { build_prior_params(ctx) };
    match ctx.lik_kind {
        2 => loglik_presence_only(theta, env_occ, ctx.n_occ, ctx.p, ctx.eta),
        4 => loglik_skew_normal(theta, env_occ, ctx.n_occ, ctx.p, ctx.eta, &pp),
        6 => loglik_skew_t(theta, env_occ, ctx.n_occ, ctx.p, ctx.eta, &pp),
        8 => loglik_ncst(theta, env_occ, ctx.n_occ, ctx.p, ctx.eta, &pp),
        0 => {
            let m_den = unsafe { slice::from_raw_parts(ctx.m_den, ctx.n_den * ctx.p) };
            loglik_unweighted(
                theta, env_occ, ctx.n_occ, m_den, ctx.n_den, ctx.p, ctx.eta, a_buf,
            )
        }
        1 | 3 | 5 | 7 | 9 => {
            let m_den = unsafe { slice::from_raw_parts(ctx.m_den, ctx.n_den * ctx.p) };
            let w_occ = unsafe { slice::from_raw_parts(ctx.w_occ, ctx.n_occ) };
            let w_den = unsafe { slice::from_raw_parts(ctx.w_den, ctx.n_den) };
            match ctx.lik_kind {
                1 | 3 => loglik_weighted_family(
                    theta,
                    env_occ,
                    ctx.n_occ,
                    m_den,
                    ctx.n_den,
                    w_occ,
                    w_den,
                    ctx.p,
                    ctx.eta,
                    ctx.lik_kind == 3,
                    &pp,
                    a_buf,
                ),
                5 => loglik_skew_normal_weighted(
                    theta, env_occ, ctx.n_occ, m_den, ctx.n_den, w_occ, w_den, ctx.p, ctx.eta, &pp,
                    a_buf,
                ),
                7 => loglik_skew_t_weighted(
                    theta, env_occ, ctx.n_occ, m_den, ctx.n_den, w_occ, w_den, ctx.p, ctx.eta, &pp,
                    a_buf,
                ),
                _ => loglik_ncst_weighted(
                    theta, env_occ, ctx.n_occ, m_den, ctx.n_den, w_occ, w_den, ctx.p, ctx.eta, &pp,
                    a_buf,
                ),
            }
        }
        _ => OPTIM_PENALTY,
    }
}

/// # Safety
/// C-ABI callback matching `ucminf_xptr_cb(int n, const double *x, double *f, double *g, void *ctx)`.
#[no_mangle]
pub unsafe extern "C" fn xnicherrust_xptr_eval(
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
    let ctx = unsafe { &*(ctx_ptr as *const NicheXptrCtx) };
    let theta = unsafe { slice::from_raw_parts(x, n_u) };
    let a_buf = if ctx.a_buf.is_null() || ctx.n_den == 0 {
        &mut []
    } else {
        unsafe { slice::from_raw_parts_mut(ctx.a_buf, ctx.n_den) }
    };

    if g.is_null() {
        unsafe {
            *f = eval_ctx_value(theta, ctx, a_buf);
        }
        return;
    }

    let g_out = unsafe { slice::from_raw_parts_mut(g, n_u) };
    if ctx.grad_mode == 0 {
        let env_occ = unsafe { slice::from_raw_parts(ctx.env_occ, ctx.n_occ * ctx.p) };
        let m_den = if ctx.m_den.is_null() || ctx.n_den == 0 {
            &[]
        } else {
            unsafe { slice::from_raw_parts(ctx.m_den, ctx.n_den * ctx.p) }
        };
        let w_occ = if ctx.w_occ.is_null() {
            &[]
        } else {
            unsafe { slice::from_raw_parts(ctx.w_occ, ctx.n_occ) }
        };
        let w_den = if ctx.w_den.is_null() || ctx.n_den == 0 {
            &[]
        } else {
            unsafe { slice::from_raw_parts(ctx.w_den, ctx.n_den) }
        };
        let pp = unsafe { build_prior_params(ctx) };
        let val = eval_loglik_and_grad_analytic(
            ctx.lik_kind,
            theta,
            env_occ,
            ctx.n_occ,
            m_den,
            ctx.n_den,
            w_occ,
            w_den,
            ctx.p,
            ctx.eta,
            &pp,
            a_buf,
            g_out,
        );
        unsafe {
            *f = val;
        }
        return;
    }

    let val = eval_ctx_value(theta, ctx, a_buf);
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
        let dx = m_abs(xi) * ctx.gradstep_rel + ctx.gradstep_abs;
        tmp[i] = xi + dx;
        let f_plus = eval_ctx_value(tmp, ctx, a_buf);
        g_out[i] = if ctx.grad_mode == 1 {
            tmp[i] = xi - dx;
            let f_minus = eval_ctx_value(tmp, ctx, a_buf);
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

/// # Safety
/// Caller must provide valid pointers matching the stated lengths.
#[no_mangle]
pub unsafe extern "C" fn xnicherrust_cvine_cholesky_c(
    v: *const f64,
    v_len: usize,
    d: usize,
    eta: f64,
    l_out: *mut f64,
) -> i32 {
    if v.is_null() || l_out.is_null() || d == 0 {
        return 0;
    }
    let vs = unsafe { slice::from_raw_parts(v, v_len) };
    let ls = unsafe { slice::from_raw_parts_mut(l_out, d * d) };
    i32::from(cvine_cholesky(vs, d, eta, ls))
}

/// # Safety
/// Caller must provide valid row-major buffers for `x` (`n_eval * p`) and `data` (`n_data * p`).
#[no_mangle]
pub unsafe extern "C" fn xnicherrust_kde_gaussian_c(
    x: *const f64,
    n_eval: usize,
    data: *const f64,
    n_data: usize,
    p: usize,
    out: *mut f64,
) -> i32 {
    if x.is_null() || data.is_null() || out.is_null() {
        return 0;
    }
    let xs = unsafe { slice::from_raw_parts(x, n_eval * p) };
    let ds = unsafe { slice::from_raw_parts(data, n_data * p) };
    let os = unsafe { slice::from_raw_parts_mut(out, n_eval) };
    i32::from(kde_gaussian(xs, n_eval, ds, n_data, p, os))
}

/// # Safety
/// Caller must provide valid column-major `env` (`n_loc * p`), `mu` (`p`), and `l_inv` (`p * p`).
#[no_mangle]
pub unsafe extern "C" fn xnicherrust_suitability_c(
    env: *const f64,
    n_loc: usize,
    p: usize,
    mu: *const f64,
    l_inv: *const f64,
    return_log: i32,
    na_value: f64,
    out: *mut f64,
) -> i32 {
    if env.is_null() || mu.is_null() || l_inv.is_null() || out.is_null() {
        return 0;
    }
    let es = unsafe { slice::from_raw_parts(env, n_loc * p) };
    let ms = unsafe { slice::from_raw_parts(mu, p) };
    let ls = unsafe { slice::from_raw_parts(l_inv, p * p) };
    let os = unsafe { slice::from_raw_parts_mut(out, n_loc) };
    i32::from(niche_suitability_colmajor(
        es,
        n_loc,
        p,
        ms,
        ls,
        return_log != 0,
        na_value,
        os,
    ))
}

/// # Safety
/// Caller must provide valid buffers for `theta`, `env_occ`, and `m_den`/`w_occ`/`w_den` when `lik_kind != 2`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn xnicherrust_eval_loglik_c(
    lik_kind: i32,
    theta: *const f64,
    n_theta: usize,
    env_occ: *const f64,
    n_occ: usize,
    m_den: *const f64,
    n_den: usize,
    w_occ: *const f64,
    w_den: *const f64,
    p: usize,
    eta: f64,
    mu_center: *const f64,
    mu_lambda: f64,
    log_sigma_center: *const f64,
    log_sigma_lambda: f64,
    alpha_lambda: f64,
    a_buf: *mut f64,
    g_out: *mut f64,
    gradstep_rel: f64,
    gradstep_abs: f64,
) -> f64 {
    if theta.is_null() || env_occ.is_null() || n_theta > MAX_THETA {
        return OPTIM_PENALTY;
    }
    let th = unsafe { slice::from_raw_parts(theta, n_theta) };
    let occ = unsafe { slice::from_raw_parts(env_occ, n_occ * p) };
    let mu_c = if mu_center.is_null() {
        &[]
    } else {
        unsafe { slice::from_raw_parts(mu_center, p) }
    };
    let ls_c = if log_sigma_center.is_null() {
        &[]
    } else {
        unsafe { slice::from_raw_parts(log_sigma_center, p) }
    };
    let pp = PriorParams {
        mu_center: mu_c,
        mu_lambda,
        log_sigma_center: ls_c,
        log_sigma_lambda,
        alpha_lambda,
    };

    let eval_one = |th_x: &[f64]| -> f64 {
        match lik_kind {
            2 => loglik_presence_only(th_x, occ, n_occ, p, eta),
            4 => loglik_skew_normal(th_x, occ, n_occ, p, eta, &pp),
            6 => loglik_skew_t(th_x, occ, n_occ, p, eta, &pp),
            8 => loglik_ncst(th_x, occ, n_occ, p, eta, &pp),
            0 => {
                if m_den.is_null() || a_buf.is_null() {
                    return OPTIM_PENALTY;
                }
                let md = unsafe { slice::from_raw_parts(m_den, n_den * p) };
                let ab = unsafe { slice::from_raw_parts_mut(a_buf, n_den) };
                loglik_unweighted(th_x, occ, n_occ, md, n_den, p, eta, ab)
            }
            1 | 3 | 5 | 7 | 9 => {
                if m_den.is_null() || w_occ.is_null() || w_den.is_null() || a_buf.is_null() {
                    return OPTIM_PENALTY;
                }
                let md = unsafe { slice::from_raw_parts(m_den, n_den * p) };
                let wo = unsafe { slice::from_raw_parts(w_occ, n_occ) };
                let wd = unsafe { slice::from_raw_parts(w_den, n_den) };
                let ab = unsafe { slice::from_raw_parts_mut(a_buf, n_den) };
                match lik_kind {
                    1 | 3 => loglik_weighted_family(
                        th_x,
                        occ,
                        n_occ,
                        md,
                        n_den,
                        wo,
                        wd,
                        p,
                        eta,
                        lik_kind == 3,
                        &pp,
                        ab,
                    ),
                    5 => loglik_skew_normal_weighted(
                        th_x, occ, n_occ, md, n_den, wo, wd, p, eta, &pp, ab,
                    ),
                    7 => {
                        loglik_skew_t_weighted(th_x, occ, n_occ, md, n_den, wo, wd, p, eta, &pp, ab)
                    }
                    _ => loglik_ncst_weighted(th_x, occ, n_occ, md, n_den, wo, wd, p, eta, &pp, ab),
                }
            }
            _ => OPTIM_PENALTY,
        }
    };

    if g_out.is_null() {
        return eval_one(th);
    }

    let go = unsafe { slice::from_raw_parts_mut(g_out, n_theta) };
    if (0..=9).contains(&lik_kind) {
        let md = if m_den.is_null() || n_den == 0 {
            &[]
        } else {
            unsafe { slice::from_raw_parts(m_den, n_den * p) }
        };
        let wo = if w_occ.is_null() {
            &[]
        } else {
            unsafe { slice::from_raw_parts(w_occ, n_occ) }
        };
        let wd = if w_den.is_null() || n_den == 0 {
            &[]
        } else {
            unsafe { slice::from_raw_parts(w_den, n_den) }
        };
        let mut local_ab = [0.0f64; 1];
        let ab = if a_buf.is_null() || n_den == 0 {
            &mut local_ab[..0]
        } else {
            unsafe { slice::from_raw_parts_mut(a_buf, n_den) }
        };
        return eval_loglik_and_grad_analytic(
            lik_kind, th, occ, n_occ, md, n_den, wo, wd, p, eta, &pp, ab, go,
        );
    }

    let _ = (gradstep_rel, gradstep_abs);
    eval_one(th)
}

/// C-ABI entrypoint: fill column-major Sobol design matrix (`nseq x dim`).
///
/// # Safety
/// `lower`, `upper` must point to `dim` doubles; `out_colmajor` must point to `nseq * dim` doubles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn xnicherrust_sobol_c(
    nseq: usize,
    dim: usize,
    lower: *const f64,
    upper: *const f64,
    skip: usize,
    out_colmajor: *mut f64,
) -> i32 {
    if dim == 0 || lower.is_null() || upper.is_null() || (nseq > 0 && out_colmajor.is_null()) {
        return 0;
    }
    let lo = unsafe { slice::from_raw_parts(lower, dim) };
    let hi = unsafe { slice::from_raw_parts(upper, dim) };
    let out = if nseq == 0 {
        &mut []
    } else {
        unsafe { slice::from_raw_parts_mut(out_colmajor, nseq * dim) }
    };
    if sobol_fill_colmajor(nseq, dim, lo, hi, skip, out) {
        1
    } else {
        0
    }
}

#[cfg(test)]
mod tests;
