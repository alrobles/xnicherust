//! Unified forward transform and fast vectorized batch LKJ samplers.

use crate::cvine::cvine_cholesky_into;
use crate::density::chol_to_corr;
use crate::onion::onion_cholesky_into;
use crate::special::Xoshiro256ss;
use crate::{LkjError, LkjLink, LkjMethod, MatrixOrder, mat_idx, validate_d_eta};

/// Single LKJ correlation sample with Cholesky factor and log determinant.
#[derive(Debug, Clone)]
pub struct LkjSample {
    pub dim: usize,
    pub cor: Vec<f64>,
    pub cholesky: Vec<f64>,
    pub log_det: f64,
}

/// Deterministic bijection from unconstrained vector `v` to Cholesky `L` or correlation `R`.
pub fn lkj_transform(
    v: &[f64],
    d: usize,
    eta: f64,
    method: LkjMethod,
    link: LkjLink,
    want_corr: bool,
    order: MatrixOrder,
) -> Result<Vec<f64>, LkjError> {
    let mut l = vec![0.0_f64; d * d];
    match method {
        LkjMethod::CVine => cvine_cholesky_into(v, d, eta, link, order, &mut l)?,
        LkjMethod::Onion => onion_cholesky_into(v, d, eta, order, &mut l)?,
    }
    if !want_corr {
        return Ok(l);
    }
    let mut r = vec![0.0_f64; d * d];
    chol_to_corr(&l, d, order, &mut r)?;
    Ok(r)
}

struct SampleScratch {
    s_rem: Vec<f64>,
    z_buf: Vec<f64>,
}

fn sample_one_chol(
    rng: &mut Xoshiro256ss,
    d: usize,
    eta: f64,
    method: LkjMethod,
    order: MatrixOrder,
    l_out: &mut [f64],
    scratch: &mut SampleScratch,
) -> f64 {
    let s_rem = &mut scratch.s_rem;
    let z_buf = &mut scratch.z_buf;
    l_out.fill(0.0);
    if d == 1 {
        l_out[0] = 1.0;
        return 0.0;
    }
    let mut log_det = 0.0_f64;
    match method {
        LkjMethod::CVine => {
            s_rem[..d].fill(1.0);
            for k in 0..(d - 1) {
                let phi_k = eta + 0.5 * ((d - k - 2) as f64);
                l_out[mat_idx(k, k, d, order)] = s_rem[k].sqrt();
                for j in (k + 1)..d {
                    let pi = (2.0 * rng.beta(phi_k, phi_k) - 1.0).clamp(-1.0 + 1e-15, 1.0 - 1e-15);
                    l_out[mat_idx(j, k, d, order)] = pi * s_rem[j].sqrt();
                    let one_m = (1.0 - pi * pi).max(1.0e-300);
                    s_rem[j] *= one_m;
                    log_det += one_m.ln();
                }
            }
            l_out[mat_idx(d - 1, d - 1, d, order)] = s_rem[d - 1].sqrt();
        }
        LkjMethod::Onion => {
            l_out[mat_idx(0, 0, d, order)] = 1.0;
            let mut beta = eta + 0.5 * ((d - 2) as f64);
            let r12 = (2.0 * rng.beta(beta, beta) - 1.0).clamp(-1.0 + 1e-15, 1.0 - 1e-15);
            let one_m = (1.0 - r12 * r12).max(1.0e-300);
            l_out[mat_idx(1, 0, d, order)] = r12;
            l_out[mat_idx(1, 1, d, order)] = one_m.sqrt();
            log_det += one_m.ln();

            for k in 2..d {
                beta -= 0.5;
                let y = rng.beta(0.5 * (k as f64), beta);
                let mut norm2 = 0.0_f64;
                for zi in z_buf[..k].iter_mut() {
                    let val = rng.standard_normal();
                    *zi = val;
                    norm2 += val * val;
                }
                let scale = (y / norm2.max(1.0e-300)).sqrt();
                for (j, &zj) in z_buf[..k].iter().enumerate() {
                    l_out[mat_idx(k, j, d, order)] = scale * zj;
                }
                let rem = (1.0 - y).max(1.0e-300);
                l_out[mat_idx(k, k, d, order)] = rem.sqrt();
                log_det += rem.ln();
            }
        }
    }
    log_det
}

/// Generate `n` random `d x d` LKJ matrices (`R` or `L`) in a single contiguous buffer.
pub fn rlkj_batch(
    n: usize,
    d: usize,
    eta: f64,
    method: LkjMethod,
    want_corr: bool,
    order: MatrixOrder,
    seed: u64,
) -> Result<Vec<f64>, LkjError> {
    if n == 0 {
        return Err(LkjError::InvalidDimension);
    }
    validate_d_eta(d, eta)?;
    let block = d * d;
    let mut out = vec![0.0_f64; n * block];
    let mut rng = Xoshiro256ss::from_seed(seed ^ 0x517c_c1b7_2722_0a95);
    let mut scratch = SampleScratch {
        s_rem: vec![1.0_f64; d],
        z_buf: vec![0.0_f64; d],
    };
    let mut l_tmp = if want_corr {
        vec![0.0_f64; block]
    } else {
        Vec::new()
    };

    for i in 0..n {
        let slice = &mut out[i * block..(i + 1) * block];
        if want_corr {
            sample_one_chol(&mut rng, d, eta, method, order, &mut l_tmp, &mut scratch);
            chol_to_corr(&l_tmp, d, order, slice)?;
        } else {
            sample_one_chol(&mut rng, d, eta, method, order, slice, &mut scratch);
        }
    }
    Ok(out)
}

/// Generate a single `d x d` LKJ sample returning correlation matrix, Cholesky factor, and `log_det`.
pub fn generate_lkj_single(
    d: usize,
    eta: f64,
    method: LkjMethod,
    order: MatrixOrder,
    seed: u64,
) -> Result<LkjSample, LkjError> {
    validate_d_eta(d, eta)?;
    let block = d * d;
    let mut rng = Xoshiro256ss::from_seed(seed ^ 0x517c_c1b7_2722_0a95);
    let mut scratch = SampleScratch {
        s_rem: vec![1.0_f64; d],
        z_buf: vec![0.0_f64; d],
    };
    let mut cholesky = vec![0.0_f64; block];
    let mut cor = vec![0.0_f64; block];
    let log_det = sample_one_chol(&mut rng, d, eta, method, order, &mut cholesky, &mut scratch);
    chol_to_corr(&cholesky, d, order, &mut cor)?;
    Ok(LkjSample {
        dim: d,
        cor,
        cholesky,
        log_det,
    })
}
