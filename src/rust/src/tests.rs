use super::*;
use crate::loglik::loglik_weighted_family_grad;
use crate::math::{qbeta_sym, reg_inc_beta_sym};

#[test]
fn qbeta_sym_inverts_cdf() {
    for &a in &[0.5, 1.0, 1.5, 2.5, 5.0] {
        for &u in &[0.01, 0.15, 0.35, 0.5, 0.72, 0.99] {
            let x = qbeta_sym(u, a);
            let cdf = reg_inc_beta_sym(x, a);
            assert!((cdf - u).abs() < 1e-12, "a={a} u={u} x={x} cdf={cdf}");
        }
    }
}

#[test]
fn cvine_cholesky_produces_valid_correlation_cholesky() {
    let v = [0.3, -0.4, 0.7, 0.2, -0.5, 0.1];
    let d = 4;
    let mut l = [0.0f64; 16];
    assert!(cvine_cholesky(&v, d, 1.5, &mut l));
    for i in 0..d {
        let mut row_norm_sq = 0.0;
        for j in 0..d {
            if j > i {
                assert_eq!(l[i * d + j], 0.0);
            }
            row_norm_sq += l[i * d + j] * l[i * d + j];
        }
        assert!((row_norm_sq - 1.0).abs() < 1e-12);
    }
}

#[test]
fn weighted_analytic_grad_matches_central_fd() {
    let occ = [0.1, 0.2, -0.3, 0.4, 0.5, -0.1, 0.0, 0.3];
    let den = [
        -1.0, -1.0, 1.0, 1.0, 0.2, -0.4, -0.3, 0.6, 0.8, -0.7, 0.0, 0.0,
    ];
    let w_occ = [0.25, 0.30, 0.22, 0.28];
    let w_den = [0.05, 0.08, 0.27, 0.21, 0.12, 0.32];
    let theta = [0.12, 0.15, -0.2, -0.1, 0.3];
    let mu_c = [0.05, 0.1];
    let ls_c = [-0.3, -0.2];
    let pp = PriorParams {
        mu_center: &mu_c,
        mu_lambda: 0.5,
        log_sigma_center: &ls_c,
        log_sigma_lambda: 0.8,
        alpha_lambda: 0.0,
        ..PriorParams::none()
    };
    let mut a_buf = [0.0f64; 6];
    let mut g_ana = [0.0f64; 5];
    let f0 = loglik_weighted_family_grad(
        &theta, &occ, 4, &den, 6, &w_occ, &w_den, 2, 1.0, true, &pp, 1e-6, 1e-8, &mut a_buf,
        &mut g_ana,
    );
    assert!(f0.is_finite());

    let mut th_p = theta;
    for k in 0..5 {
        let eps = 1e-6;
        th_p[k] = theta[k] + eps;
        let fp = loglik_weighted_family(
            &th_p, &occ, 4, &den, 6, &w_occ, &w_den, 2, 1.0, true, &pp, &mut a_buf,
        );
        th_p[k] = theta[k] - eps;
        let fm = loglik_weighted_family(
            &th_p, &occ, 4, &den, 6, &w_occ, &w_den, 2, 1.0, true, &pp, &mut a_buf,
        );
        th_p[k] = theta[k];
        let g_fd = (fp - fm) / (2.0 * eps);
        assert!(
            (g_ana[k] - g_fd).abs() < 1e-6,
            "k={k} ana={} fd={g_fd}",
            g_ana[k]
        );
    }
}

#[test]
fn log_pnorm_accuracy_and_deep_tail() {
    use crate::math::log_pnorm;
    assert!((log_pnorm(0.0) - (-core::f64::consts::LN_2)).abs() < 1e-15);
    assert!(log_pnorm(5.0) < 0.0 && log_pnorm(5.0) > -1e-6);
    let at_m10 = log_pnorm(-10.0);
    let just_below = log_pnorm(-10.0001);
    assert!(at_m10.is_finite() && (at_m10 - just_below).abs() < 2e-3);
    let deep = log_pnorm(-50.0);
    assert!(deep.is_finite() && deep < -1250.0);
}

#[test]
fn skew_t_approaches_skew_normal_for_large_df() {
    let occ = [0.1, -0.2, 0.3, 0.4, -0.5, 0.2];
    let theta_a = [0.0, 0.1, -0.2, 0.1, 0.2, 0.5, -0.3];
    let theta_b = [0.2, -0.1, 0.0, 0.2, -0.1, 0.4, 0.2];
    let mut theta_at = [0.0f64; 8];
    theta_at[..7].copy_from_slice(&theta_a);
    theta_at[7] = (80.0f64).ln();
    let mut theta_bt = [0.0f64; 8];
    theta_bt[..7].copy_from_slice(&theta_b);
    theta_bt[7] = (80.0f64).ln();

    let pp = PriorParams::none();
    let d_sn = loglik_skew_normal(&theta_a, &occ, 3, 2, 1.0, &pp)
        - loglik_skew_normal(&theta_b, &occ, 3, 2, 1.0, &pp);
    let d_st = loglik_skew_t(&theta_at, &occ, 3, 2, 1.0, &pp)
        - loglik_skew_t(&theta_bt, &occ, 3, 2, 1.0, &pp);
    assert!((d_sn - d_st).abs() < 0.05, "d_sn={d_sn} d_st={d_st}");
}

#[test]
fn ncst_zero_xi_matches_centered_skew_t() {
    let occ = [0.3, -0.4, 0.7, 0.1, -0.2, 0.6];
    let theta = [0.0, 0.0, -0.1, 0.2, 0.3, 0.8, -0.5, 8.0f64.ln()];
    let pp = PriorParams::none();
    let f_st = loglik_skew_t(&theta, &occ, 3, 2, 1.0, &pp);
    let f_ncst = loglik_ncst(&theta, &occ, 3, 2, 1.0, &pp);
    assert!((f_st - f_ncst).abs() < 1e-9, "f_st={f_st} f_ncst={f_ncst}");
}

#[test]
fn sobol_polynomials_are_primitive_and_distinct() {
    use crate::sobol::{is_primitive_gf2, SOBOL_PARAMS};
    for (i, &(s, a, m_init)) in SOBOL_PARAMS.iter().enumerate() {
        assert!(is_primitive_gf2(s, a), "entry {i} ({s}, {a}) not primitive");
        for (k, &m) in m_init.iter().enumerate().take(s as usize) {
            assert!(m % 2 == 1 && (m as u32) < (1u32 << (k + 1)));
        }
        for &(s2, a2, _) in &SOBOL_PARAMS[(i + 1)..] {
            assert!((s, a) != (s2, a2), "duplicate ({s}, {a})");
        }
    }
}

#[test]
fn sobol_points_are_interior_and_low_discrepancy() {
    let lower = [-2.0, 10.0];
    let upper = [4.0, 20.0];
    let n = 1024;
    let mut out = [0.0f64; 2048];
    assert!(sobol_fill_colmajor(n, 2, &lower, &upper, 1, &mut out));
    assert!((out[0] - 1.0).abs() < 1e-12);
    assert!((out[n] - 15.0).abs() < 1e-12);
    let mut q1 = 0usize;
    for i in 0..n {
        let x = out[i];
        let y = out[n + i];
        assert!(x > lower[0] && x < upper[0]);
        assert!(y > lower[1] && y < upper[1]);
        if x < 1.0 && y < 15.0 {
            q1 += 1;
        }
    }
    let prop = (q1 as f64) / (n as f64);
    assert!((prop - 0.25).abs() < 0.01, "quadrant prop={prop}");
}

#[test]
fn closed_form_skew_t_and_saddlepoint_ncst_match_gl32_and_large_r() {
    use crate::loglik_skew::{log_ncst_integral_gl32, log_skew_t_integral_gl32};
    use crate::quadrature::{log_ncst_saddlepoint_and_grads, log_skew_t_exact_and_grads};

    for &r in &[2.5, 8.0, 40.0] {
        for &z in &[-4.0, -0.5, 0.0, 1.5, 6.0] {
            let exact = log_skew_t_exact_and_grads(1.7, z, r, 3).0;
            let gl32 = log_skew_t_integral_gl32(1.7, z, r, 3);
            let tol = if r < 5.0 {
                2e-3
            } else if r < 20.0 {
                1e-6
            } else {
                1e-8
            };
            assert!(
                (exact - gl32).abs() < tol,
                "st r={r} z={z} exact={exact} gl32={gl32}"
            );
        }
        for &cross in &[-0.8, 0.0, 1.1] {
            let sp = log_ncst_saddlepoint_and_grads(1.5, cross, 0.9, 0.4, -0.3, r, 3, false).0;
            let gl32 = log_ncst_integral_gl32(1.5, cross, 0.9, 0.4, -0.3, r, 3);
            let tol = if r < 5.0 {
                5e-4
            } else if r < 20.0 {
                1e-6
            } else {
                1e-8
            };
            assert!(
                (sp - gl32).abs() < tol,
                "ncst r={r} cross={cross} sp={sp} gl32={gl32}"
            );
        }
    }
    // Large r where GL32 breaks down
    let st_big = log_skew_t_exact_and_grads(1.2, -2.5, 5000.0, 3);
    assert!(
        st_big.0.is_finite()
            && st_big.1.is_finite()
            && st_big.2.is_finite()
            && st_big.3.is_finite()
    );
    let ncst_big = log_ncst_saddlepoint_and_grads(2.0, -0.5, 1.0, 0.3, -0.2, 5000.0, 3, true);
    assert!(ncst_big.0.is_finite() && ncst_big.1.is_finite() && ncst_big.6.is_finite());
}

#[test]
fn analytic_one_pass_grad_matches_fd_all_10_families() {
    let p = 3usize;
    let n_occ = 4usize;
    let n_den = 5usize;
    let occ = [
        0.1, 0.2, -0.3, 0.4, 0.5, -0.1, 0.0, 0.3, 0.2, -0.2, 0.1, 0.4,
    ];
    let den = [
        -1.0, -0.8, 0.5, 0.9, 0.2, -0.4, -0.3, 0.6, 0.7, 0.8, -0.7, 0.1, 0.0, 0.2, -0.2,
    ];
    let w_occ = [0.25, 0.30, 0.22, 0.28];
    let w_den = [0.05, 0.08, 0.27, 0.21, 0.15];
    let mu_c = [0.05, 0.1, -0.1];
    let ls_c = [-0.3, -0.2, -0.1];
    let pp = PriorParams {
        mu_center: &mu_c,
        mu_lambda: 0.4,
        log_sigma_center: &ls_c,
        log_sigma_lambda: 0.6,
        v_lambda: 0.2,
        alpha_lambda: 0.3,
        log_r_center: core::f64::consts::LN_10,
        log_r_lambda: 0.15,
        beta_lambda: 0.25,
        delta_lambda: 0.5,
    };
    let th_base = [
        0.12, 0.15, -0.05, -0.2, -0.1, 0.05, 0.3, -0.2, 0.15, 0.6, -0.4, 0.3, -0.25, 0.2, -0.15,
        0.1,
    ];
    let mut a_buf = [0.0f64; 5];
    let mut g_ana = [0.0f64; 16];

    for lik_kind in 0..=13 {
        let n_theta = match lik_kind {
            0..=3 => 9,
            4 | 5 => 12,
            6..=11 => 13,
            _ => 16,
        };
        let th = &th_base[..n_theta];
        let f0 = eval_loglik_and_grad_analytic(
            lik_kind,
            th,
            &occ,
            n_occ,
            &den,
            n_den,
            &w_occ,
            &w_den,
            p,
            1.2,
            &pp,
            &mut a_buf,
            &mut g_ana[..n_theta],
        );
        assert!(f0.is_finite(), "lik_kind={lik_kind}");

        let mut th_p = [0.0f64; 16];
        th_p[..n_theta].copy_from_slice(th);
        for k in 0..n_theta {
            let eps = 1e-6;
            th_p[k] = th[k] + eps;
            let fp = eval_loglik_and_grad_analytic(
                lik_kind,
                &th_p[..n_theta],
                &occ,
                n_occ,
                &den,
                n_den,
                &w_occ,
                &w_den,
                p,
                1.2,
                &pp,
                &mut a_buf,
                &mut [0.0; 16][..n_theta],
            );
            th_p[k] = th[k] - eps;
            let fm = eval_loglik_and_grad_analytic(
                lik_kind,
                &th_p[..n_theta],
                &occ,
                n_occ,
                &den,
                n_den,
                &w_occ,
                &w_den,
                p,
                1.2,
                &pp,
                &mut a_buf,
                &mut [0.0; 16][..n_theta],
            );
            th_p[k] = th[k];
            let g_fd = (fp - fm) / (2.0 * eps);
            let tol = 5e-6 * g_fd.abs().max(1.0);
            assert!(
                (g_ana[k] - g_fd).abs() < tol,
                "lik_kind={lik_kind} k={k} ana={} fd={g_fd}",
                g_ana[k]
            );
        }
    }
}

#[test]
fn pure_no_std_lgamma_matches_exact_values() {
    use crate::math::m_lgamma;
    let cases = [
        (0.01_f64, 4.599479878042022_f64),
        (0.02, 3.900804516098376),
        (0.25, 1.2880225246980774),
        (0.5, 0.5723649429247001),
        (1.0, 0.0),
        (1.0 + 1e-10, -5.7721605274952404e-11),
        (1.5, -0.12078223763524522),
        (2.0, 0.0),
        (2.5, 0.2846828704729192),
        (10.0, 12.801827480081469),
        (50.0, 144.56574394634487),
        (50000.0, 490984.4232715718),
    ];
    for &(x, ref_val) in &cases {
        let got = m_lgamma(x);
        let tol = 1e-13 * ref_val.abs().max(1e-2);
        assert!((got - ref_val).abs() < tol, "x={x} got={got} ref={ref_val}");
    }
}

#[test]
fn power_exp_skew_nests_skew_normal_and_handles_q_zero() {
    use crate::loglik_gen::{grad_power_exp_skew_family, loglik_power_exp_skew_family};
    use crate::loglik_skew::loglik_skew_normal;
    let occ = [0.1, 0.2, -0.3, 0.4, 0.5, -0.1];
    let pp = PriorParams::none();
    let th_sn = [0.1, 0.2, -0.2, -0.1, 0.3, 0.7, -0.4];
    let mut th_pe = [0.0; 8];
    th_pe[..7].copy_from_slice(&th_sn);
    th_pe[7] = -core::f64::consts::LN_2; // beta = 1.0

    let f_sn = loglik_skew_normal(&th_sn, &occ, 3, 2, 1.0, &pp);
    let mut ab = [0.0; 1];
    let f_pe = loglik_power_exp_skew_family(
        &th_pe,
        &occ,
        3,
        &[],
        0,
        &[],
        &[],
        2,
        1.0,
        false,
        &pp,
        &mut ab,
    );
    assert!((f_sn - f_pe).abs() < 1e-13, "f_sn={f_sn} f_pe={f_pe}");

    // q == 0 (exact x == mu) with beta = 0.6 < 1 must yield finite gradient with zero NaNs
    let mut th_cusp = th_pe;
    th_cusp[0] = 0.1;
    th_cusp[1] = 0.2; // matches occ[0]
    th_cusp[7] = -2.3025850929940455_f64; // beta = 0.6
    let mut g = [0.0; 8];
    let fc = grad_power_exp_skew_family(
        &th_cusp,
        &occ,
        3,
        &[],
        0,
        &[],
        &[],
        2,
        1.0,
        false,
        &pp,
        &mut ab,
        &mut g,
    );
    assert!(fc.is_finite());
    assert!(g.iter().all(|v| v.is_finite()), "g={g:?}");
}

#[test]
fn shifted_ncst_nests_ncst_and_skew_t_and_is_translation_equivariant() {
    use crate::loglik_gen::loglik_shifted_ncst_family;
    use crate::loglik_skew::{loglik_ncst, loglik_skew_t};
    let occ = [0.1, 0.2, -0.3, 0.4, 0.5, -0.1];
    let pp = PriorParams::none();
    let mut ab = [0.0; 1];

    // Nesting ncst: mu = 0, delta_tilde = xi / sigma
    let th_ncst = [0.25, -0.15, -0.2, -0.1, 0.3, 0.7, -0.4, 1.5];
    let s1 = (-0.2_f64).exp();
    let s2 = (-0.1_f64).exp();
    let th_sncst = [
        0.0,
        0.0,
        -0.2,
        -0.1,
        0.3,
        0.7,
        -0.4,
        1.5,
        0.25 / s1,
        -0.15 / s2,
    ];
    let f_ncst = loglik_ncst(&th_ncst, &occ, 3, 2, 1.0, &pp);
    let f_sncst = loglik_shifted_ncst_family(
        &th_sncst,
        &occ,
        3,
        &[],
        0,
        &[],
        &[],
        2,
        1.0,
        false,
        &pp,
        &mut ab,
    );
    assert!(
        (f_ncst - f_sncst).abs() < 1e-13,
        "f_ncst={f_ncst} f_sncst={f_sncst}"
    );

    // Nesting skew_t: delta_tilde = 0
    let th_st = [0.25, -0.15, -0.2, -0.1, 0.3, 0.7, -0.4, 1.5];
    let th_sncst_0 = [0.25, -0.15, -0.2, -0.1, 0.3, 0.7, -0.4, 1.5, 0.0, 0.0];
    let f_st = loglik_skew_t(&th_st, &occ, 3, 2, 1.0, &pp);
    let f_sncst_0 = loglik_shifted_ncst_family(
        &th_sncst_0,
        &occ,
        3,
        &[],
        0,
        &[],
        &[],
        2,
        1.0,
        false,
        &pp,
        &mut ab,
    );
    assert!(
        (f_st - f_sncst_0).abs() < 1e-9,
        "f_st={f_st} f_sncst_0={f_sncst_0}"
    );

    // Translation equivariance: occ + c, mu + c
    let c = [273.15, -10.5];
    let occ_shift = [
        occ[0] + c[0],
        occ[1] + c[1],
        occ[2] + c[0],
        occ[3] + c[1],
        occ[4] + c[0],
        occ[5] + c[1],
    ];
    let mut th_shift = th_sncst;
    th_shift[0] += c[0];
    th_shift[1] += c[1];
    let f_shift = loglik_shifted_ncst_family(
        &th_shift,
        &occ_shift,
        3,
        &[],
        0,
        &[],
        &[],
        2,
        1.0,
        false,
        &pp,
        &mut ab,
    );
    assert!(
        (f_sncst - f_shift).abs() < 1e-12,
        "f_sncst={f_sncst} f_shift={f_shift}"
    );
}

#[test]
fn asymmetric_suitability_mode_normalized_in_unit_interval() {
    use crate::math::log_pnorm_and_ratio;
    use crate::simd_math::log_pnorm_val_f64;
    use crate::suitability::PreparedSuitability;
    for k in -40..=40 {
        let z = k as f64;
        let a = log_pnorm_and_ratio(z).0;
        let b = log_pnorm_val_f64(z);
        assert!(
            (a - b).abs() < 1e-11 * a.abs().max(1.0),
            "z={z} a={a} b={b}"
        );
    }

    let mu = [1.0, -0.5];
    let l_inv = [1.0, -0.3, 0.0, 1.2]; // col-major lower triangular
    let alpha = [2.5, -1.2];
    let delta = [0.4, -0.3];
    for &(kind, r, beta) in &[(1, 1.0, 1.0), (2, 4.0, 1.0), (3, 1.0, 0.7), (4, 5.0, 1.0)] {
        let plan =
            PreparedSuitability::new(2, kind, 0, false, &mu, &l_inv, &alpha, r, beta, &delta)
                .expect("plan");
        let env = [
            plan.x_mode[0],
            0.0,
            1.0,
            2.0,
            -1.0,
            plan.x_mode[1],
            0.0,
            -0.5,
            1.0,
            2.0,
        ];
        let mut out = [0.0; 5];
        plan.eval_range(&env, 5, 0, 5, f64::NAN, &mut out);
        assert!(
            (out[0] - 1.0).abs() < 1e-11,
            "kind={kind} mode_val={}",
            out[0]
        );
        assert!(
            out.iter().all(|&v| v > 0.0 && v <= 1.0 + 1e-14),
            "kind={kind} out={out:?}"
        );
    }
}

#[test]
fn cvine_cholesky_vjp_matches_central_fd_across_dims() {
    use crate::cvine::{cvine_cholesky, cvine_cholesky_vjp};
    for &d in &[2usize, 4, 7] {
        let m = d * (d - 1) / 2;
        for &eta in &[0.5_f64, 1.5, 4.0] {
            let mut v = vec![0.0_f64; m];
            for (i, vi) in v.iter_mut().enumerate() {
                *vi = 0.25 * ((i as f64) * 0.7 - 0.5).sin();
            }
            let mut l_bar = vec![0.0_f64; d * d];
            for r in 0..d {
                for c in 0..=r {
                    l_bar[r * d + c] = 0.1 * ((r * d + c + 1) as f64).cos();
                }
            }
            let mut v_bar = vec![0.0_f64; m];
            assert!(cvine_cholesky_vjp(&v, d, eta, &l_bar, &mut v_bar));

            let eps = 1e-6;
            let mut v_p = v.clone();
            let mut l_p = vec![0.0_f64; d * d];
            let mut l_m = vec![0.0_f64; d * d];
            for idx in 0..m {
                v_p[idx] = v[idx] + eps;
                assert!(cvine_cholesky(&v_p, d, eta, &mut l_p));
                v_p[idx] = v[idx] - eps;
                assert!(cvine_cholesky(&v_p, d, eta, &mut l_m));
                v_p[idx] = v[idx];

                let mut s_p = 0.0;
                let mut s_m = 0.0;
                for k in 0..(d * d) {
                    s_p += l_bar[k] * l_p[k];
                    s_m += l_bar[k] * l_m[k];
                }
                let fd = (s_p - s_m) / (2.0 * eps);
                assert!(
                    (v_bar[idx] - fd).abs() < 1e-7,
                    "d={d} eta={eta} idx={idx} ana={} fd={fd}",
                    v_bar[idx]
                );
            }
        }
    }
}
