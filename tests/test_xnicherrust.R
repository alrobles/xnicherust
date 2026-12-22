library(xnicherrust)

set.seed(42)

# 1. C-vine Cholesky standalone checks
for (d in c(2L, 3L, 4L)) {
  nv <- d * (d - 1L) / 2L
  v <- seq(-0.4, 0.5, length.out = nv)
  for (eta in c(1.0, 2.5)) {
    L <- cvine_cholesky(v, d, eta)
    R <- L %*% t(L)
    stopifnot(max(abs(diag(R) - 1.0)) < 1e-12)
    stopifnot(max(abs(L[upper.tri(L)])) == 0.0)
  }
}

# 2. KDE & Suitability standalone checks
X_occ <- matrix(rnorm(60, mean = 0.2, sd = 0.8), ncol = 3L)
X_den <- matrix(rnorm(120, mean = 0.0, sd = 1.4), ncol = 3L)
w_occ <- kde_gaussian(X_occ, X_den)
w_den <- kde_gaussian(X_den, X_den)
stopifnot(length(w_occ) == nrow(X_occ), all(is.finite(w_occ)), all(w_occ > 0))
stopifnot(length(w_den) == nrow(X_den), all(is.finite(w_den)), all(w_den > 0))

L_cov <- diag(c(0.8, 1.1, 0.9)) %*% cvine_cholesky(c(0.1, -0.2, 0.3), 3L, 1.0)
L_inv <- solve(L_cov)
env_vec <- as.numeric(X_occ)
env_vec[1L] <- NA_real_
suit <- niche_suitability(env_vec, c(nrow(X_occ), ncol(X_occ)), c(0.2, 0.2, 0.2), L_inv)
stopifnot(is.na(suit[1L]), all(is.finite(suit[-1L])), all(suit[-1L] > 0 & suit[-1L] <= 1.0))

# 3. Weighted likelihood + analytic gradient parity with central FD
th0 <- start_theta(X_occ)
g_res <- loglik_niche_weighted_grad(
  th0, X_occ, X_den, w_occ, w_den,
  prior_log_sigma_center = rep(-0.2, 3L), prior_log_sigma_lambda = 0.5,
  prior_mu_center = rep(0.1, 3L), prior_mu_lambda = 0.2
)
for (k in seq_along(th0)) {
  tp <- th0; tm <- th0
  tp[k] <- tp[k] + 1e-6
  tm[k] <- tm[k] - 1e-6
  fp <- loglik_niche_weighted(
    tp, X_occ, X_den, w_occ, w_den,
    prior_log_sigma_center = rep(-0.2, 3L), prior_log_sigma_lambda = 0.5,
    prior_mu_center = rep(0.1, 3L), prior_mu_lambda = 0.2
  )
  fm <- loglik_niche_weighted(
    tm, X_occ, X_den, w_occ, w_den,
    prior_log_sigma_center = rep(-0.2, 3L), prior_log_sigma_lambda = 0.5,
    prior_mu_center = rep(0.1, 3L), prior_mu_lambda = 0.2
  )
  stopifnot(abs(g_res$g[k] - (fp - fm) / 2e-6) < 1e-6)
}

# 4. Phase 2 standalone evaluations & XPtr BFGS optimization across all families
th_sn <- start_theta(X_occ, skew = TRUE)
th_st <- start_theta(X_occ, skew_t = TRUE)
stopifnot(length(th_sn) == 3L * 3L + 3L, length(th_st) == 3L * 3L + 3L + 1L)

stopifnot(is.finite(loglik_niche_unweighted(th0, X_occ, X_den)))
stopifnot(is.finite(loglik_niche_skew_normal(th_sn, X_occ, prior_alpha_lambda = 0.2)))
stopifnot(is.finite(loglik_niche_skew_normal_weighted(th_sn, X_occ, X_den, w_occ, w_den, prior_alpha_lambda = 0.2)))
stopifnot(is.finite(loglik_niche_skew_t(th_st, X_occ, prior_alpha_lambda = 0.2)))
stopifnot(is.finite(loglik_niche_skew_t_weighted(th_st, X_occ, X_den, w_occ, w_den, prior_alpha_lambda = 0.2)))
stopifnot(is.finite(loglik_niche_ncst(th_st, X_occ, prior_alpha_lambda = 0.2)))
stopifnot(is.finite(loglik_niche_ncst_weighted(th_st, X_occ, X_den, w_occ, w_den, prior_alpha_lambda = 0.2)))

for (fam in c("presence_only", "unweighted", "ip_weighted", "weighted")) {
  ptr <- create_niche_obj_ptr(
    X_occ, M_den = if (fam == "presence_only") NULL else X_den,
    w_occ = w_occ, w_den = w_den, likelihood = fam, grad = "analytic",
    prior_log_sigma_center = rep(-0.2, 3L), prior_log_sigma_lambda = 0.5
  )
  fit <- optimize_niche_xptr(th0, ptr)
  stopifnot(is.finite(fit$value), fit$conv %in% c(1L, 2L, 3L, 4L))
}

for (fam in c("skew_normal", "skew_normal_weighted", "skew_t", "skew_t_weighted", "ncst", "ncst_weighted")) {
  st <- if (fam %in% c("skew_normal", "skew_normal_weighted")) th_sn else th_st
  ptr <- create_niche_obj_ptr(
    X_occ, M_den = if (fam %in% c("skew_normal", "skew_t", "ncst")) NULL else X_den,
    w_occ = w_occ, w_den = w_den, likelihood = fam, grad = "central",
    prior_log_sigma_center = rep(-0.2, 3L), prior_log_sigma_lambda = 0.5,
    prior_alpha_lambda = 0.5
  )
  fit <- optimize_niche_xptr(st, ptr)
  stopifnot(is.finite(fit$value), fit$conv %in% c(1L, 2L, 3L, 4L))
}

# 5. Differential parity against C++/Eigen xnicher (10/10 likelihood families)
if (requireNamespace("xnicher", quietly = TRUE)) {
  for (d in c(2L, 3L, 4L)) {
    nv <- d * (d - 1L) / 2L
    v <- seq(-0.4, 0.5, length.out = nv)
    for (eta in c(1.0, 2.5)) {
      stopifnot(max(abs(cvine_cholesky(v, d, eta) - xnicher::cvine_cholesky(v, d, eta))) < 1e-11)
    }
  }
  stopifnot(max(abs(kde_gaussian(X_occ, X_den) - xnicher::kde_gaussian(X_occ, X_den))) < 1e-11)

  for (p in c(2L, 3L)) {
    occ_p <- matrix(rnorm(40L * p, mean = 0.3, sd = 0.9), ncol = p)
    den_p <- matrix(rnorm(120L * p, mean = 0.0, sd = 1.5), ncol = p)
    wo_p <- kde_gaussian(occ_p, den_p)
    wd_p <- kde_gaussian(den_p, den_p)
    mu_c <- colMeans(occ_p)
    ls_c <- log(apply(occ_p, 2L, stats::sd))

    th_g <- start_theta(occ_p)
    stopifnot(abs(
      loglik_niche_unweighted(th_g, occ_p, den_p, eta = 1.0) -
        xnicher::loglik_niche_math_cpp(th_g, occ_p, den_p, eta = 1.0)
    ) < 1e-10)
    stopifnot(abs(
      loglik_niche_presence_only(th_g, occ_p, eta = 1.0) -
        xnicher::loglik_niche_math_presence_only(th_g, occ_p, eta = 1.0)
    ) < 1e-10)
    stopifnot(abs(
      loglik_niche_ip_weighted(th_g, occ_p, den_p, wo_p, wd_p, eta = 1.0) -
        xnicher:::loglik_niche_math_ip_weighted_cpp(th_g, occ_p, den_p, wo_p, wd_p, eta = 1.0)
    ) < 1e-10)
    stopifnot(abs(
      loglik_niche_weighted(
        th_g, occ_p, den_p, wo_p, wd_p,
        prior_log_sigma_center = ls_c, prior_log_sigma_lambda = 0.7,
        eta = 1.0, prior_mu_center = mu_c, prior_mu_lambda = 0.3
      ) -
        xnicher:::loglik_niche_math_weighted_cpp(
          th_g, occ_p, den_p, wo_p, wd_p,
          prior_log_sigma_center = ls_c, prior_log_sigma_lambda = 0.7,
          eta = 1.0, prior_mu_center = mu_c, prior_mu_lambda = 0.3
        )
    ) < 1e-10)

    th_s <- start_theta(occ_p, skew = TRUE)
    n_v <- p * (p - 1L) / 2L
    th_s[(2L * p + n_v + 1L):(3L * p + n_v)] <- seq(-0.4, 0.6, length.out = p)
    stopifnot(abs(
      loglik_niche_skew_normal(
        th_s, occ_p, eta = 1.0,
        prior_mu_center = mu_c, prior_mu_lambda = 0.3,
        prior_log_sigma_center = ls_c, prior_log_sigma_lambda = 0.7,
        prior_alpha_lambda = 0.4
      ) -
        xnicher:::loglik_niche_math_skew_normal_cpp(
          th_s, occ_p, eta = 1.0,
          prior_mu_center = mu_c, prior_mu_lambda = 0.3,
          prior_log_sigma_center = ls_c, prior_log_sigma_lambda = 0.7,
          prior_alpha_lambda = 0.4
        )
    ) < 1e-10)
    stopifnot(abs(
      loglik_niche_skew_normal_weighted(
        th_s, occ_p, den_p, wo_p, wd_p,
        prior_log_sigma_center = ls_c, prior_log_sigma_lambda = 0.7,
        eta = 1.0, prior_mu_center = mu_c, prior_mu_lambda = 0.3,
        prior_alpha_lambda = 0.4
      ) -
        xnicher:::loglik_niche_math_skew_normal_weighted_cpp(
          th_s, occ_p, den_p, wo_p, wd_p,
          prior_log_sigma_center = ls_c, prior_log_sigma_lambda = 0.7,
          eta = 1.0, prior_mu_center = mu_c, prior_mu_lambda = 0.3,
          prior_alpha_lambda = 0.4
        )
    ) < 1e-10)

    for (lr in c(log(2.5), log(8.0), log(40.0), log(500.0))) {
      th_t <- c(th_s, lr)
      # Exact closed-form verification for skew_t against stats::pt()
      r_val <- exp(lr)
      mu_p <- th_t[seq_len(p)]
      sig_p <- exp(th_t[(p + 1L):(2L * p)])
      L_p <- diag(sig_p, p) %*% cvine_cholesky(th_t[(2L * p + 1L):(2L * p + n_v)], p, 1.0)
      al_p <- th_t[(2L * p + n_v + 1L):(3L * p + n_v)]
      diff_p <- t(occ_p) - mu_p
      y_p <- forwardsolve(L_p, diff_p)
      q_p <- colSums(y_p^2)
      z_p <- as.numeric(crossprod(al_p / sig_p, diff_p))
      w_p <- z_p * sqrt((p + r_val) / (q_p + r_val))
      log_i_ref <- lgamma(0.5 * (p + r_val)) + stats::pt(w_p, df = p + r_val, log.p = TRUE)
      nll_ref <- 0.5 * nrow(occ_p) * (2 * sum(log(diag(L_p)))) +
        0.5 * nrow(occ_p) * p * lr + nrow(occ_p) * lgamma(0.5 * r_val) +
        0.5 * (p + r_val) * sum(log1p(q_p / r_val)) - sum(log_i_ref) +
        0.3 * sum(((mu_p - mu_c) / exp(ls_c))^2) +
        0.7 * sum((th_t[(p + 1L):(2L * p)] - ls_c)^2) +
        0.4 * sum(al_p^2)
      stopifnot(abs(
        loglik_niche_skew_t(
          th_t, occ_p, eta = 1.0,
          prior_mu_center = mu_c, prior_mu_lambda = 0.3,
          prior_log_sigma_center = ls_c, prior_log_sigma_lambda = 0.7,
          prior_alpha_lambda = 0.4
        ) - nll_ref
      ) < 1e-11)

      if (lr <= log(80.0)) {
        tol_gl <- if (lr < log(5.0)) 0.05 else if (lr < log(20.0)) 5e-4 else 1e-7
        stopifnot(abs(
          loglik_niche_skew_t(
            th_t, occ_p, eta = 1.0,
            prior_mu_center = mu_c, prior_mu_lambda = 0.3,
            prior_log_sigma_center = ls_c, prior_log_sigma_lambda = 0.7,
            prior_alpha_lambda = 0.4
          ) -
            xnicher:::loglik_niche_math_skew_t_cpp(
              th_t, occ_p, eta = 1.0,
              prior_mu_center = mu_c, prior_mu_lambda = 0.3,
              prior_log_sigma_center = ls_c, prior_log_sigma_lambda = 0.7,
              prior_alpha_lambda = 0.4
            )
        ) < tol_gl)
        stopifnot(abs(
          loglik_niche_skew_t_weighted(
            th_t, occ_p, den_p, wo_p, wd_p,
            prior_log_sigma_center = ls_c, prior_log_sigma_lambda = 0.7,
            eta = 1.0, prior_mu_center = mu_c, prior_mu_lambda = 0.3,
            prior_alpha_lambda = 0.4
          ) -
            xnicher:::loglik_niche_math_skew_t_weighted_cpp(
              th_t, occ_p, den_p, wo_p, wd_p,
              prior_log_sigma_center = ls_c, prior_log_sigma_lambda = 0.7,
              eta = 1.0, prior_mu_center = mu_c, prior_mu_lambda = 0.3,
              prior_alpha_lambda = 0.4
            )
        ) < tol_gl)
        stopifnot(abs(
          loglik_niche_ncst(
            th_t, occ_p, eta = 1.0,
            prior_mu_center = mu_c, prior_mu_lambda = 0.3,
            prior_log_sigma_center = ls_c, prior_log_sigma_lambda = 0.7,
            prior_alpha_lambda = 0.4
          ) -
            xnicher:::loglik_niche_math_ncst_cpp(
              th_t, occ_p, eta = 1.0,
              prior_mu_center = mu_c, prior_mu_lambda = 0.3,
              prior_log_sigma_center = ls_c, prior_log_sigma_lambda = 0.7,
              prior_alpha_lambda = 0.4
            )
        ) < tol_gl)
        stopifnot(abs(
          loglik_niche_ncst_weighted(
            th_t, occ_p, den_p, wo_p, wd_p,
            prior_log_sigma_center = ls_c, prior_log_sigma_lambda = 0.7,
            eta = 1.0, prior_mu_center = mu_c, prior_mu_lambda = 0.3,
            prior_alpha_lambda = 0.4
          ) -
            xnicher:::loglik_niche_math_ncst_weighted_cpp(
              th_t, occ_p, den_p, wo_p, wd_p,
              prior_log_sigma_center = ls_c, prior_log_sigma_lambda = 0.7,
              eta = 1.0, prior_mu_center = mu_c, prior_mu_lambda = 0.3,
              prior_alpha_lambda = 0.4
            )
        ) < tol_gl)
      }
    }
  }

  # 1-pass analytic vs central-FD optimization convergence across skew/ncst families
  ls_3_ana <- log(apply(X_occ, 2L, stats::sd))
  mu_3_ana <- colMeans(X_occ)
  ctrl_ana_test <- ucminfrust::ucminf_control(
    grad = "central", gradstep = c(1e-6, 1e-8), maxeval = 1000L
  )
  for (fam in c("skew_normal_weighted", "skew_t_weighted", "ncst_weighted")) {
    st <- if (fam == "skew_normal_weighted") th_sn else th_st
    p_ana <- create_niche_obj_ptr(
      X_occ, M_den = X_den, w_occ = w_occ, w_den = w_den,
      likelihood = fam, grad = "analytic",
      prior_mu_center = mu_3_ana, prior_mu_lambda = 1.0,
      prior_log_sigma_center = ls_3_ana, prior_log_sigma_lambda = 0.5,
      prior_alpha_lambda = 0.5
    )
    p_fd <- create_niche_obj_ptr(
      X_occ, M_den = X_den, w_occ = w_occ, w_den = w_den,
      likelihood = fam, grad = "central",
      prior_mu_center = mu_3_ana, prior_mu_lambda = 1.0,
      prior_log_sigma_center = ls_3_ana, prior_log_sigma_lambda = 0.5,
      prior_alpha_lambda = 0.5
    )
    f_ana <- optimize_niche_xptr(st, p_ana, control = ctrl_ana_test)
    f_fd <- optimize_niche_xptr(st, p_fd, control = ctrl_ana_test)
    stopifnot(f_ana$value <= f_fd$value + 1e-5)
  }

  # End-to-end optimize_niche_xptr parity (ucminfrust vs ucminfcpp)
  ls_3 <- log(apply(X_occ, 2L, stats::sd))
  for (fam in c("skew_normal", "skew_normal_weighted", "skew_t", "ncst")) {
    st <- if (fam %in% c("skew_normal", "skew_normal_weighted")) th_sn else th_st
    is_w <- fam == "skew_normal_weighted"
    ptr_r <- create_niche_obj_ptr(
      X_occ, M_den = if (is_w) X_den else NULL,
      w_occ = w_occ, w_den = w_den, likelihood = fam, grad = "central",
      prior_log_sigma_center = ls_3,
      prior_log_sigma_lambda = if (is_w) 0.5 else 0.0,
      prior_alpha_lambda = 0.5
    )
    fit_r <- optimize_niche_xptr(st, ptr_r)
    ptr_c <- xnicher:::create_niche_obj_ptr(
      env_occ = X_occ, env_m = if (is_w) X_den else NULL,
      eta = 1.0, likelihood = fam,
      precomp_w_occ = if (is_w) w_occ else NULL,
      precomp_w_den = if (is_w) w_den else NULL,
      grad = "central",
      prior_log_sigma_center = ls_3,
      prior_log_sigma_lambda = if (is_w) 0.5 else 0.0,
      prior_alpha_lambda = 0.5
    )
    fit_c <- xnicher::optimize_niche_xptr(start = st, xptr = ptr_c)
    tol_opt <- if (fam %in% c("skew_t", "ncst")) 1e-2 else 1e-7
    stopifnot(abs(fit_r$value - fit_c$value) < tol_opt)
  }
  cat("Differential parity Phase 2 (10/10 families): PASS\n")
}
cat("xnicherrust tests: ALL PASS\n")

# ---------------------------------------------------------------------------
# Phase 3: Sobol starts, optimize_niche(), S3/IC, CV, and terra prediction
# ---------------------------------------------------------------------------
sob <- sobol_design(lower = c(-2, 10), upper = c(4, 20), nseq = 16L, skip = 1L)
stopifnot(is.data.frame(sob), nrow(sob) == 16L, ncol(sob) == 2L)
stopifnot(all(sob$x1 > -2 & sob$x1 < 4), all(sob$x2 > 10 & sob$x2 < 20))

starts_g <- start_theta_multiple(X_occ, num_starts = 8L, method = "sobol")
starts_u <- start_theta_multiple(X_occ, num_starts = 8L, method = "uniform")
starts_st <- start_theta_multiple(X_occ, num_starts = 8L, method = "sobol", skew_t = TRUE)
stopifnot(nrow(starts_g) == 8L, ncol(starts_g) == 9L)
stopifnot(nrow(starts_u) == 8L, ncol(starts_u) == 9L)
stopifnot(nrow(starts_st) == 8L, ncol(starts_st) == 13L)

ep <- get_ellipsoid_pars(X_occ)
stopifnot(length(ep$mu) == 3L, identical(dim(ep$s_mat), c(3L, 3L)))

colnames(X_occ) <- c("bio1", "bio2", "bio3")
colnames(X_den) <- c("bio1", "bio2", "bio3")

fit_po <- optimize_niche(
  env_occ = X_occ, num_starts = 4L, likelihood = "presence_only", seed = 7L
)
fit_w <- optimize_niche(
  env_occ = X_occ, env_m = X_den, num_starts = 4L, likelihood = "weighted",
  warm_start = TRUE, seed = 7L
)
fit_snw <- optimize_niche(
  env_occ = X_occ, env_m = X_den, num_starts = 3L,
  likelihood = "skew_normal_weighted", warm_start = TRUE, seed = 7L
)
fit_ncst <- optimize_niche(
  env_occ = X_occ, env_m = X_den, num_starts = 3L,
  likelihood = "ncst_weighted", warm_start = TRUE, seed = 7L,
  control = list(maxeval = 150L)
)
stopifnot(inherits(fit_w, "xnicher"), inherits(fit_ncst, "xnicher"))
stopifnot(length(fit_w$best$theta) == 9L, length(fit_snw$best$theta) == 12L, length(fit_ncst$best$theta) == 13L)
stopifnot(is.finite(as.numeric(stats::logLik(fit_w))), stats::nobs(fit_w) == nrow(X_occ))
stopifnot(is.finite(stats::AIC(fit_w)), is.finite(stats::BIC(fit_w)))

as_w <- assess(fit_w)
stopifnot(as_w$flag %in% c("accepted_global", "accepted_noise", "suggest_average", "needs_more_starts"))

cmp <- compare_xnicher(weighted = fit_w, skew_normal = fit_snw, ncst = fit_ncst)
stopifnot(nrow(cmp) == 3L, abs(sum(cmp$weight_AIC) - 1.0) < 1e-10)

cv_w <- cv_xnicher(fit_w, X_occ, X_den, type = "kfold", k = 3L, seed = 11L)
cv_ncst <- cv_xnicher(fit_ncst, X_occ, X_den, type = "kfold", k = 3L, seed = 11L,
                      ucminf_control = list(maxeval = 120L))
stopifnot(inherits(cv_w, "xnicher_cv"), is.finite(cv_w$cv_loglik))
stopifnot(inherits(cv_ncst, "xnicher_cv"), is.finite(cv_ncst$cv_loglik))

if (requireNamespace("terra", quietly = TRUE)) {
  r1 <- terra::rast(nrows = 6L, ncols = 6L)
  r2 <- terra::rast(nrows = 6L, ncols = 6L)
  r3 <- terra::rast(nrows = 6L, ncols = 6L)
  terra::values(r1) <- rnorm(36L)
  terra::values(r2) <- rnorm(36L)
  terra::values(r3) <- rnorm(36L)
  terra::values(r2)[5L] <- NA_real_
  env_reordered <- c(r3, r1, r2)
  names(env_reordered) <- c("bio3", "bio1", "bio2")

  pred_r <- stats::predict(fit_w, env_reordered)
  stopifnot(inherits(pred_r, "SpatRaster"), terra::nlyr(pred_r) == 1L)
  vals_r <- terra::values(pred_r)[, 1L]
  stopifnot(is.na(vals_r[5L]), all(vals_r[-5L] > 0 & vals_r[-5L] <= 1.0))

  if (requireNamespace("xnicher", quietly = TRUE)) {
    pred_c <- stats::predict(fit_w, env_reordered)
    fit_c_mock <- structure(
      list(best = list(theta = fit_w$best$theta),
           likelihood = fit_w$likelihood,
           var_names = fit_w$var_names,
           eta = fit_w$eta),
      class = "xnicher"
    )
    pred_cpp <- xnicher:::predict.xnicher(fit_c_mock, env_reordered)
    stopifnot(max(abs(terra::values(pred_c)[, 1L] - terra::values(pred_cpp)[, 1L]), na.rm = TRUE) < 1e-10)
  }
}

if (requireNamespace("xnicher", quietly = TRUE)) {
  fit_c_w <- xnicher::optimize_niche(
    env_occ = X_occ, env_m = X_den, num_starts = 4L, likelihood = "weighted",
    warm_start = TRUE, seed = 7L
  )
  stopifnot(abs(fit_w$best$loglik - fit_c_w$best$loglik) < 1e-4)
}

# Standalone bundled dataset verification (no xnicher required)
stopifnot(identical(dim(example_env_occ_2d), c(73L, 2L)))
stopifnot(identical(dim(example_env_m_2d), c(10000L, 2L)))
fit_2d <- optimize_niche(
  env_occ = example_env_occ_2d,
  env_m = example_env_m_2d[seq_len(600L), ],
  num_starts = 2L,
  likelihood = "weighted",
  seed = 1L
)
stopifnot(inherits(fit_2d, "xnicher"), is.finite(fit_2d$best$loglik))

# --- v0.2.0 Mathematical Oracles & OpenMP Batch Tests ---

# 1. 2D Mass conservation (stats::integrate) for power_exp_skew (c_PE exact normalizer)
# Note: loglik_niche_power_exp_skew drops constant (-log(2) + (p/2)*log(2*pi)) matching skew_normal
for (eta_b in c(log(0.15), log(0.5), log(1.7))) {
  th_pe <- c(0.3, -0.4, -0.2, 0.1, 0.45, 1.2, -0.8, eta_b)
  c_drop <- -log(2.0) + log(2.0 * pi)
  inner_int <- function(x2, x1_val) {
    vapply(x2, function(y2) {
      nll <- loglik_niche_power_exp_skew(th_pe, matrix(c(x1_val, y2), nrow = 1L), eta = 1.0)
      exp(-nll - c_drop)
    }, numeric(1L))
  }
  outer_int <- stats::integrate(function(x1) {
    vapply(x1, function(v1) {
      stats::integrate(inner_int, lower = -15.0, upper = 15.0, x1_val = v1,
                       rel.tol = 1e-8, abs.tol = 1e-10)$value
    }, numeric(1L))
  }, lower = -15.0, upper = 15.0, rel.tol = 1e-7, abs.tol = 1e-9)
  stopifnot(abs(outer_int$value - 1.0) < 1e-6)
}

# 2. 2D Mass conservation for shifted_ncst
th_snc <- c(0.4, -0.3, -0.25, 0.15, 0.35, 0.9, -0.6, log(4.0), 0.35, -0.25)
c_drop_snc <- log(pi / 2.0)
inner_snc <- function(x2, x1_val) {
  vapply(x2, function(y2) {
    nll <- loglik_niche_shifted_ncst(th_snc, matrix(c(x1_val, y2), nrow = 1L), eta = 1.0)
    exp(-nll - c_drop_snc)
  }, numeric(1L))
}
outer_snc <- stats::integrate(function(x1) {
  vapply(x1, function(v1) {
    stats::integrate(inner_snc, lower = -Inf, upper = Inf, x1_val = v1,
                     rel.tol = 1e-6, abs.tol = 1e-8)$value
  }, numeric(1L))
}, lower = -Inf, upper = Inf, rel.tol = 1e-6, abs.tol = 1e-8)
stopifnot(abs(outer_snc$value - 1.0) < 1e-6)

# 3. Nesting & Translation equivariance in R
th_sn_2d <- c(
  colMeans(example_env_occ_2d),
  log(apply(example_env_occ_2d, 2L, stats::sd)),
  0.45, 1.2, -0.8
)
ll_sn_2d <- loglik_niche_skew_normal(th_sn_2d, example_env_occ_2d)
ll_pe_2d <- loglik_niche_power_exp_skew(c(th_sn_2d, log(0.5)), example_env_occ_2d)
stopifnot(abs(ll_sn_2d - ll_pe_2d) < 1e-12 * max(1.0, abs(ll_sn_2d)))

occ_shift <- sweep(example_env_occ_2d, 2L, c(273.15, -50.0), `+`)
th_snc_2d <- c(th_sn_2d, log(4.0), 0.35, -0.25)
th_snc_shift <- th_snc_2d
th_snc_shift[1:2] <- th_snc_shift[1:2] + c(273.15, -50.0)
ll_snc_2d <- loglik_niche_shifted_ncst(th_snc_2d, example_env_occ_2d)
ll_snc_sh <- loglik_niche_shifted_ncst(th_snc_shift, occ_shift)
stopifnot(abs(ll_snc_2d - ll_snc_sh) < 1e-11 * max(1.0, abs(ll_snc_2d)))

# 4. Fit power_exp_skew_weighted & shifted_ncst_weighted + df_eff monotonicity + thread determinism
occ_small <- example_env_occ_2d[seq_len(40L), ]
m_small <- example_env_m_2d[seq_len(300L), ]
fit_pe_1 <- optimize_niche(
  env_occ = occ_small, env_m = m_small, num_starts = 6L,
  likelihood = "power_exp_skew_weighted", seed = 42L,
  prior_beta_lambda = 0.25, threads = 1L,
  control = list(maxeval = 150L)
)
fit_pe_4 <- optimize_niche(
  env_occ = occ_small, env_m = m_small, num_starts = 6L,
  likelihood = "power_exp_skew_weighted", seed = 42L,
  prior_beta_lambda = 0.25, threads = 4L,
  control = list(maxeval = 150L)
)
stopifnot(identical(fit_pe_1$best$theta, fit_pe_4$best$theta))
stopifnot(identical(fit_pe_1$best$loglik, fit_pe_4$best$loglik))
stopifnot(is.finite(fit_pe_1$df_eff), fit_pe_1$df_eff <= length(fit_pe_1$best$theta))
stopifnot(is.finite(xnicherrust:::AIC.xnicher(fit_pe_1, effective_df = TRUE)))
stopifnot(is.finite(xnicherrust:::BIC.xnicher(fit_pe_1, effective_df = TRUE)))

fit_pe_0 <- optimize_niche(
  env_occ = occ_small, env_m = m_small, num_starts = 4L,
  likelihood = "power_exp_skew_weighted", seed = 42L,
  prior_mu_lambda = 0.0, prior_log_sigma_lambda = 0.0,
  prior_alpha_lambda = 0.0, prior_beta_lambda = 0.0,
  warm_start = FALSE, control = list(maxeval = 120L)
)
stopifnot(abs(fit_pe_0$df_eff - length(fit_pe_0$best$theta)) < 1e-12)

fit_snc <- optimize_niche(
  env_occ = occ_small, env_m = m_small, num_starts = 6L,
  likelihood = "shifted_ncst_weighted", seed = 42L,
  prior_delta_lambda = 0.5, threads = 1L,
  control = list(maxeval = 120L)
)
stopifnot(inherits(fit_snc, "xnicher"), is.finite(fit_snc$df_eff))
stopifnot(!is.null(fit_snc$params$delta), length(fit_snc$params$delta) == 2L)
stopifnot(length(coef(fit_snc, type = "raw")) == 10L)

cmp_eff <- compare_xnicher(pe = fit_pe_1, snc = fit_snc, criterion = "AIC_eff")
stopifnot(all(c("df_eff", "AIC_eff", "BIC_eff", "weight_AIC_eff") %in% names(cmp_eff)))

# 5. Block CV (fold_ids) + thread determinism
fids <- rep(c(10L, 20L, 30L, 40L), length.out = nrow(occ_small))
cv_blk_1 <- cv_xnicher(fit_pe_1, occ_small, m_small, fold_ids = fids, threads = 1L,
                       ucminf_control = list(maxeval = 100L))
cv_blk_4 <- cv_xnicher(fit_pe_1, occ_small, m_small, fold_ids = fids, threads = 4L,
                       ucminf_control = list(maxeval = 100L))
stopifnot(identical(cv_blk_1$type, "block"), nrow(cv_blk_1$per_fold) == 4L)
stopifnot(identical(cv_blk_1$cv_loglik, cv_blk_4$cv_loglik))
stopifnot(identical(cv_blk_1$per_fold$loglik_test, cv_blk_4$per_fold$loglik_test))

# 6. Niche mode & asymmetric suitability projection [0, 1]
nm_pe <- niche_mode(fit_pe_1)
stopifnot(length(nm_pe$mode) == 2L, all(is.finite(nm_pe$mode)))
if (requireNamespace("terra", quietly = TRUE)) {
  r_x <- terra::rast(nrows = 8L, ncols = 8L, xmin = -3, xmax = 3, ymin = -3, ymax = 3)
  r_y <- terra::rast(r_x)
  xy <- terra::crds(r_x)
  terra::values(r_x) <- xy[, 1L]
  terra::values(r_y) <- xy[, 2L]
  env_2d_r <- c(r_x, r_y)
  names(env_2d_r) <- colnames(occ_small)
  pr_k <- xnicherrust:::predict.xnicher(fit_pe_1, env_2d_r, type = "kernel", threads = 1L)
  pr_k4 <- xnicherrust:::predict.xnicher(fit_pe_1, env_2d_r, type = "kernel", threads = 4L)
  vk <- terra::values(pr_k)[, 1L]
  stopifnot(all(vk > 0 & vk <= 1.0 + 1e-12))
  stopifnot(identical(vk, terra::values(pr_k4)[, 1L]))
}

# v0.3.0 ADR-005 gradual-contract runtime guard checks (donated via xr --pure-r)
stopifnot(tryCatch({ cvine_cholesky(c(0.1), d = 0L); FALSE }, error = function(e) TRUE))
stopifnot(tryCatch({ cvine_cholesky(c(NA_real_), d = 2L); FALSE }, error = function(e) TRUE))
stopifnot(tryCatch({ sobol_design(c(1, 2), c(3), nseq = 4L); FALSE }, error = function(e) TRUE))
stopifnot(tryCatch({ optimize_niche(example_env_occ_2d, eta = -1.0); FALSE }, error = function(e) TRUE))
