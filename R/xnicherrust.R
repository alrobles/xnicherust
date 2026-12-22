cvine_cholesky <- function(v, d, eta = 1.0) {
  stopifnot(all(is.finite(v)), !is.na(d), d >= 1L, is.finite(eta), eta > 0.0)
  .Call(C_xnicherrust_cvine_cholesky, as.numeric(v), as.integer(d), as.numeric(eta))
}

kde_gaussian <- function(x, data) {
  stopifnot(length(x) >= 1L, length(data) >= 1L)
  x_mat <- as.matrix(x)
  d_mat <- as.matrix(data)
  storage.mode(x_mat) <- "double"
  storage.mode(d_mat) <- "double"
  .Call(C_xnicherrust_kde_gaussian, x_mat, d_mat)
}

.proj_kind_code <- function(family) {
  switch(
    family,
    gaussian = 0L,
    presence_only = 0L,
    unweighted = 0L,
    ip_weighted = 0L,
    weighted = 0L,
    skew_normal = 1L,
    skew_normal_weighted = 1L,
    skew_t = 2L,
    skew_t_weighted = 2L,
    power_exp_skew = 3L,
    power_exp_skew_weighted = 3L,
    ncst = 4L,
    ncst_weighted = 4L,
    shifted_ncst = 4L,
    shifted_ncst_weighted = 4L,
    stop("Unsupported projection family: ", family)
  )
}

niche_suitability <- function(
  env_dat_vec,
  env_dat_dims,
  mu,
  L_inv,
  return_log = FALSE,
  family = "gaussian",
  alpha = NULL,
  log_r = NA_real_,
  eta_beta = NA_real_,
  delta = NULL,
  type = "kernel",
  threads = 1L
) {
  stopifnot(threads >= 0L, !anyNA(return_log), !anyNA(threads))
  stopifnot(length(env_dat_dims) == 2L, length(mu) >= 1L, length(L_inv) >= 1L)
  proj_type <- switch(
    type,
    kernel = 0L,
    ellipsoid = 1L,
    log_kernel = 2L,
    mahalanobis = 3L,
    stop("Unsupported suitability type: ", type)
  )
  kind_code <- .proj_kind_code(family)
  r_val <- if (is.na(log_r)) 1.0 else exp(as.numeric(log_r))
  beta_val <- if (is.na(eta_beta)) 1.0 else 0.5 + exp(as.numeric(eta_beta))
  .Call(
    C_xnicherrust_suitability,
    as.numeric(env_dat_vec),
    as.integer(env_dat_dims),
    as.numeric(mu),
    as.matrix(L_inv),
    isTRUE(return_log),
    as.integer(kind_code),
    as.integer(proj_type),
    if (is.null(alpha)) NULL else as.numeric(alpha),
    as.numeric(r_val),
    as.numeric(beta_val),
    if (is.null(delta)) NULL else as.numeric(delta),
    as.integer(threads)
  )
}

.lik_code_from_name <- function(likelihood) {
  switch(
    likelihood,
    unweighted = 0L,
    ip_weighted = 1L,
    presence_only = 2L,
    weighted = 3L,
    skew_normal = 4L,
    skew_normal_weighted = 5L,
    skew_t = 6L,
    skew_t_weighted = 7L,
    ncst = 8L,
    ncst_weighted = 9L,
    power_exp_skew = 10L,
    power_exp_skew_weighted = 11L,
    shifted_ncst = 12L,
    shifted_ncst_weighted = 13L,
    stop("Unsupported likelihood: ", likelihood)
  )
}

.eval_loglik_call <- function(
  lik_code,
  theta,
  env_occ,
  M_den,
  w_occ,
  w_den,
  eta,
  prior_mu_center,
  prior_mu_lambda,
  prior_log_sigma_center,
  prior_log_sigma_lambda,
  prior_alpha_lambda,
  want_grad,
  gradstep_rel,
  gradstep_abs,
  prior_v_lambda = 0.0,
  prior_log_r_lambda = 0.0,
  prior_beta_lambda = 0.0,
  prior_delta_lambda = 0.0
) {
  stopifnot(length(theta) >= 2L, eta > 0.0, gradstep_rel > 0.0, gradstep_abs > 0.0, !anyNA(lik_code), all(is.finite(theta)), all(is.finite(eta)), all(is.finite(prior_mu_lambda)), all(is.finite(prior_log_sigma_lambda)), all(is.finite(prior_alpha_lambda)), !anyNA(want_grad), all(is.finite(gradstep_rel)), all(is.finite(gradstep_abs)), all(is.finite(prior_v_lambda)), all(is.finite(prior_log_r_lambda)), all(is.finite(prior_beta_lambda)), all(is.finite(prior_delta_lambda)))
  occ <- as.matrix(env_occ)
  storage.mode(occ) <- "double"
  den <- if (is.null(M_den)) NULL else {
    m <- as.matrix(M_den)
    storage.mode(m) <- "double"
    m
  }
  .Call(
    C_xnicherrust_eval_loglik,
    as.integer(lik_code),
    as.numeric(theta),
    occ,
    den,
    if (is.null(w_occ)) NULL else as.numeric(w_occ),
    if (is.null(w_den)) NULL else as.numeric(w_den),
    as.numeric(eta),
    if (is.null(prior_mu_center)) NULL else as.numeric(prior_mu_center),
    as.numeric(prior_mu_lambda),
    if (is.null(prior_log_sigma_center)) NULL else as.numeric(prior_log_sigma_center),
    as.numeric(prior_log_sigma_lambda),
    as.numeric(prior_v_lambda),
    as.numeric(prior_alpha_lambda),
    as.numeric(prior_log_r_lambda),
    as.numeric(prior_beta_lambda),
    as.numeric(prior_delta_lambda),
    isTRUE(want_grad),
    as.numeric(gradstep_rel),
    as.numeric(gradstep_abs)
  )
}

loglik_niche_unweighted <- function(theta, env_occ, env_m, eta = 1.0) {
  stopifnot(length(theta) >= 2L, eta > 0.0, all(is.finite(theta)), all(is.finite(eta)))
  as.numeric(.eval_loglik_call(0L, theta, env_occ, env_m, NULL, NULL, eta, NULL, 0.0, NULL, 0.0, 0.0, FALSE, 1e-6, 1e-8))
}

loglik_niche_presence_only <- function(theta, env_occ, eta = 1.0) {
  stopifnot(length(theta) >= 2L, eta > 0.0, all(is.finite(theta)), all(is.finite(eta)))
  as.numeric(.eval_loglik_call(2L, theta, env_occ, NULL, NULL, NULL, eta, NULL, 0.0, NULL, 0.0, 0.0, FALSE, 1e-6, 1e-8))
}

loglik_niche_ip_weighted <- function(
  theta, env_occ, M_den, w_occ, w_den, eta = 1.0
) {
  stopifnot(length(theta) >= 2L, length(w_occ) >= 1L, length(w_den) >= 1L, eta > 0.0, all(is.finite(theta)), all(is.finite(w_occ)), all(is.finite(w_den)), all(is.finite(eta)))
  as.numeric(.eval_loglik_call(1L, theta, env_occ, M_den, w_occ, w_den, eta, NULL, 0.0, NULL, 0.0, 0.0, FALSE, 1e-6, 1e-8))
}

loglik_niche_ip_weighted_grad <- function(
  theta, env_occ, M_den, w_occ, w_den,
  eta = 1.0, gradstep_rel = 1e-6, gradstep_abs = 1e-8
) {
  stopifnot(length(theta) >= 2L, length(w_occ) >= 1L, length(w_den) >= 1L, eta > 0.0, gradstep_rel > 0.0, gradstep_abs > 0.0, all(is.finite(theta)), all(is.finite(w_occ)), all(is.finite(w_den)), all(is.finite(eta)), all(is.finite(gradstep_rel)), all(is.finite(gradstep_abs)))
  .eval_loglik_call(1L, theta, env_occ, M_den, w_occ, w_den, eta, NULL, 0.0, NULL, 0.0, 0.0, TRUE, gradstep_rel, gradstep_abs)
}

loglik_niche_weighted <- function(
  theta, env_occ, M_den, w_occ, w_den,
  prior_log_sigma_center = NULL, prior_log_sigma_lambda = 0.0,
  eta = 1.0, prior_mu_center = NULL, prior_mu_lambda = 0.0
) {
  stopifnot(length(theta) >= 2L, length(w_occ) >= 1L, length(w_den) >= 1L, eta > 0.0, prior_log_sigma_lambda >= 0.0, prior_mu_lambda >= 0.0, all(is.finite(theta)), all(is.finite(w_occ)), all(is.finite(w_den)), all(is.finite(prior_log_sigma_lambda)), all(is.finite(eta)), all(is.finite(prior_mu_lambda)))
  as.numeric(.eval_loglik_call(
      3L, theta, env_occ, M_den, w_occ, w_den, eta,
      prior_mu_center, prior_mu_lambda, prior_log_sigma_center, prior_log_sigma_lambda,
      0.0, FALSE, 1e-6, 1e-8
  ))
}

loglik_niche_weighted_grad <- function(
  theta, env_occ, M_den, w_occ, w_den,
  prior_log_sigma_center = NULL, prior_log_sigma_lambda = 0.0,
  eta = 1.0, gradstep_rel = 1e-6, gradstep_abs = 1e-8,
  prior_mu_center = NULL, prior_mu_lambda = 0.0
) {
  stopifnot(length(theta) >= 2L, length(w_occ) >= 1L, length(w_den) >= 1L, eta > 0.0, gradstep_rel > 0.0, gradstep_abs > 0.0, prior_log_sigma_lambda >= 0.0, prior_mu_lambda >= 0.0, all(is.finite(theta)), all(is.finite(w_occ)), all(is.finite(w_den)), all(is.finite(prior_log_sigma_lambda)), all(is.finite(eta)), all(is.finite(gradstep_rel)), all(is.finite(gradstep_abs)), all(is.finite(prior_mu_lambda)))
  .eval_loglik_call(
    3L, theta, env_occ, M_den, w_occ, w_den, eta,
    prior_mu_center, prior_mu_lambda, prior_log_sigma_center, prior_log_sigma_lambda,
    0.0, TRUE, gradstep_rel, gradstep_abs
  )
}

loglik_niche_skew_normal <- function(
  theta, env_occ, eta = 1.0,
  prior_mu_center = NULL, prior_mu_lambda = 0.0,
  prior_log_sigma_center = NULL, prior_log_sigma_lambda = 0.0,
  prior_alpha_lambda = 0.0
) {
  stopifnot(length(theta) >= 2L, eta > 0.0, prior_mu_lambda >= 0.0, prior_log_sigma_lambda >= 0.0, prior_alpha_lambda >= 0.0, all(is.finite(theta)), all(is.finite(eta)), all(is.finite(prior_mu_lambda)), all(is.finite(prior_log_sigma_lambda)), all(is.finite(prior_alpha_lambda)))
  as.numeric(.eval_loglik_call(
      4L, theta, env_occ, NULL, NULL, NULL, eta,
      prior_mu_center, prior_mu_lambda, prior_log_sigma_center, prior_log_sigma_lambda,
      prior_alpha_lambda, FALSE, 1e-6, 1e-8
  ))
}

loglik_niche_skew_normal_weighted <- function(
  theta, env_occ, M_den, w_occ, w_den,
  prior_log_sigma_center = NULL, prior_log_sigma_lambda = 0.0,
  eta = 1.0, prior_mu_center = NULL, prior_mu_lambda = 0.0,
  prior_alpha_lambda = 0.0
) {
  stopifnot(length(theta) >= 2L, length(w_occ) >= 1L, length(w_den) >= 1L, eta > 0.0, prior_log_sigma_lambda >= 0.0, prior_mu_lambda >= 0.0, prior_alpha_lambda >= 0.0, all(is.finite(theta)), all(is.finite(w_occ)), all(is.finite(w_den)), all(is.finite(prior_log_sigma_lambda)), all(is.finite(eta)), all(is.finite(prior_mu_lambda)), all(is.finite(prior_alpha_lambda)))
  as.numeric(.eval_loglik_call(
      5L, theta, env_occ, M_den, w_occ, w_den, eta,
      prior_mu_center, prior_mu_lambda, prior_log_sigma_center, prior_log_sigma_lambda,
      prior_alpha_lambda, FALSE, 1e-6, 1e-8
  ))
}

loglik_niche_skew_t <- function(
  theta, env_occ, eta = 1.0,
  prior_mu_center = NULL, prior_mu_lambda = 0.0,
  prior_log_sigma_center = NULL, prior_log_sigma_lambda = 0.0,
  prior_alpha_lambda = 0.0
) {
  stopifnot(length(theta) >= 2L, eta > 0.0, prior_mu_lambda >= 0.0, prior_log_sigma_lambda >= 0.0, prior_alpha_lambda >= 0.0, all(is.finite(theta)), all(is.finite(eta)), all(is.finite(prior_mu_lambda)), all(is.finite(prior_log_sigma_lambda)), all(is.finite(prior_alpha_lambda)))
  as.numeric(.eval_loglik_call(
      6L, theta, env_occ, NULL, NULL, NULL, eta,
      prior_mu_center, prior_mu_lambda, prior_log_sigma_center, prior_log_sigma_lambda,
      prior_alpha_lambda, FALSE, 1e-6, 1e-8
  ))
}

loglik_niche_skew_t_weighted <- function(
  theta, env_occ, M_den, w_occ, w_den,
  prior_log_sigma_center = NULL, prior_log_sigma_lambda = 0.0,
  eta = 1.0, prior_mu_center = NULL, prior_mu_lambda = 0.0,
  prior_alpha_lambda = 0.0
) {
  stopifnot(length(theta) >= 2L, length(w_occ) >= 1L, length(w_den) >= 1L, eta > 0.0, prior_log_sigma_lambda >= 0.0, prior_mu_lambda >= 0.0, prior_alpha_lambda >= 0.0, all(is.finite(theta)), all(is.finite(w_occ)), all(is.finite(w_den)), all(is.finite(prior_log_sigma_lambda)), all(is.finite(eta)), all(is.finite(prior_mu_lambda)), all(is.finite(prior_alpha_lambda)))
  as.numeric(.eval_loglik_call(
      7L, theta, env_occ, M_den, w_occ, w_den, eta,
      prior_mu_center, prior_mu_lambda, prior_log_sigma_center, prior_log_sigma_lambda,
      prior_alpha_lambda, FALSE, 1e-6, 1e-8
  ))
}

loglik_niche_ncst <- function(
  theta, env_occ, eta = 1.0,
  prior_mu_center = NULL, prior_mu_lambda = 0.0,
  prior_log_sigma_center = NULL, prior_log_sigma_lambda = 0.0,
  prior_alpha_lambda = 0.0
) {
  stopifnot(length(theta) >= 2L, eta > 0.0, prior_mu_lambda >= 0.0, prior_log_sigma_lambda >= 0.0, prior_alpha_lambda >= 0.0, all(is.finite(theta)), all(is.finite(eta)), all(is.finite(prior_mu_lambda)), all(is.finite(prior_log_sigma_lambda)), all(is.finite(prior_alpha_lambda)))
  as.numeric(.eval_loglik_call(
      8L, theta, env_occ, NULL, NULL, NULL, eta,
      prior_mu_center, prior_mu_lambda, prior_log_sigma_center, prior_log_sigma_lambda,
      prior_alpha_lambda, FALSE, 1e-6, 1e-8
  ))
}

loglik_niche_ncst_weighted <- function(
  theta, env_occ, M_den, w_occ, w_den,
  prior_log_sigma_center = NULL, prior_log_sigma_lambda = 0.0,
  eta = 1.0, prior_mu_center = NULL, prior_mu_lambda = 0.0,
  prior_alpha_lambda = 0.0
) {
  stopifnot(length(theta) >= 2L, length(w_occ) >= 1L, length(w_den) >= 1L, eta > 0.0, prior_log_sigma_lambda >= 0.0, prior_mu_lambda >= 0.0, prior_alpha_lambda >= 0.0, all(is.finite(theta)), all(is.finite(w_occ)), all(is.finite(w_den)), all(is.finite(prior_log_sigma_lambda)), all(is.finite(eta)), all(is.finite(prior_mu_lambda)), all(is.finite(prior_alpha_lambda)))
  as.numeric(.eval_loglik_call(
      9L, theta, env_occ, M_den, w_occ, w_den, eta,
      prior_mu_center, prior_mu_lambda, prior_log_sigma_center, prior_log_sigma_lambda,
      prior_alpha_lambda, FALSE, 1e-6, 1e-8
  ))
}

loglik_niche_power_exp_skew <- function(
  theta, env_occ, eta = 1.0,
  prior_mu_center = NULL, prior_mu_lambda = 0.0,
  prior_log_sigma_center = NULL, prior_log_sigma_lambda = 0.0,
  prior_alpha_lambda = 0.0, prior_beta_lambda = 0.0
) {
  stopifnot(length(theta) >= 2L, eta > 0.0, prior_mu_lambda >= 0.0, prior_log_sigma_lambda >= 0.0, prior_alpha_lambda >= 0.0, prior_beta_lambda >= 0.0, all(is.finite(theta)), all(is.finite(eta)), all(is.finite(prior_mu_lambda)), all(is.finite(prior_log_sigma_lambda)), all(is.finite(prior_alpha_lambda)), all(is.finite(prior_beta_lambda)))
  as.numeric(.eval_loglik_call(
      10L, theta, env_occ, NULL, NULL, NULL, eta,
      prior_mu_center, prior_mu_lambda, prior_log_sigma_center, prior_log_sigma_lambda,
      prior_alpha_lambda, FALSE, 1e-6, 1e-8,
      prior_beta_lambda = prior_beta_lambda
  ))
}

loglik_niche_power_exp_skew_weighted <- function(
  theta, env_occ, M_den, w_occ, w_den,
  prior_log_sigma_center = NULL, prior_log_sigma_lambda = 0.0,
  eta = 1.0, prior_mu_center = NULL, prior_mu_lambda = 0.0,
  prior_alpha_lambda = 0.0, prior_beta_lambda = 0.0
) {
  stopifnot(length(theta) >= 2L, length(w_occ) >= 1L, length(w_den) >= 1L, eta > 0.0, prior_log_sigma_lambda >= 0.0, prior_mu_lambda >= 0.0, prior_alpha_lambda >= 0.0, prior_beta_lambda >= 0.0, all(is.finite(theta)), all(is.finite(w_occ)), all(is.finite(w_den)), all(is.finite(prior_log_sigma_lambda)), all(is.finite(eta)), all(is.finite(prior_mu_lambda)), all(is.finite(prior_alpha_lambda)), all(is.finite(prior_beta_lambda)))
  as.numeric(.eval_loglik_call(
      11L, theta, env_occ, M_den, w_occ, w_den, eta,
      prior_mu_center, prior_mu_lambda, prior_log_sigma_center, prior_log_sigma_lambda,
      prior_alpha_lambda, FALSE, 1e-6, 1e-8,
      prior_beta_lambda = prior_beta_lambda
  ))
}

loglik_niche_shifted_ncst <- function(
  theta, env_occ, eta = 1.0,
  prior_mu_center = NULL, prior_mu_lambda = 0.0,
  prior_log_sigma_center = NULL, prior_log_sigma_lambda = 0.0,
  prior_alpha_lambda = 0.0, prior_delta_lambda = 0.0
) {
  stopifnot(length(theta) >= 2L, eta > 0.0, prior_mu_lambda >= 0.0, prior_log_sigma_lambda >= 0.0, prior_alpha_lambda >= 0.0, prior_delta_lambda >= 0.0, all(is.finite(theta)), all(is.finite(eta)), all(is.finite(prior_mu_lambda)), all(is.finite(prior_log_sigma_lambda)), all(is.finite(prior_alpha_lambda)), all(is.finite(prior_delta_lambda)))
  as.numeric(.eval_loglik_call(
      12L, theta, env_occ, NULL, NULL, NULL, eta,
      prior_mu_center, prior_mu_lambda, prior_log_sigma_center, prior_log_sigma_lambda,
      prior_alpha_lambda, FALSE, 1e-6, 1e-8,
      prior_delta_lambda = prior_delta_lambda
  ))
}

loglik_niche_shifted_ncst_weighted <- function(
  theta, env_occ, M_den, w_occ, w_den,
  prior_log_sigma_center = NULL, prior_log_sigma_lambda = 0.0,
  eta = 1.0, prior_mu_center = NULL, prior_mu_lambda = 0.0,
  prior_alpha_lambda = 0.0, prior_delta_lambda = 0.0
) {
  stopifnot(length(theta) >= 2L, length(w_occ) >= 1L, length(w_den) >= 1L, eta > 0.0, prior_log_sigma_lambda >= 0.0, prior_mu_lambda >= 0.0, prior_alpha_lambda >= 0.0, prior_delta_lambda >= 0.0, all(is.finite(theta)), all(is.finite(w_occ)), all(is.finite(w_den)), all(is.finite(prior_log_sigma_lambda)), all(is.finite(eta)), all(is.finite(prior_mu_lambda)), all(is.finite(prior_alpha_lambda)), all(is.finite(prior_delta_lambda)))
  as.numeric(.eval_loglik_call(
      13L, theta, env_occ, M_den, w_occ, w_den, eta,
      prior_mu_center, prior_mu_lambda, prior_log_sigma_center, prior_log_sigma_lambda,
      prior_alpha_lambda, FALSE, 1e-6, 1e-8,
      prior_delta_lambda = prior_delta_lambda
  ))
}

create_niche_obj_ptr <- function(
  env_occ,
  M_den = NULL,
  w_occ = NULL,
  w_den = NULL,
  eta = 1.0,
  likelihood = "weighted",
  grad = "analytic",
  gradstep = c(1e-6, 1e-8),
  prior_log_sigma_center = NULL,
  prior_log_sigma_lambda = 0.0,
  prior_mu_center = NULL,
  prior_mu_lambda = 0.0,
  prior_alpha_lambda = 0.0,
  prior_v_lambda = 0.0,
  prior_log_r_lambda = 0.0,
  prior_beta_lambda = 0.0,
  prior_delta_lambda = 0.0
) {
  stopifnot(eta > 0.0, length(gradstep) == 2L, prior_log_sigma_lambda >= 0.0, prior_mu_lambda >= 0.0, prior_alpha_lambda >= 0.0, prior_v_lambda >= 0.0, prior_log_r_lambda >= 0.0, prior_beta_lambda >= 0.0, prior_delta_lambda >= 0.0, all(is.finite(eta)), !anyNA(likelihood), !anyNA(grad), all(is.finite(gradstep)), all(is.finite(prior_log_sigma_lambda)), all(is.finite(prior_mu_lambda)), all(is.finite(prior_alpha_lambda)), all(is.finite(prior_v_lambda)), all(is.finite(prior_log_r_lambda)), all(is.finite(prior_beta_lambda)), all(is.finite(prior_delta_lambda)))
  occ <- as.matrix(env_occ)
  storage.mode(occ) <- "double"
  lik_code <- .lik_code_from_name(likelihood)
  grad_code <- switch(
    grad,
    analytic = 0L,
    central = 1L,
    forward = 2L,
    stop("Unsupported grad mode: ", grad)
  )
  den <- NULL
  wo <- NULL
  wd <- NULL
  if (lik_code %in% c(2L, 4L, 6L, 8L, 10L, 12L)) {
    den <- NULL
  } else if (lik_code == 0L) {
    if (is.null(M_den)) stop("M_den is required for unweighted likelihood")
    den <- as.matrix(M_den)
    storage.mode(den) <- "double"
  } else {
    if (is.null(M_den)) stop("M_den is required for weighted likelihoods")
    den <- as.matrix(M_den)
    storage.mode(den) <- "double"
    wo <- if (is.null(w_occ)) kde_gaussian(occ, den) else as.numeric(w_occ)
    wd <- if (is.null(w_den)) kde_gaussian(den, den) else as.numeric(w_den)
  }
  .Call(
    C_create_niche_obj_ptr,
    lik_code, grad_code, occ, den, wo, wd, as.numeric(eta),
    as.numeric(gradstep),
    if (is.null(prior_mu_center)) NULL else as.numeric(prior_mu_center),
    as.numeric(prior_mu_lambda),
    if (is.null(prior_log_sigma_center)) NULL else as.numeric(prior_log_sigma_center),
    as.numeric(prior_log_sigma_lambda),
    as.numeric(prior_v_lambda),
    as.numeric(prior_alpha_lambda),
    as.numeric(prior_log_r_lambda),
    as.numeric(prior_beta_lambda),
    as.numeric(prior_delta_lambda)
  )
}

optimize_niche_xptr <- function(
  start,
  xptr,
  control = ucminfrust::ucminf_control(grad = "central", gradstep = c(1e-6, 1e-8), maxeval = 200L),
  multi_start = FALSE,
  threads = 1L
) {
  stopifnot(threads >= 0L, !anyNA(multi_start), !anyNA(threads))
  if (!isTRUE(multi_start)) {
    out <- ucminfrust::ucminf_xptr(par = as.numeric(start), xptr = xptr, control = control)
    return(list(par = out$par, value = out$value, conv = out$convergence))
  }
  if (!is.list(start) || length(start) == 0L) stop("multi_start requires a non-empty list")
  res_list <- lapply(seq_along(start), function(i) {
      out <- tryCatch(
        ucminfrust::ucminf_xptr(par = as.numeric(start[[i]]), xptr = xptr, control = control),
        error = function(e) NULL
      )
      if (is.null(out)) return(list(start_id = i, value = NA_real_, conv = NA_integer_, par = NULL))
      list(start_id = i, value = out$value, conv = out$convergence, par = out$par)
    })
  df <- do.call(rbind, lapply(res_list, function(r) {
        data.frame(start_id = r$start_id, value = r$value, conv = r$conv)
      }))
  idx <- which(is.finite(df$value))
  if (length(idx) == 0L) stop("No valid start produced a finite objective")
  best <- idx[which.min(df$value[idx])]
  list(par = res_list[[best]]$par, value = res_list[[best]]$value, conv = res_list[[best]]$conv, all_results = df)
}

start_theta <- function(
  env_occ,
  skew = FALSE,
  skew_t = FALSE,
  power_exp = FALSE,
  shifted_ncst = FALSE
) {
  stopifnot(length(env_occ) >= 1L, !anyNA(skew), !anyNA(skew_t), !anyNA(power_exp), !anyNA(shifted_ncst))
  use_skew <- isTRUE(skew) || isTRUE(skew_t) || isTRUE(power_exp) || isTRUE(shifted_ncst)
  occ <- as.matrix(env_occ)
  p <- as.integer(ncol(occ))
  mu <- colMeans(occ, na.rm = TRUE)
  s <- apply(occ, 2L, stats::sd, na.rm = TRUE)
  s[!is.finite(s) | s <= 0] <- 1.0
  s <- pmax(s, 1e-6)
  alpha0 <- if (use_skew) rep(0.0, p) else numeric(0L)
  tail0 <- if (isTRUE(shifted_ncst)) {
    c(log(10.0), rep(0.0, p))
  } else if (isTRUE(skew_t)) {
    log(10.0)
  } else if (isTRUE(power_exp)) {
    log(0.5)
  } else {
    numeric(0L)
  }
  c(mu, log(s), rep(0.0, as.integer(p *(p - 1L) / 2L)), alpha0, tail0)
}
