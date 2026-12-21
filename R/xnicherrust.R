cvine_cholesky <- function(v, d, eta = 1.0) {
  .Call(C_xnicherrust_cvine_cholesky, as.numeric(v), as.integer(d), as.numeric(eta))
}

kde_gaussian <- function(x, data) {
  x_mat <- as.matrix(x)
  d_mat <- as.matrix(data)
  storage.mode(x_mat) <- "double"
  storage.mode(d_mat) <- "double"
  .Call(C_xnicherrust_kde_gaussian, x_mat, d_mat)
}

niche_suitability <- function(env_dat_vec, env_dat_dims, mu, L_inv, return_log = FALSE) {
  .Call(
    C_xnicherrust_suitability,
    as.numeric(env_dat_vec),
    as.integer(env_dat_dims),
    as.numeric(mu),
    as.matrix(L_inv),
    isTRUE(return_log)
  )
}

.eval_loglik_call <- function(
  lik_code, theta, env_occ, M_den, w_occ, w_den, eta,
  prior_mu_center, prior_mu_lambda,
  prior_log_sigma_center, prior_log_sigma_lambda,
  prior_alpha_lambda, want_grad, gradstep_rel, gradstep_abs
) {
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
    as.numeric(prior_alpha_lambda),
    isTRUE(want_grad),
    as.numeric(gradstep_rel),
    as.numeric(gradstep_abs)
  )
}

loglik_niche_unweighted <- function(theta, env_occ, env_m, eta = 1.0) {
  .eval_loglik_call(0L, theta, env_occ, env_m, NULL, NULL, eta, NULL, 0.0, NULL, 0.0, 0.0, FALSE, 1e-6, 1e-8)
}

loglik_niche_presence_only <- function(theta, env_occ, eta = 1.0) {
  .eval_loglik_call(2L, theta, env_occ, NULL, NULL, NULL, eta, NULL, 0.0, NULL, 0.0, 0.0, FALSE, 1e-6, 1e-8)
}

loglik_niche_ip_weighted <- function(theta, env_occ, M_den, w_occ, w_den, eta = 1.0) {
  .eval_loglik_call(1L, theta, env_occ, M_den, w_occ, w_den, eta, NULL, 0.0, NULL, 0.0, 0.0, FALSE, 1e-6, 1e-8)
}

loglik_niche_ip_weighted_grad <- function(
  theta, env_occ, M_den, w_occ, w_den, eta = 1.0,
  gradstep_rel = 1e-6, gradstep_abs = 1e-8
) {
  .eval_loglik_call(1L, theta, env_occ, M_den, w_occ, w_den, eta, NULL, 0.0, NULL, 0.0, 0.0, TRUE, gradstep_rel, gradstep_abs)
}

loglik_niche_weighted <- function(
  theta, env_occ, M_den, w_occ, w_den,
  prior_log_sigma_center = NULL, prior_log_sigma_lambda = 0.0,
  eta = 1.0, prior_mu_center = NULL, prior_mu_lambda = 0.0
) {
  .eval_loglik_call(
    3L, theta, env_occ, M_den, w_occ, w_den, eta,
    prior_mu_center, prior_mu_lambda, prior_log_sigma_center, prior_log_sigma_lambda,
    0.0, FALSE, 1e-6, 1e-8
  )
}

loglik_niche_weighted_grad <- function(
  theta, env_occ, M_den, w_occ, w_den,
  prior_log_sigma_center = NULL, prior_log_sigma_lambda = 0.0,
  eta = 1.0, gradstep_rel = 1e-6, gradstep_abs = 1e-8,
  prior_mu_center = NULL, prior_mu_lambda = 0.0
) {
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
  .eval_loglik_call(
    4L, theta, env_occ, NULL, NULL, NULL, eta,
    prior_mu_center, prior_mu_lambda, prior_log_sigma_center, prior_log_sigma_lambda,
    prior_alpha_lambda, FALSE, 1e-6, 1e-8
  )
}

loglik_niche_skew_normal_weighted <- function(
  theta, env_occ, M_den, w_occ, w_den,
  prior_log_sigma_center = NULL, prior_log_sigma_lambda = 0.0,
  eta = 1.0, prior_mu_center = NULL, prior_mu_lambda = 0.0,
  prior_alpha_lambda = 0.0
) {
  .eval_loglik_call(
    5L, theta, env_occ, M_den, w_occ, w_den, eta,
    prior_mu_center, prior_mu_lambda, prior_log_sigma_center, prior_log_sigma_lambda,
    prior_alpha_lambda, FALSE, 1e-6, 1e-8
  )
}

loglik_niche_skew_t <- function(
  theta, env_occ, eta = 1.0,
  prior_mu_center = NULL, prior_mu_lambda = 0.0,
  prior_log_sigma_center = NULL, prior_log_sigma_lambda = 0.0,
  prior_alpha_lambda = 0.0
) {
  .eval_loglik_call(
    6L, theta, env_occ, NULL, NULL, NULL, eta,
    prior_mu_center, prior_mu_lambda, prior_log_sigma_center, prior_log_sigma_lambda,
    prior_alpha_lambda, FALSE, 1e-6, 1e-8
  )
}

loglik_niche_skew_t_weighted <- function(
  theta, env_occ, M_den, w_occ, w_den,
  prior_log_sigma_center = NULL, prior_log_sigma_lambda = 0.0,
  eta = 1.0, prior_mu_center = NULL, prior_mu_lambda = 0.0,
  prior_alpha_lambda = 0.0
) {
  .eval_loglik_call(
    7L, theta, env_occ, M_den, w_occ, w_den, eta,
    prior_mu_center, prior_mu_lambda, prior_log_sigma_center, prior_log_sigma_lambda,
    prior_alpha_lambda, FALSE, 1e-6, 1e-8
  )
}

loglik_niche_ncst <- function(
  theta, env_occ, eta = 1.0,
  prior_mu_center = NULL, prior_mu_lambda = 0.0,
  prior_log_sigma_center = NULL, prior_log_sigma_lambda = 0.0,
  prior_alpha_lambda = 0.0
) {
  .eval_loglik_call(
    8L, theta, env_occ, NULL, NULL, NULL, eta,
    prior_mu_center, prior_mu_lambda, prior_log_sigma_center, prior_log_sigma_lambda,
    prior_alpha_lambda, FALSE, 1e-6, 1e-8
  )
}

loglik_niche_ncst_weighted <- function(
  theta, env_occ, M_den, w_occ, w_den,
  prior_log_sigma_center = NULL, prior_log_sigma_lambda = 0.0,
  eta = 1.0, prior_mu_center = NULL, prior_mu_lambda = 0.0,
  prior_alpha_lambda = 0.0
) {
  .eval_loglik_call(
    9L, theta, env_occ, M_den, w_occ, w_den, eta,
    prior_mu_center, prior_mu_lambda, prior_log_sigma_center, prior_log_sigma_lambda,
    prior_alpha_lambda, FALSE, 1e-6, 1e-8
  )
}

create_niche_obj_ptr <- function(
  env_occ, M_den = NULL, w_occ = NULL, w_den = NULL,
  eta = 1.0, likelihood = "weighted", grad = "analytic",
  gradstep = c(1e-6, 1e-8),
  prior_log_sigma_center = NULL, prior_log_sigma_lambda = 0.0,
  prior_mu_center = NULL, prior_mu_lambda = 0.0,
  prior_alpha_lambda = 0.0
) {
  occ <- as.matrix(env_occ)
  storage.mode(occ) <- "double"
  lik_code <- switch(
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
    stop("Unsupported likelihood: ", likelihood)
  )
  grad_code <- switch(
    grad,
    analytic = 0L,
    central = 1L,
    forward = 2L,
    stop("Unsupported grad mode: ", grad)
  )
  if (lik_code %in% c(2L, 4L, 6L, 8L)) {
    den <- NULL
    wo <- NULL
    wd <- NULL
  } else if (lik_code == 0L) {
    if (is.null(M_den)) stop("M_den is required for unweighted likelihood")
    den <- as.matrix(M_den)
    storage.mode(den) <- "double"
    wo <- NULL
    wd <- NULL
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
    as.numeric(prior_alpha_lambda)
  )
}

optimize_niche_xptr <- function(
  start, xptr,
  control = ucminfrust::ucminf_control(grad = "central", gradstep = c(1e-6, 1e-8), maxeval = 200L),
  multi_start = FALSE
) {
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

start_theta <- function(env_occ, skew = FALSE, skew_t = FALSE) {
  if (isTRUE(skew_t)) skew <- TRUE
  occ <- as.matrix(env_occ)
  p <- ncol(occ)
  mu <- colMeans(occ, na.rm = TRUE)
  s <- apply(occ, 2L, stats::sd, na.rm = TRUE)
  s[!is.finite(s) | s <= 0] <- 1.0
  s <- pmax(s, 1e-6)
  alpha0 <- if (isTRUE(skew)) rep(0.0, p) else numeric(0L)
  log_r0 <- if (isTRUE(skew_t)) log(10.0) else numeric(0L)
  c(mu, log(s), rep(0.0, p * (p - 1L) / 2L), alpha0, log_r0)
}
