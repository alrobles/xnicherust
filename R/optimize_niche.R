# High-level multi-start niche optimizer and internal likelihood helpers.

.env_fingerprint <- function(x) {
  if (is.null(x)) return(NULL)
  m <- as.matrix(x)
  storage.mode(m) <- "double"
  list(
    nrow = nrow(m),
    ncol = ncol(m),
    col_names = colnames(m),
    col_mean = if (nrow(m) > 0L) unname(colMeans(m)) else numeric(0L),
    col_sd = if (nrow(m) > 1L) unname(apply(m, 2L, stats::sd)) else rep(NA_real_, ncol(m))
  )
}

.resolve_weighted_inputs <- function(env_occ, env_m,
                                     m_subsample = NULL,
                                     m_kde_subsample = NULL,
                                     seed = NULL) {
  occ_mat <- as.matrix(env_occ)
  m_mat <- as.matrix(env_m)
  storage.mode(occ_mat) <- "double"
  storage.mode(m_mat) <- "double"

  p <- ncol(occ_mat)
  n_m <- nrow(m_mat)
  cap <- 10000L
  floor_n <- max(500L, 50L * as.integer(2L ^ p))

  pick_size <- function(x, nmax) {
    if (is.null(x)) return(min(nmax, cap))
    if (length(x) != 1L || !is.numeric(x) || !is.finite(x) || x <= 0) {
      stop("m_subsample/m_kde_subsample must be a single positive number.")
    }
    n <- if (x < 1.0) max(1L, as.integer(floor(x * nmax))) else min(nmax, as.integer(round(x)))
    min(n, cap)
  }

  if (!is.null(seed)) set.seed(seed)

  n_den <- pick_size(m_subsample, n_m)
  n_kde <- pick_size(m_kde_subsample, n_m)
  if (n_kde < floor_n) {
    warning(sprintf(
      "KDE reference sample (n_kde = %d) is below the recommended minimum %d for p = %d; KDE weights may be unstable.",
      n_kde, floor_n, p
    ))
  }

  den_idx <- if (n_den < n_m) sample.int(n_m, n_den) else seq_len(n_m)
  kde_idx <- if (n_kde < n_m) sample.int(n_m, n_kde) else seq_len(n_m)
  m_den <- m_mat[den_idx, , drop = FALSE]
  m_kde <- m_mat[kde_idx, , drop = FALSE]
  w_occ <- as.numeric(kde_gaussian(occ_mat, m_kde))
  w_den <- as.numeric(kde_gaussian(m_den, m_kde))

  list(
    den_idx = as.integer(den_idx),
    kde_idx = as.integer(kde_idx),
    m_den = m_den,
    w_occ = w_occ,
    w_den = w_den,
    n_m = n_m
  )
}

.compute_unpenalised_loglik <- function(theta, likelihood, env_occ, env_m,
                                        weighted_inputs, eta) {
  occ_mat <- as.matrix(env_occ)
  storage.mode(occ_mat) <- "double"
  m_den <- if (!is.null(weighted_inputs)) {
    weighted_inputs$m_den
  } else if (!is.null(env_m)) {
    m_tmp <- as.matrix(env_m)
    storage.mode(m_tmp) <- "double"
    m_tmp
  } else {
    NULL
  }
  w_occ <- if (!is.null(weighted_inputs)) weighted_inputs$w_occ else NULL
  w_den <- if (!is.null(weighted_inputs)) weighted_inputs$w_den else NULL

  neg <- switch(
    likelihood,
    unweighted = loglik_niche_unweighted(theta, occ_mat, m_den, eta = eta),
    presence_only = loglik_niche_presence_only(theta, occ_mat, eta = eta),
    ip_weighted = loglik_niche_ip_weighted(theta, occ_mat, m_den, w_occ, w_den, eta = eta),
    weighted = loglik_niche_weighted(theta, occ_mat, m_den, w_occ, w_den, eta = eta),
    skew_normal = loglik_niche_skew_normal(theta, occ_mat, eta = eta),
    skew_normal_weighted = loglik_niche_skew_normal_weighted(theta, occ_mat, m_den, w_occ, w_den, eta = eta),
    skew_t = loglik_niche_skew_t(theta, occ_mat, eta = eta),
    skew_t_weighted = loglik_niche_skew_t_weighted(theta, occ_mat, m_den, w_occ, w_den, eta = eta),
    ncst = loglik_niche_ncst(theta, occ_mat, eta = eta),
    ncst_weighted = loglik_niche_ncst_weighted(theta, occ_mat, m_den, w_occ, w_den, eta = eta),
    power_exp_skew = loglik_niche_power_exp_skew(theta, occ_mat, eta = eta),
    power_exp_skew_weighted = loglik_niche_power_exp_skew_weighted(theta, occ_mat, m_den, w_occ, w_den, eta = eta),
    shifted_ncst = loglik_niche_shifted_ncst(theta, occ_mat, eta = eta),
    shifted_ncst_weighted = loglik_niche_shifted_ncst_weighted(theta, occ_mat, m_den, w_occ, w_den, eta = eta),
    stop("Unsupported likelihood: ", likelihood)
  )
  -as.numeric(neg)
}

.build_penalty_diag <- function(likelihood, p, K,
                                prior_mu_lambda, prior_log_sigma_center,
                                prior_log_sigma_lambda, prior_v_lambda,
                                prior_alpha_lambda, prior_log_r_lambda,
                                prior_beta_lambda, prior_delta_lambda) {
  n_v <- as.integer(p * (p - 1L) / 2L)
  p_diag <- rep(0.0, K)
  is_ridge_weighted <- likelihood %in% c(
    "weighted", "skew_normal_weighted", "skew_t_weighted",
    "ncst_weighted", "power_exp_skew_weighted", "shifted_ncst_weighted"
  )
  has_prior <- is_ridge_weighted || likelihood %in% c(
    "skew_normal", "skew_t", "ncst", "power_exp_skew", "shifted_ncst"
  )
  if (!has_prior) return(p_diag)

  if (is_ridge_weighted && prior_mu_lambda > 0.0 && length(prior_log_sigma_center) == p) {
    p_diag[seq_len(p)] <- 2.0 * prior_mu_lambda * exp(-2.0 * prior_log_sigma_center)
  }
  if (is_ridge_weighted && prior_log_sigma_lambda > 0.0) {
    p_diag[p + seq_len(p)] <- 2.0 * prior_log_sigma_lambda
  }
  if (n_v > 0L && prior_v_lambda > 0.0) {
    p_diag[2L * p + seq_len(n_v)] <- 2.0 * prior_v_lambda
  }
  if (likelihood %in% c(
    "skew_normal", "skew_normal_weighted",
    "skew_t", "skew_t_weighted",
    "ncst", "ncst_weighted",
    "power_exp_skew", "power_exp_skew_weighted",
    "shifted_ncst", "shifted_ncst_weighted"
  ) && prior_alpha_lambda > 0.0) {
    p_diag[2L * p + n_v + seq_len(p)] <- 2.0 * prior_alpha_lambda
  }
  if (likelihood %in% c(
    "skew_t", "skew_t_weighted", "ncst", "ncst_weighted",
    "shifted_ncst", "shifted_ncst_weighted"
  ) && prior_log_r_lambda > 0.0) {
    p_diag[3L * p + n_v + 1L] <- 2.0 * prior_log_r_lambda
  }
  if (likelihood %in% c("power_exp_skew", "power_exp_skew_weighted") && prior_beta_lambda > 0.0) {
    p_diag[3L * p + n_v + 1L] <- 2.0 * prior_beta_lambda
  }
  if (likelihood %in% c("shifted_ncst", "shifted_ncst_weighted") && prior_delta_lambda > 0.0) {
    p_diag[3L * p + n_v + 1L + seq_len(p)] <- 2.0 * prior_delta_lambda
  }
  p_diag
}

.compute_df_eff <- function(best, likelihood, occ_mat, m_den_ptr,
                            w_occ, w_den, eta,
                            prior_mu_center, prior_mu_lambda,
                            prior_log_sigma_center, prior_log_sigma_lambda,
                            prior_v_lambda, prior_alpha_lambda,
                            prior_log_r_lambda, prior_beta_lambda,
                            prior_delta_lambda) {
  theta <- best$theta
  K <- length(theta)
  if (K < 1L || any(!is.finite(theta)) || !is.finite(best$loglik_unpenalised)) {
    return(NA_real_)
  }
  p <- ncol(occ_mat)
  p_diag <- .build_penalty_diag(
    likelihood = likelihood, p = p, K = K,
    prior_mu_lambda = prior_mu_lambda,
    prior_log_sigma_center = prior_log_sigma_center,
    prior_log_sigma_lambda = prior_log_sigma_lambda,
    prior_v_lambda = prior_v_lambda,
    prior_alpha_lambda = prior_alpha_lambda,
    prior_log_r_lambda = prior_log_r_lambda,
    prior_beta_lambda = prior_beta_lambda,
    prior_delta_lambda = prior_delta_lambda
  )
  if (all(p_diag == 0.0)) {
    return(as.numeric(K))
  }
  k_unpen <- sum(p_diag == 0.0)
  lik_code <- .lik_code_from_name(likelihood)
  H_pen <- .Call(
    C_xnicherrust_pen_hessian,
    lik_code,
    as.numeric(theta),
    occ_mat,
    m_den_ptr,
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
    as.numeric(prior_delta_lambda)
  )
  if (any(!is.finite(H_pen))) {
    warning("Penalized Hessian is non-finite at optimum; setting `df_eff = NA_real_`.", call. = FALSE)
    return(NA_real_)
  }
  P_mat <- diag(p_diag, nrow = K, ncol = K)
  H_unpen <- 0.5 * (H_pen + t(H_pen)) - P_mat
  eig <- eigen(H_unpen, symmetric = TRUE)
  mu_psd <- pmax(as.numeric(eig$values), 0.0)
  eps <- 1e-12 * max(1.0, max(abs(H_pen)))
  H_psd <- eig$vectors %*% diag(mu_psd + eps, nrow = K, ncol = K) %*% t(eig$vectors) + P_mat
  sol <- tryCatch(solve(H_psd, P_mat), error = function(e) NULL)
  if (is.null(sol) || any(!is.finite(sol))) {
    return(NA_real_)
  }
  df_val <- as.numeric(K) - sum(diag(sol))
  max(as.numeric(k_unpen), min(as.numeric(K), df_val))
}

.run_warm_start <- function(warm_start, is_weighted_family,
                            is_skew_family, is_skew_t_family,
                            is_power_exp_family, is_shifted_ncst_family,
                            env_occ, num_starts, breadth,
                            grad, seed, control, verbose,
                            p_occ, starts_list, eta, threads = 1L) {
  po_anchor_mu <- NULL
  po_anchor_log_sigma <- NULL

  if (!(warm_start && is_weighted_family)) {
    return(list(
      starts_list = starts_list,
      po_anchor_mu = po_anchor_mu,
      po_anchor_log_sigma = po_anchor_log_sigma
    ))
  }

  if (verbose) message("Warm-start: running presence-only fit ...")
  po_fit <- tryCatch(
    optimize_niche(
      env_occ = env_occ,
      env_m = NULL,
      num_starts = min(20L, as.integer(num_starts)),
      breadth = breadth,
      likelihood = "presence_only",
      grad = if (identical(grad, "auto")) "analytic" else grad,
      seed = seed,
      warm_start = FALSE,
      prior_log_sigma_lambda = 0.0,
      prior_mu_lambda = 0.0,
      prior_alpha_lambda = 0.0,
      control = control,
      verbose = FALSE,
      eta = eta,
      threads = threads
    ),
    error = function(e) {
      warning("Warm-start presence-only fit failed: ", conditionMessage(e),
              "; continuing with Sobol starts only.")
      NULL
    }
  )

  if (!is.null(po_fit) && po_fit$best$convergence %in% c(1L, 2L)) {
    warm_theta <- po_fit$best$theta
    po_anchor_mu <- as.numeric(warm_theta[seq_len(p_occ)])
    po_anchor_log_sigma <- as.numeric(warm_theta[p_occ + seq_len(p_occ)])

    target_len <- length(starts_list[[1L]])
    n_pad <- target_len - length(warm_theta)
    if (is_skew_family && n_pad > 0L) {
      pad_alpha <- rep(0.0, p_occ)
      pad_tail <- if (is_shifted_ncst_family) {
        c(log(10.0), rep(0.0, p_occ))
      } else if (is_skew_t_family) {
        log(10.0)
      } else if (is_power_exp_family) {
        log(0.5)
      } else {
        numeric(0L)
      }
      pad <- c(pad_alpha, pad_tail)[seq_len(n_pad)]
      warm_theta <- c(warm_theta, pad)
    }
    if (length(warm_theta) == target_len) {
      names(warm_theta) <- names(starts_list[[1L]])
      starts_list <- c(list(warm_theta), starts_list)
      if (verbose) {
        message(sprintf("Warm-start theta added (PO loglik = %.6f).", po_fit$best$loglik))
      }
    }
  }

  list(
    starts_list = starts_list,
    po_anchor_mu = po_anchor_mu,
    po_anchor_log_sigma = po_anchor_log_sigma
  )
}

.resolve_prior_centers <- function(prior_log_sigma_center, prior_mu_center,
                                   po_anchor_log_sigma, po_anchor_mu,
                                   is_ridge_weighted,
                                   prior_log_sigma_lambda, prior_mu_lambda,
                                   env_occ, p_occ) {
  ls_center <- prior_log_sigma_center
  mu_center <- prior_mu_center

  if (is.null(ls_center)) {
    if (!is.null(po_anchor_log_sigma)) {
      ls_center <- po_anchor_log_sigma
      names(ls_center) <- colnames(env_occ)
    } else if (is_ridge_weighted && prior_log_sigma_lambda > 0.0) {
      sds <- apply(as.matrix(env_occ), 2L, stats::sd, na.rm = TRUE)
      if (any(!is.finite(sds)) || any(sds <= 0.0)) {
        stop("Cannot derive default `prior_log_sigma_center`: zero or non-finite sd in env_occ.")
      }
      ls_center <- log(sds)
      names(ls_center) <- colnames(env_occ)
    } else {
      ls_center <- rep(0.0, p_occ)
    }
  }

  if (is.null(mu_center)) {
    if (!is.null(po_anchor_mu)) {
      mu_center <- po_anchor_mu
      names(mu_center) <- colnames(env_occ)
    } else if (is_ridge_weighted && prior_mu_lambda > 0.0) {
      stop("prior_mu_center is NULL and no PO warm-start is available. Enable warm_start = TRUE, pass prior_mu_center, or set prior_mu_lambda = 0.")
    } else {
      mu_center <- rep(0.0, p_occ)
    }
  }

  list(prior_log_sigma_center = ls_center, prior_mu_center = mu_center)
}

.compile_solutions_batch <- function(batch_res, starts_list) {
  S <- length(starts_list)
  pnames <- names(starts_list[[1L]])
  par_mat <- batch_res$par
  val_vec <- as.numeric(batch_res$value)
  conv_vec <- as.integer(batch_res$convergence)

  full_par <- vector("list", S)
  for (i in seq_len(S)) {
    v <- as.numeric(par_mat[, i])
    if (!is.null(pnames)) names(v) <- pnames
    full_par[[i]] <- v
  }
  logliks <- ifelse(is.finite(val_vec), -val_vec, -Inf)
  solutions <- data.frame(
    start_id = seq_len(S),
    loglik = logliks,
    convergence = conv_vec,
    stringsAsFactors = FALSE
  )
  solutions$full_par <- full_par

  ord <- order(solutions$loglik, decreasing = TRUE)
  solutions <- solutions[ord, , drop = FALSE]
  rownames(solutions) <- NULL

  conv_mask <- solutions$convergence %in% c(1L, 2L)
  best_idx <- if (any(conv_mask)) which(conv_mask)[1L] else 1L

  best <- list(
    theta = solutions$full_par[[best_idx]],
    loglik = solutions$loglik[best_idx],
    convergence = solutions$convergence[best_idx]
  )
  list(solutions = solutions, best = best)
}

.build_ic_payload <- function(best, likelihood, env_occ, env_m,
                              weighted_inputs, eta) {
  best$loglik_unpenalised <- tryCatch(
    .compute_unpenalised_loglik(
      theta = best$theta,
      likelihood = likelihood,
      env_occ = env_occ,
      env_m = env_m,
      weighted_inputs = weighted_inputs,
      eta = eta
    ),
    error = function(e) {
      warning("Could not compute un-penalised log-likelihood for logLik()/AIC()/BIC(): ",
              conditionMessage(e), call. = FALSE)
      NA_real_
    }
  )
  best$nobs <- nrow(env_occ)
  best$env_occ_fingerprint <- .env_fingerprint(env_occ)
  best$env_m_fingerprint <- if (likelihood %in% c(
    "presence_only", "skew_normal", "skew_t", "ncst",
    "power_exp_skew", "shifted_ncst"
  )) {
    NULL
  } else {
    .env_fingerprint(env_m)
  }
  best
}

optimize_niche <- function(env_occ,
                           env_m = NULL,
                           num_starts = 100L,
                           breadth = 0.1,
                           likelihood = c("weighted",
                                          "ip_weighted",
                                          "presence_only",
                                          "skew_normal",
                                          "skew_normal_weighted",
                                          "skew_t",
                                          "skew_t_weighted",
                                          "ncst",
                                          "ncst_weighted",
                                          "power_exp_skew",
                                          "power_exp_skew_weighted",
                                          "shifted_ncst",
                                          "shifted_ncst_weighted",
                                          "unweighted"),
                           grad = c("auto", "analytic", "central", "forward"),
                           m_subsample = NULL,
                           m_kde_subsample = NULL,
                           seed = NULL,
                           warm_start = TRUE,
                           prior_log_sigma_lambda = 1.0,
                           prior_log_sigma_center = NULL,
                           prior_mu_lambda = 1.0,
                           prior_mu_center = NULL,
                           prior_alpha_lambda = 0.1,
                           control = list(),
                           verbose = FALSE,
                           eta = 1.0,
                           prior_v_lambda = 0.0,
                           prior_log_r_lambda = 0.0,
                           prior_beta_lambda = 0.25,
                           prior_delta_lambda = 0.5,
                           threads = 1L) {
  if (!missing(likelihood) && is.character(likelihood) &&
      length(likelihood) == 1L && identical(likelihood, "kde_bias_corrected")) {
    likelihood <- "ip_weighted"
  }
  likelihood <- match.arg(likelihood)
  grad <- match.arg(grad)

  is_weighted_family <- likelihood %in% c(
    "ip_weighted", "weighted", "skew_normal_weighted",
    "skew_t_weighted", "ncst_weighted",
    "power_exp_skew_weighted", "shifted_ncst_weighted"
  )
  is_ridge_weighted <- likelihood %in% c(
    "weighted", "skew_normal_weighted", "skew_t_weighted", "ncst_weighted",
    "power_exp_skew_weighted", "shifted_ncst_weighted"
  )
  uses_env_m <- is_weighted_family || identical(likelihood, "unweighted")
  is_skew_family <- likelihood %in% c(
    "skew_normal", "skew_normal_weighted",
    "skew_t", "skew_t_weighted",
    "ncst", "ncst_weighted",
    "power_exp_skew", "power_exp_skew_weighted",
    "shifted_ncst", "shifted_ncst_weighted"
  )
  is_skew_t_family <- likelihood %in% c(
    "skew_t", "skew_t_weighted", "ncst", "ncst_weighted"
  )
  is_power_exp_family <- likelihood %in% c("power_exp_skew", "power_exp_skew_weighted")
  is_shifted_ncst_family <- likelihood %in% c("shifted_ncst", "shifted_ncst_weighted")

  if (!is.numeric(eta) || length(eta) != 1L || !is.finite(eta) || eta <= 0.0) {
    stop("`eta` must be a single positive finite number.")
  }
  if (!is.numeric(threads) || length(threads) != 1L || !is.finite(threads) || threads < 0L) {
    stop("`threads` must be a single non-negative integer.")
  }

  occ_mat <- as.matrix(env_occ)
  storage.mode(occ_mat) <- "double"
  p_occ <- ncol(occ_mat)
  env_m_use <- env_m

  if (uses_env_m) {
    if (is.null(env_m_use)) {
      stop("env_m must be provided for likelihood '", likelihood, "'")
    }
    m_mat <- as.matrix(env_m_use)
    storage.mode(m_mat) <- "double"
    if (ncol(m_mat) != p_occ) {
      stop("env_occ and env_m must have the same number of columns")
    }
    cn_occ <- colnames(occ_mat)
    cn_m <- colnames(m_mat)
    if (!is.null(cn_occ) || !is.null(cn_m)) {
      if (!identical(sort(cn_occ), sort(cn_m))) {
        stop("env_occ and env_m must have the same variables (column names)")
      }
      if (!identical(cn_occ, cn_m)) {
        m_mat <- m_mat[, cn_occ, drop = FALSE]
      }
    }
    env_m_use <- m_mat
  } else {
    env_m_use <- NULL
  }

  if (!is.numeric(breadth) || length(breadth) != 1L || breadth <= 0.0 || breadth >= 0.5) {
    stop("breadth must be a single number in (0, 0.5)")
  }
  for (pair in list(
    list(val = prior_log_sigma_lambda, nm = "prior_log_sigma_lambda"),
    list(val = prior_mu_lambda, nm = "prior_mu_lambda"),
    list(val = prior_v_lambda, nm = "prior_v_lambda"),
    list(val = prior_alpha_lambda, nm = "prior_alpha_lambda"),
    list(val = prior_log_r_lambda, nm = "prior_log_r_lambda"),
    list(val = prior_beta_lambda, nm = "prior_beta_lambda"),
    list(val = prior_delta_lambda, nm = "prior_delta_lambda")
  )) {
    if (!is.numeric(pair$val) || length(pair$val) != 1L || !is.finite(pair$val) || pair$val < 0.0) {
      stop(sprintf("`%s` must be a single non-negative finite number.", pair$nm))
    }
  }
  for (pair in list(
    list(val = prior_log_sigma_center, nm = "prior_log_sigma_center"),
    list(val = prior_mu_center, nm = "prior_mu_center")
  )) {
    if (!is.null(pair$val)) {
      if (!is.numeric(pair$val) || length(pair$val) != p_occ || any(!is.finite(pair$val))) {
        stop(sprintf("`%s` must be a finite numeric vector of length ncol(env_occ).", pair$nm))
      }
    }
  }

  resolved_grad <- if (identical(grad, "auto")) "analytic" else grad
  grad_code <- switch(
    resolved_grad,
    analytic = 0L,
    central = 1L,
    forward = 2L
  )

  quant_vec <- c(breadth, 0.5, 1.0 - breadth)
  starts_df <- start_theta_multiple(
    env_data = occ_mat,
    num_starts = num_starts,
    quant_vec = quant_vec,
    method = "sobol",
    skew = is_skew_family,
    skew_t = is_skew_t_family,
    power_exp = is_power_exp_family,
    shifted_ncst = is_shifted_ncst_family
  )
  starts_list <- lapply(seq_len(nrow(starts_df)), function(i) {
    v <- as.numeric(starts_df[i, , drop = TRUE])
    names(v) <- colnames(starts_df)
    v
  })

  default_ctrl <- list(
    grad = "central",
    gradstep = c(1e-6, 1e-8),
    grtol = 1e-4,
    xtol = 1e-8,
    stepmax = 5,
    maxeval = 2000L
  )
  ctrl <- utils::modifyList(default_ctrl, control)
  if (!is.null(ctrl$maxeval)) ctrl$maxeval <- as.integer(ctrl$maxeval)
  if (is.null(ctrl$gradstep)) ctrl$gradstep <- c(1e-6, 1e-8)

  weighted_inputs <- NULL
  if (is_weighted_family) {
    weighted_inputs <- .resolve_weighted_inputs(
      env_occ = occ_mat,
      env_m = env_m_use,
      m_subsample = m_subsample,
      m_kde_subsample = m_kde_subsample,
      seed = seed
    )
  }

  ws <- .run_warm_start(
    warm_start = warm_start,
    is_weighted_family = is_ridge_weighted,
    is_skew_family = is_skew_family,
    is_skew_t_family = is_skew_t_family,
    is_power_exp_family = is_power_exp_family,
    is_shifted_ncst_family = is_shifted_ncst_family,
    env_occ = occ_mat,
    num_starts = num_starts,
    breadth = breadth,
    grad = grad,
    seed = seed,
    control = control,
    verbose = verbose,
    p_occ = p_occ,
    starts_list = starts_list,
    eta = eta,
    threads = threads
  )
  starts_list <- ws$starts_list

  priors <- .resolve_prior_centers(
    prior_log_sigma_center = prior_log_sigma_center,
    prior_mu_center = prior_mu_center,
    po_anchor_log_sigma = ws$po_anchor_log_sigma,
    po_anchor_mu = ws$po_anchor_mu,
    is_ridge_weighted = is_ridge_weighted,
    prior_log_sigma_lambda = prior_log_sigma_lambda,
    prior_mu_lambda = prior_mu_lambda,
    env_occ = occ_mat,
    p_occ = p_occ
  )
  ls_center <- priors$prior_log_sigma_center
  mu_center <- priors$prior_mu_center

  plsl <- if (is_ridge_weighted) as.numeric(prior_log_sigma_lambda) else 0.0
  pml <- if (is_ridge_weighted) as.numeric(prior_mu_lambda) else 0.0
  pvl <- as.numeric(prior_v_lambda)
  pal <- if (is_skew_family) as.numeric(prior_alpha_lambda) else 0.0
  prl <- if (is_skew_t_family || is_shifted_ncst_family) as.numeric(prior_log_r_lambda) else 0.0
  pbl <- if (is_power_exp_family) as.numeric(prior_beta_lambda) else 0.0
  pdl <- if (is_shifted_ncst_family) as.numeric(prior_delta_lambda) else 0.0
  plsc <- if (plsl > 0.0) as.numeric(ls_center) else NULL
  pmc <- if (pml > 0.0) as.numeric(mu_center) else NULL

  m_den_ptr <- if (!is.null(weighted_inputs)) {
    weighted_inputs$m_den
  } else if (identical(likelihood, "unweighted")) {
    env_m_use
  } else {
    NULL
  }
  w_occ_ptr <- if (!is.null(weighted_inputs)) weighted_inputs$w_occ else NULL
  w_den_ptr <- if (!is.null(weighted_inputs)) weighted_inputs$w_den else NULL

  starts_mat <- do.call(cbind, lapply(starts_list, as.numeric))
  storage.mode(starts_mat) <- "double"
  if (any(!is.finite(starts_mat))) stop("All starting parameters must be finite")

  lik_code <- .lik_code_from_name(likelihood)
  ctrl_vec <- as.numeric(c(ctrl$grtol, ctrl$xtol, ctrl$stepmax, ctrl$maxeval))

  batch_res <- .Call(
    C_xnicherrust_optimize_batch,
    lik_code,
    grad_code,
    starts_mat,
    occ_mat,
    m_den_ptr,
    w_occ_ptr,
    w_den_ptr,
    as.numeric(eta),
    as.numeric(ctrl$gradstep),
    pmc,
    pml,
    plsc,
    plsl,
    pvl,
    pal,
    prl,
    pbl,
    pdl,
    ctrl_vec,
    as.integer(threads)
  )

  compiled <- .compile_solutions_batch(batch_res, starts_list)
  solutions <- compiled$solutions
  best <- .build_ic_payload(
    best = compiled$best,
    likelihood = likelihood,
    env_occ = occ_mat,
    env_m = env_m_use,
    weighted_inputs = weighted_inputs,
    eta = eta
  )

  df_eff <- .compute_df_eff(
    best = best,
    likelihood = likelihood,
    occ_mat = occ_mat,
    m_den_ptr = m_den_ptr,
    w_occ = w_occ_ptr,
    w_den = w_den_ptr,
    eta = eta,
    prior_mu_center = pmc,
    prior_mu_lambda = pml,
    prior_log_sigma_center = plsc,
    prior_log_sigma_lambda = plsl,
    prior_v_lambda = pvl,
    prior_alpha_lambda = pal,
    prior_log_r_lambda = prl,
    prior_beta_lambda = pbl,
    prior_delta_lambda = pdl
  )
  best$df_eff <- df_eff
  best$AIC_eff <- if (is.finite(df_eff) && is.finite(best$loglik_unpenalised)) {
    -2.0 * best$loglik_unpenalised + 2.0 * df_eff
  } else {
    NA_real_
  }
  best$BIC_eff <- if (is.finite(df_eff) && is.finite(best$loglik_unpenalised)) {
    -2.0 * best$loglik_unpenalised + log(best$nobs) * df_eff
  } else {
    NA_real_
  }

  fit_args <- list(
    num_starts = num_starts,
    breadth = breadth,
    likelihood = likelihood,
    grad = resolved_grad,
    m_subsample = m_subsample,
    m_kde_subsample = m_kde_subsample,
    seed = seed,
    warm_start = warm_start,
    prior_log_sigma_lambda = plsl,
    prior_log_sigma_center = ls_center,
    prior_mu_lambda = pml,
    prior_mu_center = mu_center,
    prior_v_lambda = pvl,
    prior_alpha_lambda = pal,
    prior_log_r_lambda = prl,
    prior_beta_lambda = pbl,
    prior_delta_lambda = pdl,
    user_supplied_mu_center = !is.null(prior_mu_center),
    user_supplied_ls_center = !is.null(prior_log_sigma_center),
    control = control,
    eta = eta
  )

  if (verbose) {
    message(sprintf("Best log-likelihood: %.6f (convergence = %d, df_eff = %.2f)",
                    best$loglik, best$convergence, df_eff))
  }

  out <- new_xnicher(
    solutions = solutions,
    best = best,
    likelihood = likelihood,
    n_starts = length(starts_list),
    var_names = colnames(occ_mat),
    eta = eta
  )
  out$df_eff <- df_eff
  out$params <- .recover_niche_params(out)
  out$fit_args <- fit_args
  out
}
