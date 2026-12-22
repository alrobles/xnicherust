# S3 class system, model assessment, information criteria, and cross-validation.

new_xnicher <- function(
  solutions,
  best,
  likelihood,
  n_starts,
  var_names = NULL,
  eta = 1.0
) {
  stopifnot(n_starts >= 1L, eta > 0.0, !anyNA(n_starts), all(is.finite(eta)))
  if (!is.numeric(eta) || length(eta) != 1L || !is.finite(eta) || eta <= 0.0) {
    stop("`eta` must be a single positive finite number.")
  }
  structure(
    list(
      solutions = solutions,
      best = best,
      likelihood = likelihood,
      n_starts = as.integer(n_starts),
      var_names = if (is.null(var_names)) NULL else as.character(var_names),
      eta = as.numeric(eta),
      df_eff = if (!is.null(best$df_eff)) as.numeric(best$df_eff) else NA_real_
    ),
    class = "xnicher"
  )
}

print.xnicher <- function(x, ...) {
  n_conv <- sum(x$solutions$convergence %in% c(1L, 2L), na.rm = TRUE)
  cat("-- xnicher optimization result --\n")
  cat("  Likelihood :", x$likelihood, "\n")
  cat("  Starts     :", x$n_starts, "(converged:", n_conv, ")\n")
  cat("  Best loglik:", round(x$best$loglik, 6L), "\n")
  cat("  Convergence:", x$best$convergence, "\n")
  if (!is.null(x$best$df_eff) && is.finite(x$best$df_eff)) {
    cat("  df (eff)   :", round(x$best$df_eff, 3L), "/", length(x$best$theta), "\n")
  }
  if (!is.null(x$eta)) {
    cat("  eta        :", x$eta, "\n")
  }
  if (!is.null(x$var_names)) {
    cat("  Variables  :", paste(x$var_names, collapse = ", "), "\n")
  }
  invisible(x)
}

assess <- function(x, ...) {
  UseMethod("assess")
}

assess.xnicher <- function(
  x,
  tol_gap = 0.01,
  tol_dist = 0.05,
  min_converged = 2L,
  ...
) {
  stopifnot(tol_gap >= 0.0, tol_dist >= 0.0, min_converged >= 1L, all(is.finite(tol_gap)), all(is.finite(tol_dist)), !anyNA(min_converged))
  if (min_converged < 1L) {
    stop("`min_converged` must be at least 1.")
  }
  sols <- x$solutions
  conv <- sols[sols$convergence %in% c(1L, 2L), , drop = FALSE]
  n_conv <- nrow(conv)
  best_ll <- if (n_conv > 0L) max(conv$loglik) else x$best$loglik
  df_nom <- length(x$best$theta)
  df_eff <- if (!is.null(x$best$df_eff)) as.numeric(x$best$df_eff) else as.numeric(df_nom)
  aic_eff <- if (!is.null(x$best$AIC_eff)) as.numeric(x$best$AIC_eff) else NA_real_
  bic_eff <- if (!is.null(x$best$BIC_eff)) as.numeric(x$best$BIC_eff) else NA_real_

  if (n_conv < min_converged) {
    return(list(
        flag = "needs_more_starts",
        recommendation = paste0("Fewer than ", min_converged, " solutions converged. Increase num_starts."),
        gap = NA_real_,
        rel_gap = NA_real_,
        n_converged = n_conv,
        best_loglik = best_ll,
        df = df_nom,
        df_eff = df_eff,
        AIC_eff = aic_eff,
        BIC_eff = bic_eff
    ))
  }

  gap <- NA_real_
  rel_gap <- NA_real_
  if (n_conv >= 2L) {
    sorted_ll <- sort(conv$loglik, decreasing = TRUE)
    gap <- sorted_ll[1L] - sorted_ll[2L]
    rel_gap <- abs(gap) /(abs(best_ll) + .Machine$double.eps)
  }

  flag <- "accepted_noise"
  rec <- "Single converged solution accepted; gap analysis requires at least two converged starts."
  if (!is.na(rel_gap)) {
    if (rel_gap <= tol_gap) {
      flag <- "accepted_global"
      rec <- "Global optimum likely found: multiple converged starts agree closely."
    } else if (rel_gap <= tol_dist) {
      flag <- "accepted_noise"
      rec <- "Good solution found with minor numerical noise across starts."
    } else {
      flag <- "suggest_average"
      rec <- "Converged solutions spread widely. Consider averaging theta vectors or increasing num_starts."
    }
  }

  list(
    flag = flag,
    recommendation = rec,
    gap = gap,
    rel_gap = rel_gap,
    n_converged = n_conv,
    best_loglik = best_ll,
    df = df_nom,
    df_eff = df_eff,
    AIC_eff = aic_eff,
    BIC_eff = bic_eff
  )
}

logLik.xnicher <- function(object, effective_df = FALSE, ...) {
  stopifnot(!anyNA(effective_df))
  if (is.null(object$best$loglik_unpenalised)) {
    stop("This xnicher object lacks `best$loglik_unpenalised`. Refit to use logLik()/AIC()/BIC().")
  }
  if (is.null(object$best$nobs)) {
    stop("This xnicher object lacks `best$nobs`. Refit to use logLik()/AIC()/BIC().")
  }
  df_val <- if (isTRUE(effective_df)) {
    if (!is.null(object$best$df_eff) && is.finite(object$best$df_eff)) {
      as.numeric(object$best$df_eff)
    } else {
      as.numeric(length(object$best$theta))
    }
  } else {
    length(object$best$theta)
  }
  structure(
    as.numeric(object$best$loglik_unpenalised),
    df = df_val,
    nobs = as.integer(object$best$nobs),
    class = "logLik"
  )
}

nobs.xnicher <- function(object, ...) {
  if (is.null(object$best$nobs)) {
    stop("This xnicher object lacks `best$nobs`. Refit to use nobs().")
  }
  as.integer(object$best$nobs)
}

AIC.xnicher <- function(object, ..., k = 2.0, effective_df = FALSE) {
  stopifnot(all(is.finite(k)), !anyNA(effective_df))
  fits <- c(list(object), list(...))
  mc <- match.call(expand.dots = TRUE)
  mc_args <- as.list(mc[-1L])
  arg_nms <- names(mc_args)
  if (is.null(arg_nms)) arg_nms <- rep("", length(mc_args))
  keep <- !(arg_nms %in% c("k", "effective_df"))
  call_nms <- as.character(mc_args[keep])
  lls <- lapply(fits, function(f) stats::logLik(f, effective_df = effective_df))
  vals <- vapply(lls, function(x) {
      -2.0 * as.numeric(x) + k * as.numeric(attr(x, "df"))
    }, numeric(1L))
  if (length(fits) == 1L) return(vals[[1L]])
  data.frame(
    df = vapply(lls, function(x) as.numeric(attr(x, "df")), numeric(1L)),
    AIC = vals,
    row.names = call_nms
  )
}

BIC.xnicher <- function(object, ..., effective_df = FALSE) {
  stopifnot(!anyNA(effective_df))
  fits <- c(list(object), list(...))
  mc <- match.call(expand.dots = TRUE)
  mc_args <- as.list(mc[-1L])
  arg_nms <- names(mc_args)
  if (is.null(arg_nms)) arg_nms <- rep("", length(mc_args))
  keep <- !(arg_nms %in% c("effective_df"))
  call_nms <- as.character(mc_args[keep])
  lls <- lapply(fits, function(f) stats::logLik(f, effective_df = effective_df))
  vals <- vapply(lls, function(x) {
      -2.0 * as.numeric(x) + log(attr(x, "nobs")) * as.numeric(attr(x, "df"))
    }, numeric(1L))
  if (length(fits) == 1L) return(vals[[1L]])
  data.frame(
    df = vapply(lls, function(x) as.numeric(attr(x, "df")), numeric(1L)),
    BIC = vals,
    row.names = call_nms
  )
}

compare_xnicher <- function(
  ...,
  sort_by = c("AIC", "BIC", "AIC_eff", "BIC_eff", "loglik"),
  criterion = NULL,
  comparison_basis = c("unpenalised", "penalised")
) {
  stopifnot(!anyNA(sort_by), !anyNA(comparison_basis))
  sort_by <- match.arg(sort_by)
  if (!is.null(criterion)) {
    sort_by <- match.arg(criterion, c("AIC", "BIC", "AIC_eff", "BIC_eff", "loglik"))
  }
  comparison_basis <- match.arg(comparison_basis)
  args <- list(...)
  if (length(args) == 1L && is.list(args[[1L]]) && !inherits(args[[1L]], "xnicher")) {
    args <- args[[1L]]
  }
  if (length(args) < 2L) {
    stop("compare_xnicher() requires at least two `xnicher` objects.")
  }
  is_x <- vapply(args, inherits, logical(1L), what = "xnicher")
  if (!all(is_x)) {
    stop("All arguments to compare_xnicher() must be `xnicher` objects.")
  }
  nm <- names(args)
  if (is.null(nm)) nm <- rep("", length(args))
  nm[nm == ""] <- paste0("fit", which(nm == ""))

  nobs_vec <- vapply(args, function(x) {
      if (is.null(x$best$nobs)) NA_integer_ else as.integer(x$best$nobs)
    }, integer(1L))
  if (anyNA(nobs_vec)) {
    stop("One or more fits lack `best$nobs`; refit before calling compare_xnicher().")
  }
  if (length(unique(nobs_vec)) > 1L) {
    stop("Fits have different `nobs` (", paste(nobs_vec, collapse = ", "), "); IC values are not comparable.")
  }
  vn0 <- args[[1L]]$var_names
  for (i in seq_along(args)[-1L]) {
    if (!identical(args[[i]]$var_names, vn0)) {
      stop("Fits have different `var_names`; IC values are not comparable.")
    }
  }

  occ_fps <- lapply(args, function(x) x$best$env_occ_fingerprint)
  if (any(vapply(occ_fps, is.null, logical(1L)))) {
    stop("One or more fits lack `best$env_occ_fingerprint`.")
  }
  for (i in seq_along(args)[-1L]) {
    if (!identical(occ_fps[[i]], occ_fps[[1L]])) {
      stop("Fits used different `env_occ`; IC values are not comparable.")
    }
  }

  m_fps <- lapply(args, function(x) x$best$env_m_fingerprint)
  has_m <- !vapply(m_fps, is.null, logical(1L))
  if (any(has_m)) {
    nz <- which(has_m)
    ref_m <- m_fps[[nz[1L]]]
    for (j in nz[-1L]) {
      if (!identical(m_fps[[j]], ref_m)) {
        stop("Fits used different `env_m`; IC values are not comparable.")
      }
    }
    if (!all(has_m)) {
      warning("Mixing fits with and without `env_m`; interpret AIC/BIC differences across likelihood scales with care.",
        call. = FALSE)
    }
  }

  rows <- lapply(seq_along(args), function(i) {
      x <- args[[i]]
      ll <- stats::logLik(x)
      df <- as.integer(attr(ll, "df"))
      df_eff <- if (!is.null(x$best$df_eff) && is.finite(x$best$df_eff)) {
        as.numeric(x$best$df_eff)
      } else {
        as.numeric(df)
      }
      n <- as.integer(attr(ll, "nobs"))
      ll_unpen <- as.numeric(ll)
      ll_basis <- if (identical(comparison_basis, "penalised")) {
        as.numeric(x$best$loglik)
      } else {
        ll_unpen
      }
      data.frame(
        model = nm[i],
        likelihood = x$likelihood,
        loglik = ll_basis,
        df = df,
        df_eff = df_eff,
        nobs = n,
        AIC = -2.0 * ll_basis + 2.0 * df,
        AIC_eff = -2.0 * ll_unpen + 2.0 * df_eff,
        BIC = -2.0 * ll_basis + log(n) * df,
        BIC_eff = -2.0 * ll_unpen + log(n) * df_eff,
        convergence = as.integer(x$best$convergence),
        stringsAsFactors = FALSE
      )
    })
  out <- do.call(rbind, rows)
  out$dAIC <- out$AIC - min(out$AIC, na.rm = TRUE)
  out$dAIC_eff <- out$AIC_eff - min(out$AIC_eff, na.rm = TRUE)
  out$dBIC <- out$BIC - min(out$BIC, na.rm = TRUE)
  out$dBIC_eff <- out$BIC_eff - min(out$BIC_eff, na.rm = TRUE)
  w_unnorm <- exp(-out$dAIC / 2.0)
  out$weight_AIC <- w_unnorm / sum(w_unnorm, na.rm = TRUE)
  w_eff_unnorm <- exp(-out$dAIC_eff / 2.0)
  out$weight_AIC_eff <- w_eff_unnorm / sum(w_eff_unnorm, na.rm = TRUE)

  ord <- switch(sort_by,
    AIC = order(out$AIC),
    BIC = order(out$BIC),
    AIC_eff = order(out$AIC_eff),
    BIC_eff = order(out$BIC_eff),
    loglik = order(-out$loglik)
  )
  out <- out[ord, , drop = FALSE]
  rownames(out) <- NULL
  out <- out[, c(
      "model", "likelihood", "loglik", "df", "df_eff", "nobs",
      "AIC", "dAIC", "AIC_eff", "dAIC_eff",
      "BIC", "dBIC", "BIC_eff", "dBIC_eff",
      "weight_AIC", "weight_AIC_eff", "convergence"
    ), drop = FALSE]
  attr(out, "comparison_basis") <- comparison_basis
  out
}

cv_xnicher <- function(
  fit,
  env_occ,
  env_m = NULL,
  type = c("kfold", "loo", "block"),
  k = 5L,
  seed = NULL,
  num_starts_cv = 1L,
  verbose = FALSE,
  ucminf_control = list(maxeval = 500L),
  fold_ids = NULL,
  threads = 1L
) {
  stopifnot(k >= 2L, num_starts_cv >= 1L, threads >= 0L, !anyNA(type), !anyNA(k), !anyNA(num_starts_cv), !anyNA(verbose), !anyNA(threads))
  if (!inherits(fit, "xnicher")) {
    stop("`fit` must be a `xnicher` object returned by optimize_niche().")
  }
  if (is.null(fit$fit_args)) {
    stop("This xnicher object lacks `fit_args`. Refit to use cv_xnicher().")
  }
  type_missing <- missing(type)
  type <- match.arg(type)
  if (!is.numeric(threads) || length(threads) != 1L || !is.finite(threads) || threads < 0L) {
    stop("`threads` must be a single non-negative integer.")
  }

  args <- fit$fit_args
  likelihood <- as.character(args$likelihood)
  weighted_fams <- c(
    "ip_weighted", "weighted", "skew_normal_weighted",
    "skew_t_weighted", "ncst_weighted",
    "power_exp_skew_weighted", "shifted_ncst_weighted"
  )
  uses_env_m <-(likelihood %in% weighted_fams) || identical(likelihood, "unweighted")

  if (is.null(fit$best$env_occ_fingerprint)) {
    stop("Fit lacks `env_occ_fingerprint`.")
  }
  if (!identical(.env_fingerprint(env_occ), fit$best$env_occ_fingerprint)) {
    stop("`env_occ` does not match the data the fit was trained on (fingerprint mismatch).")
  }
  if (uses_env_m) {
    if (is.null(env_m)) {
      stop("`env_m` is required for likelihood '", likelihood, "'.")
    }
    if (!identical(.env_fingerprint(env_m), fit$best$env_m_fingerprint)) {
      stop("`env_m` does not match the data the fit was trained on (fingerprint mismatch).")
    }
  }

  if (!is.numeric(num_starts_cv) || length(num_starts_cv) != 1L ||
    num_starts_cv < 1L || !is.finite(num_starts_cv)) {
    stop("`num_starts_cv` must be a positive integer.")
  }
  nscv <- as.integer(num_starts_cv)

  occ_mat <- as.matrix(env_occ)
  storage.mode(occ_mat) <- "double"
  n_occ <- as.integer(nrow(occ_mat))
  p_occ <- as.integer(ncol(occ_mat))

  u_folds <- integer(0L)
  fold_id_zero <- integer(n_occ)
  k_eff <- 0L
  seed_used <- NA_integer_

  if (!is.null(fold_ids)) {
    if (!type_missing && identical(type, "loo")) {
      stop("Cannot specify both `fold_ids` and `type = 'loo'`.")
    }
    if (is.matrix(fold_ids) || is.factor(fold_ids) || is.list(fold_ids) ||
      !is.numeric(fold_ids) || length(fold_ids) != n_occ ||
      anyNA(fold_ids) || any(!is.finite(fold_ids)) ||
      any(fold_ids != floor(fold_ids))) {
      stop("`fold_ids` must be a finite integer vector of length nrow(env_occ).")
    }
    fids <- as.integer(fold_ids)
    u_folds <- sort(unique(fids))
    k_eff <- length(u_folds)
    if (k_eff < 2L) {
      stop("`fold_ids` must define at least 2 distinct folds.")
    }
    fold_id_zero <- match(fids, u_folds) - 1L
    counts <- tabulate(fold_id_zero + 1L, nbins = k_eff)
    if (any(counts < 1L) || any((n_occ - counts) < 2L)) {
      stop("Every fold in `fold_ids` must leave at least 2 training observations.")
    }
    if (any((n_occ - counts) <= p_occ)) {
      warning("One or more block-CV folds have n_train <= ncol(env_occ).", call. = FALSE)
    }
    type <- "block"
  } else if (identical(type, "loo")) {
    k_eff <- n_occ
    fold_id_zero <- seq_len(n_occ) - 1L
    u_folds <- seq_len(n_occ)
  } else {
    if (!is.numeric(k) || length(k) != 1L || k < 2L || k > n_occ) {
      stop(sprintf("`k` must be an integer in [2, n_occ=%d].", n_occ))
    }
    k_int <- as.integer(k)
    if (!is.null(seed)) {
      seed_used <- as.integer(seed)
      set.seed(seed_used)
    }
    perm <- sample.int(n_occ)
    groups <- cut(seq_along(perm), breaks = k_int, labels = FALSE)
    fold_id_zero[perm] <- as.integer(groups) - 1L
    k_eff <- k_int
    u_folds <- seq_len(k_eff)
  }

  wi_full <- if (likelihood %in% weighted_fams) {
    .resolve_weighted_inputs(
      env_occ = occ_mat,
      env_m = env_m,
      m_subsample = args$m_subsample,
      m_kde_subsample = args$m_kde_subsample,
      seed = args$seed
    )
  } else {
    NULL
  }

  m_den_ptr <- NULL
  if (!is.null(wi_full)) {
    m_den_ptr <- wi_full$m_den
  } else if (identical(likelihood, "unweighted") && !is.null(env_m)) {
    m_tmp <- as.matrix(env_m)
    storage.mode(m_tmp) <- "double"
    m_den_ptr <- m_tmp
  }

  is_skew_family <- likelihood %in% c(
    "skew_normal", "skew_normal_weighted",
    "skew_t", "skew_t_weighted",
    "ncst", "ncst_weighted",
    "power_exp_skew", "power_exp_skew_weighted",
    "shifted_ncst", "shifted_ncst_weighted"
  )
  is_skew_t_family <- likelihood %in% c("skew_t", "skew_t_weighted", "ncst", "ncst_weighted")
  is_power_exp_family <- likelihood %in% c("power_exp_skew", "power_exp_skew_weighted")
  is_shifted_ncst_family <- likelihood %in% c("shifted_ncst", "shifted_ncst_weighted")

  theta_init <- as.numeric(fit$best$theta)
  n_theta <- length(theta_init)
  mu_centers_mat <- matrix(0.0, nrow = p_occ, ncol = k_eff)
  ls_centers_mat <- matrix(0.0, nrow = p_occ, ncol = k_eff)
  starts_all_mat <- matrix(0.0, nrow = n_theta, ncol = k_eff * nscv)
  quant_vec <- c(args$breadth, 0.5, 1.0 - args$breadth)

  for (f in seq_len(k_eff)) {
    tr_mask <-(fold_id_zero !=(f - 1L))
    tr_occ <- occ_mat[tr_mask, , drop = FALSE]
    if (isTRUE(args$user_supplied_mu_center)) {
      mu_centers_mat[, f] <- as.numeric(args$prior_mu_center)
    } else {
      mu_centers_mat[, f] <- colMeans(tr_occ, na.rm = TRUE)
    }
    if (isTRUE(args$user_supplied_ls_center)) {
      ls_centers_mat[, f] <- as.numeric(args$prior_log_sigma_center)
    } else {
      sds_tr <- apply(tr_occ, 2L, stats::sd, na.rm = TRUE)
      sds_tr[!is.finite(sds_tr) | sds_tr <= 0.0] <- 1.0
      ls_centers_mat[, f] <- log(pmax(sds_tr, 1e-6))
    }

    if (nscv == 1L) {
      starts_all_mat[, f] <- theta_init
    } else {
      st_df <- start_theta_multiple(
        env_data = tr_occ,
        num_starts = num_starts_cv,
        quant_vec = quant_vec,
        method = "sobol",
        skew = is_skew_family,
        skew_t = is_skew_t_family,
        power_exp = is_power_exp_family,
        shifted_ncst = is_shifted_ncst_family
      )
      col_start <-(f - 1L) * nscv + 1L
      col_end <- f * nscv
      starts_all_mat[, col_start:col_end] <- t(as.matrix(st_df))
      starts_all_mat[, col_start] <- theta_init
    }
  }

  base_ctrl <- list(grtol = 1e-4, xtol = 1e-8, stepmax = 5.0, maxeval = 500L, gradstep = c(1e-6, 1e-8))
  if (!is.null(args$control)) base_ctrl <- utils::modifyList(base_ctrl, args$control)
  ctrl <- utils::modifyList(base_ctrl, ucminf_control)
  gs <- if (!is.null(ctrl$gradstep)) as.numeric(ctrl$gradstep) else c(1e-6, 1e-8)

  lik_code <- .lik_code_from_name(likelihood)
  grad_code <- switch(as.character(args$grad), analytic = 0L, central = 1L, forward = 2L, 0L)
  pvl <- if (!is.null(args$prior_v_lambda)) as.numeric(args$prior_v_lambda) else 0.0
  prl <- if (!is.null(args$prior_log_r_lambda)) as.numeric(args$prior_log_r_lambda) else 0.0
  pbl <- if (!is.null(args$prior_beta_lambda)) as.numeric(args$prior_beta_lambda) else 0.0
  pdl <- if (!is.null(args$prior_delta_lambda)) as.numeric(args$prior_delta_lambda) else 0.0

  if (verbose) {
    message(sprintf("[cv_xnicher] running %d folds x %d starts (threads = %d) ...",
        k_eff, nscv, as.integer(threads)))
  }

  cv_res <- .Call(
    C_xnicherrust_cv_batch,
    lik_code,
    grad_code,
    as.integer(fold_id_zero),
    as.integer(k_eff),
    starts_all_mat,
    occ_mat,
    m_den_ptr,
    if (!is.null(wi_full)) wi_full$w_occ else NULL,
    if (!is.null(wi_full)) wi_full$w_den else NULL,
    as.numeric(args$eta),
    gs,
    mu_centers_mat,
    as.numeric(args$prior_mu_lambda),
    ls_centers_mat,
    as.numeric(args$prior_log_sigma_lambda),
    pvl,
    as.numeric(args$prior_alpha_lambda),
    prl,
    as.numeric(c(pbl, pdl)),
    as.numeric(c(ctrl$grtol, ctrl$xtol, ctrl$stepmax, ctrl$maxeval, as.integer(threads)))
  )

  test_ll <- as.numeric(cv_res$test_loglik)
  test_ll[!is.finite(test_ll)] <- NA_real_
  per_fold_df <- data.frame(
    fold = seq_len(k_eff),
    fold_id = u_folds,
    n_test = as.integer(cv_res$n_test),
    loglik_test = test_ll,
    convergence = as.integer(cv_res$convergence),
    stringsAsFactors = FALSE
  )

  n_failed <- sum(is.na(per_fold_df$loglik_test))
  if (n_failed > 0L) {
    warning(n_failed, " fold(s) returned NA and were excluded from the cross-validation log-likelihood.")
  }
  cv_total <- sum(per_fold_df$loglik_test, na.rm = TRUE)
  out <- list(
    cv_loglik = cv_total,
    cv_loglik_mean = cv_total / n_occ,
    per_fold = per_fold_df,
    type = type,
    k = k_eff,
    seed = seed_used,
    likelihood = likelihood
  )
  class(out) <- "xnicher_cv"
  out
}

print.xnicher_cv <- function(x, ...) {
  cat("-- xnicher_cv result --\n")
  cat("  Type     :", x$type, if (x$type %in% c("kfold", "block")) paste0("(k = ", x$k, ")") else "", "\n")
  cat("  Family   :", x$likelihood, "\n")
  cat("  Folds    :", nrow(x$per_fold), "\n")
  cat("  CV loglik:", round(x$cv_loglik, 4L), "(per-occ:", round(x$cv_loglik_mean, 4L), ")\n")
  if (anyNA(x$per_fold$loglik_test)) {
    cat("  Warning  :", sum(is.na(x$per_fold$loglik_test)), "fold(s) returned NA loglik.\n")
  }
  invisible(x)
}
