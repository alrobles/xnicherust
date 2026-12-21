# S3 class system, model assessment, information criteria, and cross-validation.

new_xnicher <- function(solutions, best, likelihood, n_starts,
                        var_names = NULL, eta = 1.0) {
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
      eta = as.numeric(eta)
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
  if (!is.null(x$eta)) {
    cat("  eta        :", x$eta, "\n")
  }
  if (!is.null(x$var_names)) {
    cat("  Variables  :", paste(x$var_names, collapse = ", "), "\n")
  }
  invisible(x)
}

assess <- function(x, ...) UseMethod("assess")

assess.xnicher <- function(x, tol_gap = 0.01, tol_dist = 0.05, min_converged = 2L, ...) {
  if (min_converged < 1L) {
    stop("`min_converged` must be at least 1.")
  }
  sols <- x$solutions
  conv <- sols[sols$convergence %in% c(1L, 2L), , drop = FALSE]
  n_conv <- nrow(conv)
  best_ll <- if (n_conv > 0L) max(conv$loglik) else x$best$loglik

  if (n_conv < min_converged) {
    return(list(
      flag = "needs_more_starts",
      recommendation = paste0("Fewer than ", min_converged, " solutions converged. Increase num_starts."),
      gap = NA_real_,
      rel_gap = NA_real_,
      n_converged = n_conv,
      best_loglik = best_ll
    ))
  }

  gap <- NA_real_
  rel_gap <- NA_real_
  if (n_conv >= 2L) {
    sorted_ll <- sort(conv$loglik, decreasing = TRUE)
    gap <- sorted_ll[1L] - sorted_ll[2L]
    rel_gap <- abs(gap) / (abs(best_ll) + .Machine$double.eps)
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
    best_loglik = best_ll
  )
}

logLik.xnicher <- function(object, ...) {
  if (is.null(object$best$loglik_unpenalised)) {
    stop("This xnicher object lacks `best$loglik_unpenalised`. Refit to use logLik()/AIC()/BIC().")
  }
  if (is.null(object$best$nobs)) {
    stop("This xnicher object lacks `best$nobs`. Refit to use logLik()/AIC()/BIC().")
  }
  structure(
    as.numeric(object$best$loglik_unpenalised),
    df = length(object$best$theta),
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

AIC.xnicher <- function(object, ..., k = 2) {
  fits <- c(list(object), list(...))
  mc <- match.call(expand.dots = TRUE)
  mc_args <- as.list(mc[-1L])
  call_nms <- as.character(mc_args[names(mc_args) != "k"])
  lls <- lapply(fits, stats::logLik)
  vals <- vapply(lls, function(x) {
    -2.0 * as.numeric(x) + k * attr(x, "df")
  }, numeric(1L))
  if (length(fits) == 1L) return(vals[[1L]])
  data.frame(
    df = vapply(lls, function(x) as.integer(attr(x, "df")), integer(1L)),
    AIC = vals,
    row.names = call_nms
  )
}

BIC.xnicher <- function(object, ...) {
  fits <- c(list(object), list(...))
  mc <- match.call(expand.dots = TRUE)
  call_nms <- as.character(as.list(mc[-1L]))
  lls <- lapply(fits, stats::logLik)
  vals <- vapply(lls, function(x) {
    -2.0 * as.numeric(x) + log(attr(x, "nobs")) * attr(x, "df")
  }, numeric(1L))
  if (length(fits) == 1L) return(vals[[1L]])
  data.frame(
    df = vapply(lls, function(x) as.integer(attr(x, "df")), integer(1L)),
    BIC = vals,
    row.names = call_nms
  )
}

compare_xnicher <- function(..., sort_by = c("AIC", "BIC", "loglik"),
                            comparison_basis = c("unpenalised", "penalised")) {
  sort_by <- match.arg(sort_by)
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
    df <- attr(ll, "df")
    n <- attr(ll, "nobs")
    ll_basis <- if (identical(comparison_basis, "penalised")) {
      as.numeric(x$best$loglik)
    } else {
      as.numeric(ll)
    }
    data.frame(
      model = nm[i],
      likelihood = x$likelihood,
      loglik = ll_basis,
      df = as.integer(df),
      nobs = as.integer(n),
      AIC = -2.0 * ll_basis + 2.0 * df,
      BIC = -2.0 * ll_basis + log(n) * df,
      convergence = as.integer(x$best$convergence),
      stringsAsFactors = FALSE
    )
  })
  out <- do.call(rbind, rows)
  out$dAIC <- out$AIC - min(out$AIC, na.rm = TRUE)
  out$dBIC <- out$BIC - min(out$BIC, na.rm = TRUE)
  w_unnorm <- exp(-out$dAIC / 2.0)
  out$weight_AIC <- w_unnorm / sum(w_unnorm, na.rm = TRUE)

  ord <- switch(sort_by,
    AIC = order(out$AIC),
    BIC = order(out$BIC),
    loglik = order(-out$loglik)
  )
  out <- out[ord, , drop = FALSE]
  rownames(out) <- NULL
  out <- out[, c("model", "likelihood", "loglik", "df", "nobs",
                 "AIC", "dAIC", "BIC", "dBIC", "weight_AIC", "convergence"), drop = FALSE]
  attr(out, "comparison_basis") <- comparison_basis
  out
}

.cv_refit_fold <- function(theta_init, train_occ, env_m, likelihood, args,
                           wi_train = NULL,
                           ucminf_control = list(maxeval = 500L)) {
  weighted_fams <- c(
    "ip_weighted", "weighted", "skew_normal_weighted",
    "skew_t_weighted", "ncst_weighted"
  )
  wi <- if (!is.null(wi_train)) {
    wi_train
  } else if (likelihood %in% weighted_fams) {
    .resolve_weighted_inputs(
      env_occ = train_occ,
      env_m = env_m,
      m_subsample = args$m_subsample,
      m_kde_subsample = args$m_kde_subsample,
      seed = args$seed
    )
  } else {
    NULL
  }

  m_den_ptr <- if (!is.null(wi)) {
    wi$m_den
  } else if (identical(likelihood, "unweighted") && !is.null(env_m)) {
    m_tmp <- as.matrix(env_m)
    storage.mode(m_tmp) <- "double"
    m_tmp
  } else {
    NULL
  }

  gs <- if (!is.null(ucminf_control$gradstep)) ucminf_control$gradstep else c(1e-6, 1e-8)
  xptr <- create_niche_obj_ptr(
    env_occ = train_occ,
    M_den = m_den_ptr,
    w_occ = if (!is.null(wi)) wi$w_occ else NULL,
    w_den = if (!is.null(wi)) wi$w_den else NULL,
    eta = args$eta,
    likelihood = likelihood,
    grad = args$grad,
    gradstep = gs,
    prior_log_sigma_center = if (args$prior_log_sigma_lambda > 0.0) args$prior_log_sigma_center else NULL,
    prior_log_sigma_lambda = args$prior_log_sigma_lambda,
    prior_mu_center = if (args$prior_mu_lambda > 0.0) args$prior_mu_center else NULL,
    prior_mu_lambda = args$prior_mu_lambda,
    prior_alpha_lambda = args$prior_alpha_lambda
  )

  ctrl_args <- utils::modifyList(list(grad = "central", gradstep = gs, maxeval = 500L), ucminf_control)
  if (!is.null(ctrl_args$maxeval)) ctrl_args$maxeval <- as.integer(ctrl_args$maxeval)
  con <- do.call(ucminfrust::ucminf_control, ctrl_args)
  res <- ucminfrust::ucminf_xptr(par = as.numeric(theta_init), xptr = xptr, control = con)
  list(theta = as.numeric(res$par), convergence = as.integer(res$convergence))
}

cv_xnicher <- function(fit, env_occ, env_m = NULL,
                       type = c("kfold", "loo"),
                       k = 5L, seed = NULL,
                       num_starts_cv = 1L,
                       verbose = FALSE,
                       ucminf_control = list(maxeval = 500L)) {
  if (!inherits(fit, "xnicher")) {
    stop("`fit` must be a `xnicher` object returned by optimize_niche().")
  }
  if (is.null(fit$fit_args)) {
    stop("This xnicher object lacks `fit_args`. Refit to use cv_xnicher().")
  }
  type <- match.arg(type)

  args <- fit$fit_args
  likelihood <- args$likelihood
  weighted_fams <- c(
    "ip_weighted", "weighted", "skew_normal_weighted",
    "skew_t_weighted", "ncst_weighted"
  )
  uses_env_m <- (likelihood %in% weighted_fams) || identical(likelihood, "unweighted")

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
  num_starts_cv <- as.integer(num_starts_cv)

  occ_mat <- as.matrix(env_occ)
  storage.mode(occ_mat) <- "double"
  n_occ <- nrow(occ_mat)

  folds <- list()
  k_eff <- 0L
  seed_used <- NA_integer_
  if (identical(type, "loo")) {
    folds <- as.list(seq_len(n_occ))
    k_eff <- n_occ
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
    folds <- lapply(split(perm, cut(seq_along(perm), breaks = k_int, labels = FALSE)), sort)
    k_eff <- k_int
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

  theta_init <- fit$best$theta
  per_fold <- vector("list", length(folds))
  for (i in seq_along(folds)) {
    test_idx <- folds[[i]]
    train_idx <- setdiff(seq_len(n_occ), test_idx)
    train_occ <- occ_mat[train_idx, , drop = FALSE]
    test_occ <- occ_mat[test_idx, , drop = FALSE]
    if (!is.null(colnames(occ_mat))) {
      colnames(train_occ) <- colnames(occ_mat)
      colnames(test_occ) <- colnames(occ_mat)
    }

    if (verbose) {
      message(sprintf("[cv_xnicher] fold %d/%d (n_test = %d) ...", i, k_eff, length(test_idx)))
    }

    wi_train <- if (!is.null(wi_full)) {
      list(
        den_idx = wi_full$den_idx,
        kde_idx = wi_full$kde_idx,
        m_den = wi_full$m_den,
        w_occ = wi_full$w_occ[train_idx],
        w_den = wi_full$w_den,
        n_m = wi_full$n_m
      )
    } else {
      NULL
    }

    refit <- if (num_starts_cv == 1L) {
      .cv_refit_fold(
        theta_init, train_occ, env_m, likelihood, args,
        wi_train = wi_train, ucminf_control = ucminf_control
      )
    } else {
      sub <- optimize_niche(
        env_occ = train_occ,
        env_m = env_m,
        num_starts = num_starts_cv,
        breadth = args$breadth,
        likelihood = likelihood,
        grad = args$grad,
        m_subsample = args$m_subsample,
        m_kde_subsample = args$m_kde_subsample,
        seed = if (is.null(seed)) NULL else seed + i,
        warm_start = args$warm_start,
        prior_log_sigma_lambda = args$prior_log_sigma_lambda,
        prior_log_sigma_center = args$prior_log_sigma_center,
        prior_mu_lambda = args$prior_mu_lambda,
        prior_mu_center = args$prior_mu_center,
        prior_alpha_lambda = args$prior_alpha_lambda,
        control = args$control,
        verbose = FALSE,
        eta = args$eta
      )
      list(theta = sub$best$theta, convergence = sub$best$convergence)
    }

    wi_score <- if (!is.null(wi_full)) {
      list(
        den_idx = wi_full$den_idx,
        kde_idx = wi_full$kde_idx,
        m_den = wi_full$m_den,
        w_occ = wi_full$w_occ[test_idx],
        w_den = wi_full$w_den,
        n_m = wi_full$n_m
      )
    } else {
      NULL
    }

    score <- tryCatch(
      .compute_unpenalised_loglik(
        theta = refit$theta,
        likelihood = likelihood,
        env_occ = test_occ,
        env_m = env_m,
        weighted_inputs = wi_score,
        eta = args$eta
      ),
      error = function(e) NA_real_
    )

    per_fold[[i]] <- data.frame(
      fold = i,
      n_test = length(test_idx),
      loglik_test = score,
      convergence = refit$convergence,
      stringsAsFactors = FALSE
    )
  }

  per_fold_df <- do.call(rbind, per_fold)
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
  cat("  Type     :", x$type, if (identical(x$type, "kfold")) paste0("(k = ", x$k, ")") else "", "\n")
  cat("  Family   :", x$likelihood, "\n")
  cat("  Folds    :", nrow(x$per_fold), "\n")
  cat("  CV loglik:", round(x$cv_loglik, 4L), "(per-occ:", round(x$cv_loglik_mean, 4L), ")\n")
  if (anyNA(x$per_fold$loglik_test)) {
    cat("  Warning  :", sum(is.na(x$per_fold$loglik_test)), "fold(s) returned NA loglik.\n")
  }
  invisible(x)
}
