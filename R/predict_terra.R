# Parameter recovery, mode finding, and family-aware terra::SpatRaster projection.

.recover_niche_params <- function(object) {
  theta <- object$best$theta
  if (!is.numeric(theta) || length(theta) < 2L) {
    stop("`object$best$theta` is missing or malformed.", call. = FALSE)
  }
  k <- length(theta)
  lik <- if (!is.null(object$likelihood)) as.character(object$likelihood) else ""
  is_skew <- lik %in% c(
    "skew_normal", "skew_normal_weighted",
    "skew_t", "skew_t_weighted",
    "ncst", "ncst_weighted",
    "power_exp_skew", "power_exp_skew_weighted",
    "shifted_ncst", "shifted_ncst_weighted"
  )
  is_skew_t <- lik %in% c("skew_t", "skew_t_weighted", "ncst", "ncst_weighted")
  is_power_exp <- lik %in% c("power_exp_skew", "power_exp_skew_weighted")
  is_shifted_ncst <- lik %in% c("shifted_ncst", "shifted_ncst_weighted")

  p_dbl <- if (is_shifted_ncst) {
    (-7.0 + sqrt(49.0 + 8.0 *(k - 1L))) / 2.0
  } else if (is_skew_t || is_power_exp) {
    (-5.0 + sqrt(25.0 + 8.0 *(k - 1L))) / 2.0
  } else if (is_skew) {
    (-5.0 + sqrt(25.0 + 8.0 * k)) / 2.0
  } else {
    (-3.0 + sqrt(9.0 + 8.0 * k)) / 2.0
  }
  p <- as.integer(round(p_dbl))
  n_v <- as.integer(p *(p - 1L) / 2L)
  expected_k <- if (is_shifted_ncst) {
    4L * p + n_v + 1L
  } else if (is_skew_t || is_power_exp) {
    3L * p + n_v + 1L
  } else if (is_skew) {
    3L * p + n_v
  } else {
    2L * p + n_v
  }
  if (abs(p_dbl - p) > 1e-8 || p < 1L || k != expected_k) {
    stop("Cannot infer p from length(object$best$theta) = ", k,
      " (likelihood = '", lik, "').", call. = FALSE)
  }

  mu <- as.numeric(theta[seq_len(p)])
  sigma <- exp(as.numeric(theta[(p + 1L):(2L * p)]))
  v <- if (n_v > 0L) as.numeric(theta[(2L * p + 1L):(2L * p + n_v)]) else numeric(0L)
  alpha <- if (is_skew) as.numeric(theta[(2L * p + n_v + 1L):(3L * p + n_v)]) else rep(0.0, p)
  log_r <- if (is_skew_t || is_shifted_ncst) as.numeric(theta[3L * p + n_v + 1L]) else NA_real_
  r <- if (!is.na(log_r)) exp(log_r) else NA_real_
  eta_beta <- if (is_power_exp) as.numeric(theta[3L * p + n_v + 1L]) else NA_real_
  beta <- if (!is.na(eta_beta)) 0.5 + exp(eta_beta) else NA_real_
  delta_tilde <- if (is_shifted_ncst) {
    as.numeric(theta[(3L * p + n_v + 2L):(4L * p + n_v + 1L)])
  } else {
    rep(0.0, p)
  }
  delta <- if (is_shifted_ncst) {
    sigma * delta_tilde
  } else if (lik %in% c("ncst", "ncst_weighted")) {
    mu
  } else {
    rep(0.0, p)
  }
  mu_kernel <- if (lik %in% c("ncst", "ncst_weighted")) rep(0.0, p) else mu

  vn <- object$var_names
  if (!is.null(vn) && length(vn) == p) {
    names(mu) <- vn
    names(sigma) <- vn
    names(alpha) <- vn
    names(delta_tilde) <- vn
    names(delta) <- vn
  }

  eta_fit <- if (is.null(object$eta)) 1.0 else as.numeric(object$eta)
  stopifnot(all(is.finite(v)), !is.na(p), is.finite(eta_fit), eta_fit > 0.0)
  L_corr <- cvine_cholesky(v, d = p, eta = eta_fit)
  Corr <- tcrossprod(L_corr)
  L_cov <- diag(sigma, nrow = p, ncol = p) %*% L_corr
  Sigma <- tcrossprod(L_cov)

  list(
    mu = mu,
    mu_kernel = mu_kernel,
    Sigma = Sigma,
    Corr = Corr,
    sigma = sigma,
    v = v,
    alpha = alpha,
    log_r = log_r,
    r = r,
    eta_beta = eta_beta,
    beta = beta,
    delta_tilde = delta_tilde,
    delta = delta,
    L_corr = L_corr,
    L_cov = L_cov,
    p = p,
    var_names = vn,
    eta = eta_fit,
    family = if (nzchar(lik)) lik else "gaussian"
  )
}

.recover_mu_sigma <- .recover_niche_params

coef.xnicher <- function(object, type = c("structured", "raw"), ...) {
  stopifnot(!anyNA(type))
  type <- match.arg(type)
  if (identical(type, "raw")) {
    return(object$best$theta)
  }
  .recover_niche_params(object)
}

niche_mode <- function(object) {
  if (!inherits(object, "xnicher")) {
    stop("`object` must be a 'xnicher' object.")
  }
  pars <- .recover_niche_params(object)
  p <- as.integer(pars$p)
  L_inv <- backsolve(pars$L_cov, diag(1.0, nrow = p, ncol = p), upper.tri = FALSE)
  kind_code <- .proj_kind_code(as.character(pars$family))
  r_val <- if (is.na(pars$log_r)) 1.0 else as.numeric(pars$r)
  beta_val <- if (is.na(pars$beta)) 1.0 else as.numeric(pars$beta)
  res <- .Call(
    C_xnicherrust_niche_mode,
    p,
    kind_code,
    as.numeric(pars$mu_kernel),
    L_inv,
    as.numeric(pars$alpha),
    r_val,
    beta_val,
    as.numeric(pars$delta),
    FALSE
  )
  if (!is.null(pars$var_names) && length(pars$var_names) == p) {
    names(res$mode) <- pars$var_names
  }
  res
}

.reorder_env_for_predict <- function(env, var_names, p) {
  if (is.null(var_names)) {
    if (terra::nlyr(env) != p) {
      stop("env has ", terra::nlyr(env), " layers but the fitted model expects ", p, ".")
    }
    return(env)
  }
  if (length(var_names) != p) {
    stop("object$var_names has length ", length(var_names), " but model expects ", p, " variables.")
  }
  layer_names <- names(env)
  if (any(!nzchar(layer_names))) {
    stop("env has unnamed layers; predict.xnicher requires named layers matching object$var_names.")
  }
  missing_names <- setdiff(var_names, layer_names)
  if (length(missing_names) > 0L) {
    stop("env is missing required layer(s): ", paste(missing_names, collapse = ", "), ".")
  }
  env[[var_names]]
}

habitat_suitability <- function(
  param,
  env,
  output = "",
  overwrite = FALSE,
  return_log = FALSE,
  threads = 1L,
  wopt = list(),
  type = c("kernel", "ellipsoid", "log_kernel", "mahalanobis")
) {
  stopifnot(threads >= 0L, !anyNA(output), !anyNA(overwrite), !anyNA(return_log), !anyNA(threads), !anyNA(type))
  if (!requireNamespace("terra", quietly = TRUE)) {
    stop("Package 'terra' is required for habitat_suitability().", call. = FALSE)
  }
  type <- match.arg(type)
  if (!is.list(param) || !all(c("mu", "Sigma") %in% names(param))) {
    stop("`param` must be a named list with components `mu` and `Sigma`.")
  }
  mu <- if (!is.null(param$mu_kernel)) as.numeric(param$mu_kernel) else as.numeric(param$mu)
  Sigma <- as.matrix(param$Sigma)
  storage.mode(Sigma) <- "double"
  p <- length(mu)
  if (p < 1L || any(!is.finite(mu))) {
    stop("`param$mu` must be a non-empty finite numeric vector.")
  }
  if (!identical(dim(Sigma), c(p, p)) || any(!is.finite(Sigma))) {
    stop("`param$Sigma` must be a finite ", p, " x ", p, " matrix.")
  }
  if (!inherits(env, "SpatRaster")) {
    stop("`env` must be a terra SpatRaster (one layer per variable).")
  }
  if (!is.character(output) || length(output) != 1L || is.na(output)) {
    stop("`output` must be a single character string.")
  }
  if (!is.logical(overwrite) || length(overwrite) != 1L || is.na(overwrite)) {
    stop("`overwrite` must be TRUE or FALSE.")
  }
  if (!is.logical(return_log) || length(return_log) != 1L || is.na(return_log)) {
    stop("`return_log` must be TRUE or FALSE.")
  }
  if (!is.numeric(threads) || length(threads) != 1L || !is.finite(threads) || threads < 0L) {
    stop("`threads` must be a non-negative integer.")
  }
  if (!is.list(wopt)) {
    stop("`wopt` must be a list.")
  }
  if (terra::nlyr(env) != p) {
    stop("env must have ", p, " layers matching length(param$mu), got ", terra::nlyr(env), ".")
  }

  L_inv <- tryCatch({
      L <- t(chol(Sigma))
      backsolve(L, diag(1.0, nrow = p, ncol = p), upper.tri = FALSE)
    }, error = function(e) {
      warning("habitat_suitability: chol(Sigma) failed (", conditionMessage(e), "); returning NA raster.")
      NULL
    })

  family <- if (!is.null(param$family)) as.character(param$family)[1L] else "gaussian"
  alpha <- if (!is.null(param$alpha)) as.numeric(param$alpha) else NULL
  log_r <- if (!is.null(param$log_r)) as.numeric(param$log_r) else NA_real_
  eta_beta <- if (!is.null(param$eta_beta)) as.numeric(param$eta_beta) else NA_real_
  delta <- if (!is.null(param$delta)) as.numeric(param$delta) else NULL

  out_name <- if (identical(type, "mahalanobis")) {
    "mahalanobis"
  } else if (return_log || identical(type, "log_kernel")) {
    "log_suitability"
  } else {
    "suitability"
  }
  out <- terra::rast(env[[1L]], nlyr = 1L)
  names(out) <- out_name

  terra::readStart(env)
  on.exit(tryCatch(terra::readStop(env), error = function(e) NULL), add = TRUE)

  b <- terra::writeStart(out, filename = output, overwrite = overwrite, wopt = wopt)
  on.exit(tryCatch(terra::writeStop(out), error = function(e) NULL), add = TRUE)

  nc <- terra::ncol(env)
  for (i in seq_len(b$n)) {
    n_tile <- as.integer(b$nrows[i] * nc)
    if (is.null(L_inv)) {
      terra::writeValues(out, rep(NA_real_, n_tile), b$row[i], b$nrows[i])
      next
    }
    tile <- terra::readValues(
      env,
      row = b$row[i],
      nrows = b$nrows[i],
      col = 1L,
      ncols = nc,
      mat = TRUE
    )
    if (!identical(dim(tile), c(n_tile, p))) {
      tile <- matrix(as.numeric(tile), nrow = n_tile, ncol = p)
    }
    dims_tile <- c(n_tile, p)
    stopifnot(!anyNA(dims_tile), all(is.finite(mu)), all(is.finite(L_inv)), !is.na(family))
    block_result <- niche_suitability(
      env_dat_vec = as.numeric(tile),
      env_dat_dims = dims_tile,
      mu = mu,
      L_inv = L_inv,
      return_log = return_log,
      family = family,
      alpha = alpha,
      log_r = log_r,
      eta_beta = eta_beta,
      delta = delta,
      type = type,
      threads = threads
    )
    terra::writeValues(out, block_result, b$row[i], b$nrows[i])
  }

  if (nzchar(output)) invisible(out) else out
}

predict.xnicher <- function(
  object,
  env,
  ...,
  return_log = FALSE,
  threads = 1L,
  output = "",
  overwrite = FALSE,
  wopt = list(),
  type = c("kernel", "ellipsoid", "log_kernel", "mahalanobis")
) {
  stopifnot(threads >= 0L, !anyNA(return_log), !anyNA(threads), !anyNA(output), !anyNA(overwrite), !anyNA(type))
  if (!requireNamespace("terra", quietly = TRUE)) {
    stop("Package 'terra' is required for predict.xnicher().", call. = FALSE)
  }
  if (!inherits(object, "xnicher")) {
    stop("`object` must be a 'xnicher' object returned by optimize_niche().")
  }
  if (!inherits(env, "SpatRaster")) {
    stop("`env` must be a terra SpatRaster (one layer per variable).")
  }
  type <- match.arg(type)
  pars <- .recover_niche_params(object)
  env_ordered <- .reorder_env_for_predict(env, object$var_names, as.integer(pars$p))
  habitat_suitability(
    param = pars,
    env = env_ordered,
    output = output,
    overwrite = overwrite,
    return_log = return_log,
    threads = threads,
    wopt = wopt,
    type = type
  )
}
