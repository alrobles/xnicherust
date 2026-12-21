# Parameter recovery and block-wise terra::SpatRaster habitat suitability prediction.

.recover_mu_sigma <- function(object) {
  theta <- object$best$theta
  if (!is.numeric(theta) || length(theta) < 2L) {
    stop("`object$best$theta` is missing or malformed.", call. = FALSE)
  }
  k <- length(theta)
  lik <- if (!is.null(object$likelihood)) object$likelihood else ""
  is_skew <- lik %in% c(
    "skew_normal", "skew_normal_weighted",
    "skew_t", "skew_t_weighted",
    "ncst", "ncst_weighted"
  )
  is_skew_t <- lik %in% c("skew_t", "skew_t_weighted", "ncst", "ncst_weighted")

  p_dbl <- if (is_skew_t) {
    (-5.0 + sqrt(25.0 + 8.0 * (k - 1L))) / 2.0
  } else if (is_skew) {
    (-5.0 + sqrt(25.0 + 8.0 * k)) / 2.0
  } else {
    (-3.0 + sqrt(9.0 + 8.0 * k)) / 2.0
  }
  p <- as.integer(round(p_dbl))
  expected_k <- if (is_skew_t) {
    3L * p + as.integer(p * (p - 1L) / 2L) + 1L
  } else if (is_skew) {
    3L * p + as.integer(p * (p - 1L) / 2L)
  } else {
    2L * p + as.integer(p * (p - 1L) / 2L)
  }
  if (abs(p_dbl - p) > 1e-8 || p < 1L || k != expected_k) {
    stop("Cannot infer p from length(object$best$theta) = ", k,
         " (likelihood = '", lik, "').", call. = FALSE)
  }

  n_v <- as.integer(p * (p - 1L) / 2L)
  mu <- as.numeric(theta[seq_len(p)])
  sigma <- exp(as.numeric(theta[(p + 1L):(2L * p)]))
  v <- if (n_v > 0L) as.numeric(theta[(2L * p + 1L):(2L * p + n_v)]) else numeric(0L)
  alpha <- if (is_skew) as.numeric(theta[(2L * p + n_v + 1L):(3L * p + n_v)]) else rep(0.0, p)
  log_r <- if (is_skew_t) as.numeric(theta[3L * p + n_v + 1L]) else NA_real_

  eta_fit <- if (is.null(object$eta)) 1.0 else as.numeric(object$eta)
  L_corr <- cvine_cholesky(v, d = p, eta = eta_fit)
  L_cov <- diag(sigma, nrow = p, ncol = p) %*% L_corr
  Sigma <- tcrossprod(L_cov)

  list(
    mu = mu,
    Sigma = Sigma,
    sigma = sigma,
    v = v,
    alpha = alpha,
    log_r = log_r,
    L_corr = L_corr,
    L_cov = L_cov,
    p = p,
    var_names = object$var_names,
    eta = eta_fit
  )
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

habitat_suitability <- function(param,
                                env,
                                output = "",
                                overwrite = FALSE,
                                return_log = FALSE,
                                threads = 1L,
                                wopt = list()) {
  if (!requireNamespace("terra", quietly = TRUE)) {
    stop("Package 'terra' is required for habitat_suitability().", call. = FALSE)
  }
  if (!is.list(param) || !all(c("mu", "Sigma") %in% names(param))) {
    stop("`param` must be a named list with components `mu` and `Sigma`.")
  }
  mu <- as.numeric(param$mu)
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

  out_name <- if (return_log) "log_suitability" else "suitability"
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
    block_result <- niche_suitability(
      env_dat_vec = as.numeric(tile),
      env_dat_dims = c(n_tile, p),
      mu = mu,
      L_inv = L_inv,
      return_log = return_log
    )
    terra::writeValues(out, block_result, b$row[i], b$nrows[i])
  }

  if (nzchar(output)) invisible(out) else out
}

predict.xnicher <- function(object,
                            env,
                            ...,
                            return_log = FALSE,
                            threads = 1L,
                            output = "",
                            overwrite = FALSE,
                            wopt = list()) {
  if (!requireNamespace("terra", quietly = TRUE)) {
    stop("Package 'terra' is required for predict.xnicher().", call. = FALSE)
  }
  if (!inherits(object, "xnicher")) {
    stop("`object` must be a 'xnicher' object returned by optimize_niche().")
  }
  if (!inherits(env, "SpatRaster")) {
    stop("`env` must be a terra SpatRaster (one layer per variable).")
  }
  pars <- .recover_mu_sigma(object)
  env_ordered <- .reorder_env_for_predict(env, object$var_names, pars$p)
  habitat_suitability(
    param = list(mu = pars$mu, Sigma = pars$Sigma),
    env = env_ordered,
    output = output,
    overwrite = overwrite,
    return_log = return_log,
    threads = threads,
    wopt = wopt
  )
}
