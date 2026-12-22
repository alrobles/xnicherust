# Zero-dependency Sobol low-discrepancy starts and parameter ranges.

sobol_design <- function(lower, upper, nseq, skip = 1L) {
  stopifnot(nseq >= 1L, skip >= 1L, !anyNA(nseq), !anyNA(skip))
  if (!is.numeric(lower) || !is.numeric(upper)) {
    stop("`lower` and `upper` must be numeric vectors.")
  }
  if (length(lower) < 1L || length(lower) != length(upper)) {
    stop("`lower` and `upper` must have equal positive length.")
  }
  lo <- as.numeric(lower)
  hi <- as.numeric(upper)
  if (any(!is.finite(lo)) || any(!is.finite(hi)) || any(lo > hi)) {
    stop("`lower` and `upper` must be finite with lower <= upper.")
  }
  if (!is.numeric(nseq) || length(nseq) != 1L || !is.finite(nseq) || nseq < 1L) {
    stop("`nseq` must be a single positive integer.")
  }
  if (!is.numeric(skip) || length(skip) != 1L || !is.finite(skip) || skip < 1L) {
    stop("`skip` must be a single positive integer.")
  }

  param_names <- names(lower)
  if (is.null(param_names) || length(param_names) != length(lo) || any(!nzchar(param_names))) {
    param_names <- paste0("x", seq_along(lo))
  }

  mat <- .Call(
    C_xnicherrust_sobol,
    as.integer(nseq),
    lo,
    hi,
    as.integer(skip)
  )
  df <- as.data.frame(mat)
  names(df) <- param_names
  df
}

get_range_df_niche <- function(
  env_data,
  quant_vec = c(0.1, 0.5, 0.9),
  skew = FALSE,
  skew_t = FALSE,
  power_exp = FALSE,
  shifted_ncst = FALSE
) {
  stopifnot(length(quant_vec) == 3L, !anyNA(quant_vec))
  use_skew <- isTRUE(skew) || isTRUE(skew_t) || isTRUE(power_exp) || isTRUE(shifted_ncst)
  if (is.data.frame(env_data)) {
    env_data <- as.matrix(env_data)
  }
  if (!is.numeric(env_data)) {
    stop("env_data must be numeric; convert before calling get_range_df_niche().")
  }
  storage.mode(env_data) <- "double"

  p <- as.integer(ncol(env_data))
  n_alpha <- if (use_skew) p else 0L
  n_log_r <- if (isTRUE(skew_t) || isTRUE(shifted_ncst)) 1L else 0L
  n_beta <- if (isTRUE(power_exp)) 1L else 0L
  n_delta <- if (isTRUE(shifted_ncst)) p else 0L
  n_par <- 2L * p + as.integer(p *(p - 1L) / 2L) + n_alpha + n_log_r + n_beta + n_delta

  mu_names <- paste0("mu", seq_len(p))
  log_sigma_names <- paste0("log_sigma", seq_len(p))
  s_par_names <- if (p > 1L) paste0("s_par", seq_len(as.integer(p *(p - 1L) / 2L))) else character(0L)
  alpha_names <- if (n_alpha > 0L) paste0("alpha", seq_len(p)) else character(0L)
  log_r_names <- if (n_log_r > 0L) "log_r" else character(0L)
  beta_names <- if (n_beta > 0L) "eta_beta" else character(0L)
  delta_names <- if (n_delta > 0L) paste0("delta_tilde", seq_len(p)) else character(0L)

  all_names <- c(
    mu_names, log_sigma_names, s_par_names, alpha_names,
    log_r_names, beta_names, delta_names
  )
  ranges <- data.frame(
    lower = numeric(n_par),
    center = numeric(n_par),
    upper = numeric(n_par),
    row.names = all_names
  )

  for (i in seq_len(p)) {
    vals <- env_data[, i]
    qq <- as.numeric(stats::quantile(vals, probs = quant_vec, na.rm = TRUE))
    ranges[mu_names[i], ] <- qq
  }

  sigma_obs <- apply(env_data, 2L, stats::sd, na.rm = TRUE)
  sigma_obs <- pmax(sigma_obs, 1e-6)
  log_sigma_obs <- log(sigma_obs)
  for (i in seq_len(p)) {
    ctr <- log_sigma_obs[i]
    ranges[log_sigma_names[i], ] <- c(ctr - 1.0, ctr, ctr + 1.0)
  }

  if (length(s_par_names) > 0L) {
    for (nm in s_par_names) {
      ranges[nm, ] <- c(-3.0, 0.0, 3.0)
    }
  }
  if (length(alpha_names) > 0L) {
    for (nm in alpha_names) {
      ranges[nm, ] <- c(-3.0, 0.0, 3.0)
    }
  }
  if (length(log_r_names) > 0L) {
    ranges[log_r_names, ] <- c(log(2.0), log(10.0), log(100.0))
  }
  if (length(beta_names) > 0L) {
    ranges[beta_names, ] <- c(log(0.2), log(0.5), log(2.5))
  }
  if (length(delta_names) > 0L) {
    for (nm in delta_names) {
      ranges[nm, ] <- c(-1.5, 0.0, 1.5)
    }
  }

  if (any(!is.finite(as.matrix(ranges)))) {
    stop("Non-finite values generated in get_range_df_niche(). Check env_data.")
  }
  ranges
}

start_theta_multiple <- function(
  env_data,
  num_starts = 100L,
  quant_vec = c(0.1, 0.5, 0.9),
  method = "sobol",
  skew = FALSE,
  skew_t = FALSE,
  power_exp = FALSE,
  shifted_ncst = FALSE
) {
  stopifnot(num_starts >= 1L, length(quant_vec) == 3L, !anyNA(num_starts), !anyNA(quant_vec), !anyNA(method))
  use_skew <- isTRUE(skew) || isTRUE(skew_t) || isTRUE(power_exp) || isTRUE(shifted_ncst)
  if (is.data.frame(env_data)) {
    env_data <- as.matrix(env_data)
  }
  if (!is.numeric(env_data)) {
    stop("env_data must be numeric. Convert your data before calling.")
  }
  storage.mode(env_data) <- "double"

  ranges <- get_range_df_niche(
    env_data, quant_vec,
    skew = use_skew, skew_t = skew_t,
    power_exp = power_exp, shifted_ncst = shifted_ncst
  )
  lower <- as.numeric(ranges$lower)
  upper <- as.numeric(ranges$upper)
  param_names <- rownames(ranges)
  names(lower) <- param_names
  names(upper) <- param_names

  df <- NULL
  if (identical(method, "sobol")) {
    stopifnot(all(is.finite(lower)), all(is.finite(upper)))
    df <- sobol_design(lower = lower, upper = upper, nseq = num_starts, skip = 1L)
  } else if (identical(method, "uniform")) {
    n_par <- length(lower)
    mat <- matrix(stats::runif(as.integer(num_starts) * n_par),
      nrow = as.integer(num_starts), ncol = n_par)
    for (j in seq_len(n_par)) {
      mat[, j] <- lower[j] + mat[, j] *(upper[j] - lower[j])
    }
    df <- as.data.frame(mat)
    names(df) <- param_names
  } else {
    stop("method must be either 'sobol' or 'uniform'")
  }

  df[] <- lapply(df, function(col) {
      v <- as.numeric(col)
      if (any(!is.finite(v))) {
        stop("Non-finite values detected in generated start parameters.")
      }
      v
    })
  df
}

get_ellipsoid_pars <- function(env) {
  mat <- as.matrix(env)
  storage.mode(mat) <- "double"
  mu <- colMeans(mat, na.rm = TRUE)
  s_mat <- stats::cov(mat)
  list(mu = mu, s_mat = s_mat)
}
