\name{xnicherrust}
\alias{cvine_cholesky}
\alias{kde_gaussian}
\alias{niche_suitability}
\alias{niche_mode}
\alias{loglik_niche_unweighted}
\alias{loglik_niche_presence_only}
\alias{loglik_niche_ip_weighted}
\alias{loglik_niche_ip_weighted_grad}
\alias{loglik_niche_weighted}
\alias{loglik_niche_weighted_grad}
\alias{loglik_niche_skew_normal}
\alias{loglik_niche_skew_normal_weighted}
\alias{loglik_niche_skew_t}
\alias{loglik_niche_skew_t_weighted}
\alias{loglik_niche_ncst}
\alias{loglik_niche_ncst_weighted}
\alias{loglik_niche_power_exp_skew}
\alias{loglik_niche_power_exp_skew_weighted}
\alias{loglik_niche_shifted_ncst}
\alias{loglik_niche_shifted_ncst_weighted}
\alias{create_niche_obj_ptr}
\alias{optimize_niche_xptr}
\alias{start_theta}
\alias{sobol_design}
\alias{get_range_df_niche}
\alias{start_theta_multiple}
\alias{get_ellipsoid_pars}
\alias{optimize_niche}
\alias{new_xnicher}
\alias{print.xnicher}
\alias{coef.xnicher}
\alias{assess}
\alias{assess.xnicher}
\alias{logLik.xnicher}
\alias{nobs.xnicher}
\alias{AIC.xnicher}
\alias{BIC.xnicher}
\alias{compare_xnicher}
\alias{cv_xnicher}
\alias{print.xnicher_cv}
\alias{habitat_suitability}
\alias{predict.xnicher}
\title{Ecological Niche Ellipsoidal Kernels and Optimization in Rust}
\description{
Pure zero-dependency Rust kernels for LKJ C-vine Cholesky factorization,
multivariate Gaussian KDE, Sobol low-discrepancy multi-start generation,
family-aware asymmetric habitat suitability projection, 14 Gaussian, Skew-Normal,
Skew-t, Power-Exponential Skew, and Shifted/Non-Central Skew-t likelihoods
with 1-pass analytic gradients, OpenMP batch BFGS/CV, and effective
degrees of freedom (\code{df_eff}).
}
\usage{
cvine_cholesky(v, d, eta = 1.0)
kde_gaussian(x, data)
niche_suitability(
  env_dat_vec, env_dat_dims, mu, L_inv, return_log = FALSE,
  family = "gaussian", alpha = NULL, log_r = NA_real_,
  eta_beta = NA_real_, delta = NULL, type = "kernel", threads = 1L
)
niche_mode(object)
loglik_niche_unweighted(theta, env_occ, env_m, eta = 1.0)
loglik_niche_presence_only(theta, env_occ, eta = 1.0)
loglik_niche_ip_weighted(theta, env_occ, M_den, w_occ, w_den, eta = 1.0)
loglik_niche_ip_weighted_grad(
  theta, env_occ, M_den, w_occ, w_den, eta = 1.0,
  gradstep_rel = 1e-6, gradstep_abs = 1e-8
)
loglik_niche_weighted(
  theta, env_occ, M_den, w_occ, w_den,
  prior_log_sigma_center = NULL, prior_log_sigma_lambda = 0.0,
  eta = 1.0, prior_mu_center = NULL, prior_mu_lambda = 0.0
)
loglik_niche_weighted_grad(
  theta, env_occ, M_den, w_occ, w_den,
  prior_log_sigma_center = NULL, prior_log_sigma_lambda = 0.0,
  eta = 1.0, gradstep_rel = 1e-6, gradstep_abs = 1e-8,
  prior_mu_center = NULL, prior_mu_lambda = 0.0
)
loglik_niche_skew_normal(
  theta, env_occ, eta = 1.0,
  prior_mu_center = NULL, prior_mu_lambda = 0.0,
  prior_log_sigma_center = NULL, prior_log_sigma_lambda = 0.0,
  prior_alpha_lambda = 0.0
)
loglik_niche_skew_normal_weighted(
  theta, env_occ, M_den, w_occ, w_den,
  prior_log_sigma_center = NULL, prior_log_sigma_lambda = 0.0,
  eta = 1.0, prior_mu_center = NULL, prior_mu_lambda = 0.0,
  prior_alpha_lambda = 0.0
)
loglik_niche_skew_t(
  theta, env_occ, eta = 1.0,
  prior_mu_center = NULL, prior_mu_lambda = 0.0,
  prior_log_sigma_center = NULL, prior_log_sigma_lambda = 0.0,
  prior_alpha_lambda = 0.0
)
loglik_niche_skew_t_weighted(
  theta, env_occ, M_den, w_occ, w_den,
  prior_log_sigma_center = NULL, prior_log_sigma_lambda = 0.0,
  eta = 1.0, prior_mu_center = NULL, prior_mu_lambda = 0.0,
  prior_alpha_lambda = 0.0
)
loglik_niche_ncst(
  theta, env_occ, eta = 1.0,
  prior_mu_center = NULL, prior_mu_lambda = 0.0,
  prior_log_sigma_center = NULL, prior_log_sigma_lambda = 0.0,
  prior_alpha_lambda = 0.0
)
loglik_niche_ncst_weighted(
  theta, env_occ, M_den, w_occ, w_den,
  prior_log_sigma_center = NULL, prior_log_sigma_lambda = 0.0,
  eta = 1.0, prior_mu_center = NULL, prior_mu_lambda = 0.0,
  prior_alpha_lambda = 0.0
)
loglik_niche_power_exp_skew(
  theta, env_occ, eta = 1.0,
  prior_mu_center = NULL, prior_mu_lambda = 0.0,
  prior_log_sigma_center = NULL, prior_log_sigma_lambda = 0.0,
  prior_alpha_lambda = 0.0, prior_beta_lambda = 0.0
)
loglik_niche_power_exp_skew_weighted(
  theta, env_occ, M_den, w_occ, w_den,
  prior_log_sigma_center = NULL, prior_log_sigma_lambda = 0.0,
  eta = 1.0, prior_mu_center = NULL, prior_mu_lambda = 0.0,
  prior_alpha_lambda = 0.0, prior_beta_lambda = 0.0
)
loglik_niche_shifted_ncst(
  theta, env_occ, eta = 1.0,
  prior_mu_center = NULL, prior_mu_lambda = 0.0,
  prior_log_sigma_center = NULL, prior_log_sigma_lambda = 0.0,
  prior_alpha_lambda = 0.0, prior_delta_lambda = 0.0
)
loglik_niche_shifted_ncst_weighted(
  theta, env_occ, M_den, w_occ, w_den,
  prior_log_sigma_center = NULL, prior_log_sigma_lambda = 0.0,
  eta = 1.0, prior_mu_center = NULL, prior_mu_lambda = 0.0,
  prior_alpha_lambda = 0.0, prior_delta_lambda = 0.0
)
create_niche_obj_ptr(
  env_occ, M_den = NULL, w_occ = NULL, w_den = NULL,
  eta = 1.0, likelihood = "weighted", grad = "analytic",
  gradstep = c(1e-6, 1e-8),
  prior_log_sigma_center = NULL, prior_log_sigma_lambda = 0.0,
  prior_mu_center = NULL, prior_mu_lambda = 0.0,
  prior_alpha_lambda = 0.0, prior_v_lambda = 0.0,
  prior_log_r_lambda = 0.0, prior_beta_lambda = 0.0,
  prior_delta_lambda = 0.0
)
optimize_niche_xptr(
  start, xptr,
  control = ucminfrust::ucminf_control(
    grad = "central", gradstep = c(1e-6, 1e-8), maxeval = 200L
  ),
  multi_start = FALSE, threads = 1L
)
start_theta(
  env_occ, skew = FALSE, skew_t = FALSE,
  power_exp = FALSE, shifted_ncst = FALSE
)
sobol_design(lower, upper, nseq, skip = 1L)
get_range_df_niche(
  env_data, quant_vec = c(0.1, 0.5, 0.9), skew = FALSE, skew_t = FALSE,
  power_exp = FALSE, shifted_ncst = FALSE
)
start_theta_multiple(
  env_data, num_starts = 100L, quant_vec = c(0.1, 0.5, 0.9),
  method = "sobol", skew = FALSE, skew_t = FALSE,
  power_exp = FALSE, shifted_ncst = FALSE
)
get_ellipsoid_pars(env)
optimize_niche(
  env_occ, env_m = NULL, num_starts = 100L, breadth = 0.1,
  likelihood = c(
    "weighted", "ip_weighted", "presence_only", "skew_normal",
    "skew_normal_weighted", "skew_t", "skew_t_weighted", "ncst",
    "ncst_weighted", "power_exp_skew", "power_exp_skew_weighted",
    "shifted_ncst", "shifted_ncst_weighted", "unweighted"
  ),
  grad = c("auto", "analytic", "central", "forward"),
  m_subsample = NULL, m_kde_subsample = NULL, seed = NULL,
  warm_start = TRUE, prior_log_sigma_lambda = 1.0,
  prior_log_sigma_center = NULL, prior_mu_lambda = 1.0,
  prior_mu_center = NULL, prior_alpha_lambda = 0.1,
  control = list(), verbose = FALSE, eta = 1.0,
  prior_v_lambda = 0.0, prior_log_r_lambda = 0.0,
  prior_beta_lambda = 0.25, prior_delta_lambda = 0.5, threads = 1L
)
new_xnicher(
  solutions, best, likelihood, n_starts, var_names = NULL, eta = 1.0
)
\method{print}{xnicher}(x, ...)
\method{coef}{xnicher}(object, type = c("structured", "raw"), ...)
assess(x, ...)
\method{assess}{xnicher}(
  x, tol_gap = 0.01, tol_dist = 0.05, min_converged = 2L, ...
)
\method{logLik}{xnicher}(object, effective_df = FALSE, ...)
\method{nobs}{xnicher}(object, ...)
\method{AIC}{xnicher}(object, ..., k = 2, effective_df = FALSE)
\method{BIC}{xnicher}(object, ..., effective_df = FALSE)
compare_xnicher(
  ..., sort_by = c("AIC", "BIC", "AIC_eff", "BIC_eff", "loglik"),
  criterion = NULL, comparison_basis = c("unpenalised", "penalised")
)
cv_xnicher(
  fit, env_occ, env_m = NULL, type = c("kfold", "loo", "block"),
  k = 5L, seed = NULL, num_starts_cv = 1L, verbose = FALSE,
  ucminf_control = list(maxeval = 500L), fold_ids = NULL, threads = 1L
)
\method{print}{xnicher_cv}(x, ...)
habitat_suitability(
  param, env, output = "", overwrite = FALSE, return_log = FALSE,
  threads = 1L, wopt = list(),
  type = c("kernel", "ellipsoid", "log_kernel", "mahalanobis")
)
\method{predict}{xnicher}(
  object, env, ..., return_log = FALSE, threads = 1L, output = "",
  overwrite = FALSE, wopt = list(),
  type = c("kernel", "ellipsoid", "log_kernel", "mahalanobis")
)
}
\arguments{
\item{v}{Numeric vector of length \code{d*(d-1)/2} of unconstrained C-vine parameters.}
\item{d}{Integer dimension of the correlation matrix.}
\item{eta}{Positive LKJ shape parameter.}
\item{x}{Numeric matrix (\code{n_eval x p}) or an \code{"xnicher"} / \code{"xnicher_cv"} object.}
\item{data}{Numeric matrix of reference points (\code{n_data x p}).}
\item{env_dat_vec}{Flat column-major numeric vector of environmental values.}
\item{env_dat_dims}{Integer vector \code{c(n_loc, p)}.}
\item{mu}{Numeric centroid vector of length \code{p}.}
\item{L_inv}{Lower-triangular inverse Cholesky factor (\code{p x p}).}
\item{return_log}{Logical; if \code{TRUE} returns log suitability.}
\item{family}{Character niche family for suitability projection.}
\item{alpha}{Optional skewness vector of length \code{p}.}
\item{log_r}{Optional scalar \code{log(r)} degrees-of-freedom parameter.}
\item{eta_beta}{Optional scalar shape parameter for \code{power_exp_skew}.}
\item{delta}{Optional covariate-unit non-centrality vector of length \code{p}.}
\item{theta}{Parameter vector for the selected likelihood family.}
\item{env_occ}{Occurrence environmental matrix (\code{n_occ x p}).}
\item{env_m}{Background matrix (\code{n_m x p}) for unweighted likelihood.}
\item{M_den}{Background/M-hypothesis denominator matrix (\code{n_den x p}).}
\item{w_occ}{Precomputed KDE weights at occurrences.}
\item{w_den}{Precomputed KDE weights at \code{M_den}.}
\item{gradstep_rel}{Relative finite-difference step.}
\item{gradstep_abs}{Absolute finite-difference step.}
\item{prior_log_sigma_center}{Optional ridge center for \code{log_sigma}.}
\item{prior_log_sigma_lambda}{Non-negative ridge penalty weight on \code{log_sigma}.}
\item{prior_mu_center}{Optional ridge center for \code{mu}.}
\item{prior_mu_lambda}{Non-negative ridge penalty weight on \code{mu}.}
\item{prior_v_lambda}{Non-negative ridge penalty weight on C-vine \code{v}.}
\item{prior_alpha_lambda}{Non-negative ridge penalty weight on \code{alpha}.}
\item{prior_log_r_lambda}{Non-negative ridge penalty weight on \code{log_r}.}
\item{prior_beta_lambda}{Non-negative ridge penalty weight on \code{eta_beta}.}
\item{prior_delta_lambda}{Non-negative ridge penalty weight on \code{delta_tilde}.}
\item{likelihood}{Character likelihood family name.}
\item{grad}{Gradient mode: \code{"analytic"}, \code{"central"}, or \code{"forward"}.}
\item{gradstep}{Length-2 numeric vector \code{c(rel, abs)}.}
\item{start}{Numeric start vector or list of start vectors when \code{multi_start = TRUE}.}
\item{xptr}{External pointer created by \code{create_niche_obj_ptr()}.}
\item{control}{Control list from \code{ucminfrust::ucminf_control()}.}
\item{multi_start}{Logical; whether \code{start} is a list of starting vectors.}
\item{skew}{Logical; append \code{p} zero skewness parameters.}
\item{skew_t}{Logical; append \code{log(10)} degrees-of-freedom parameter.}
\item{power_exp}{Logical; append \code{eta_beta = log(0.5)} parameter.}
\item{shifted_ncst}{Logical; append \code{log_r} and \code{p} zero \code{delta_tilde} parameters.}
\item{lower}{Numeric vector of lower bounds.}
\item{upper}{Numeric vector of upper bounds.}
\item{nseq}{Integer number of Sobol sequence points.}
\item{skip}{Integer initial Sobol index (>= 1).}
\item{env_data}{Numeric matrix or data frame of environmental occurrences.}
\item{quant_vec}{Length-3 quantile probabilities for \code{mu} ranges.}
\item{num_starts}{Integer number of multi-start points.}
\item{method}{Start generation method: \code{"sobol"} or \code{"uniform"}.}
\item{env}{Environmental data matrix or \code{terra::SpatRaster}.}
\item{breadth}{Tail quantile breadth in \code{(0, 0.5)} for Sobol starts.}
\item{m_subsample}{Background subsample count or fraction.}
\item{m_kde_subsample}{KDE reference subsample count or fraction.}
\item{seed}{Optional integer RNG seed.}
\item{warm_start}{Logical; run presence-only anchor for weighted fits.}
\item{verbose}{Logical; print progress messages.}
\item{solutions}{Data frame of multi-start optimization results.}
\item{best}{List containing best converged solution and IC payload.}
\item{n_starts}{Integer count of optimization starts.}
\item{var_names}{Optional character vector of environmental variable names.}
\item{object}{A fitted \code{"xnicher"} object.}
\item{tol_gap}{Relative loglik gap threshold for \code{"accepted_global"}.}
\item{tol_dist}{Relative loglik gap threshold for \code{"accepted_noise"}.}
\item{min_converged}{Minimum converged starts for acceptance.}
\item{effective_df}{Logical; use penalized effective degrees of freedom \code{df_eff}.}
\item{k}{Penalty per parameter for \code{AIC}, or folds for \code{cv_xnicher}.}
\item{sort_by}{Sort metric: \code{"AIC"}, \code{"BIC"}, \code{"AIC_eff"}, \code{"BIC_eff"}, or \code{"loglik"}.}
\item{criterion}{Optional override alias for \code{sort_by}.}
\item{comparison_basis}{Basis: \code{"unpenalised"} or \code{"penalised"}.}
\item{fit}{Fitted \code{"xnicher"} object.}
\item{type}{Projection type (\code{"kernel"}, \code{"ellipsoid"}, \code{"log_kernel"}, \code{"mahalanobis"}), CV type (\code{"kfold"}, \code{"loo"}, \code{"block"}), or \code{coef} type.}
\item{num_starts_cv}{Starts per CV fold.}
\item{ucminf_control}{Control list for per-fold \code{ucminfrust} refits.}
\item{fold_ids}{Optional integer vector of block-CV fold labels.}
\item{param}{List with \code{mu} and \code{Sigma} (plus optional family parameters) for suitability mapping.}
\item{output}{Optional output GeoTIFF file path.}
\item{overwrite}{Logical; overwrite existing output file.}
\item{threads}{Integer OpenMP thread count (default \code{1L}).}
\item{wopt}{Optional list of \code{terra::writeStart} options.}
\item{...}{Additional model objects or method arguments.}
}
\value{
\code{cvine_cholesky} returns a \code{d x d} lower-triangular matrix.
\code{kde_gaussian} and \code{niche_suitability} return numeric vectors.
\code{niche_mode} returns \code{list(mode, log_kernel_mode)}.
\code{loglik_niche_*} return scalar negative log-likelihoods, or \code{list(f, g)} for \code{*_grad}.
\code{create_niche_obj_ptr} returns an external pointer tagged \code{ucminfrust_xptr_v1}.
\code{optimize_niche_xptr} returns \code{list(par, value, conv)} (and \code{all_results} for multi-start).
\code{start_theta} returns a numeric initial parameter vector.
}
