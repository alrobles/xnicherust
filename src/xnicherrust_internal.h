#ifndef XNICHERRUST_INTERNAL_H
#define XNICHERRUST_INTERNAL_H

#include <R.h>
#include <Rinternals.h>
#include <stddef.h>
#include <stdint.h>
#include <ucminfrust_api.h>

#ifdef _OPENMP
#include <omp.h>
#endif

typedef struct {
    size_t p;
    size_t n_occ;
    size_t n_den;
    double eta;
    double gradstep_rel;
    double gradstep_abs;
    int lik_kind;
    int grad_mode;
    const double *env_occ;
    const double *m_den;
    const double *w_occ;
    const double *w_den;
    const double *mu_center;
    const double *log_sigma_center;
    double log_r_center;
    double mu_lambda;
    double log_sigma_lambda;
    double v_lambda;
    double alpha_lambda;
    double log_r_lambda;
    double beta_lambda;
    double delta_lambda;
} NicheProblem;

typedef struct {
    const NicheProblem *prob;
    double *a_buf;
    double *x_pert;
} NicheEvalCtx;

extern void xnicherrust_batch_eval_cb(int n, const double *x, double *f, double *g, void *ctx);
extern double xnicherrust_eval_prob_c(const NicheProblem *prob, const double *theta, size_t n_theta, double *a_buf);
extern int xnicherrust_pen_hessian_c(const NicheProblem *prob, const double *theta, size_t n_theta, double *a_buf, double *h_out);
extern size_t xnicherrust_suitability_plan_bytes_c(void);
extern int xnicherrust_suitability_prepare_c(
    void *plan_buf, size_t p, int kind_code, int proj_type, int return_log,
    const double *mu, const double *l_inv, const double *alpha,
    double r, double beta, const double *delta,
    double *mode_out, double *l_mode_out);
extern int xnicherrust_suitability_eval_range_c(
    const void *plan_buf, const double *env, size_t n_loc,
    size_t start, size_t count, double na_value, double *out);

static inline int expected_theta_len_c(int lik_kind, int p) {
    int n_v = p * (p - 1) / 2;
    if (lik_kind >= 0 && lik_kind <= 3) return 2 * p + n_v;
    if (lik_kind == 4 || lik_kind == 5) return 3 * p + n_v;
    if (lik_kind >= 6 && lik_kind <= 11) return 3 * p + n_v + 1;
    if (lik_kind == 12 || lik_kind == 13) return 4 * p + n_v + 1;
    return -1;
}

static inline int has_den_kind_c(int lik_kind) {
    return lik_kind == 0 || lik_kind == 1 || lik_kind == 3 ||
           lik_kind == 5 || lik_kind == 7 || lik_kind == 9 ||
           lik_kind == 11 || lik_kind == 13;
}

static inline int has_weights_kind_c(int lik_kind) {
    return has_den_kind_c(lik_kind) && lik_kind != 0;
}

static inline void col_to_row_major_c(const double *src, size_t n, size_t p, double *dst) {
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < p; ++j) {
            dst[i * p + j] = src[j * n + i];
        }
    }
}

static inline void check_matrix_dims_c(SEXP mat, const char *name, int *out_n, int *out_p) {
    SEXP dim = Rf_getAttrib(mat, R_DimSymbol);
    if (dim == R_NilValue || Rf_length(dim) != 2) {
        Rf_error("%s must be a numeric matrix", name);
    }
    int n = INTEGER(dim)[0];
    int p = INTEGER(dim)[1];
    if (n <= 0 || p <= 0 || p > 32) {
        Rf_error("%s must have positive rows and 1..32 columns", name);
    }
    *out_n = n;
    *out_p = p;
}

static inline int resolve_eff_threads_c(int req, int n_tasks) {
    int eff = 1;
#ifdef _OPENMP
    int max_t = omp_get_max_threads();
    if (req <= 0) {
        eff = max_t;
    } else {
        eff = req < max_t ? req : max_t;
    }
    if (n_tasks > 0 && eff > n_tasks) eff = n_tasks;
    if (eff < 1) eff = 1;
#else
    (void)req;
    (void)n_tasks;
#endif
    return eff;
}

SEXP C_xnicherrust_optimize_batch(
    SEXP lik_kind_sexp, SEXP grad_mode_sexp, SEXP starts_mat_sexp,
    SEXP env_occ_sexp, SEXP m_den_sexp, SEXP w_occ_sexp, SEXP w_den_sexp,
    SEXP eta_sexp, SEXP gs_sexp,
    SEXP mu_c_sexp, SEXP mu_lam_sexp, SEXP ls_c_sexp, SEXP ls_lam_sexp,
    SEXP v_lam_sexp, SEXP alpha_lam_sexp, SEXP logr_lam_sexp,
    SEXP beta_lam_sexp, SEXP delta_lam_sexp, SEXP ctrl_sexp, SEXP threads_sexp);

SEXP C_xnicherrust_cv_batch(
    SEXP lik_kind_sexp, SEXP grad_mode_sexp, SEXP fold_id_sexp, SEXP k_eff_sexp,
    SEXP starts_all_sexp, SEXP env_occ_sexp, SEXP m_den_sexp, SEXP w_occ_sexp, SEXP w_den_sexp,
    SEXP eta_sexp, SEXP gs_sexp,
    SEXP mu_centers_sexp, SEXP mu_lam_sexp, SEXP ls_centers_sexp, SEXP ls_lam_sexp,
    SEXP v_lam_sexp, SEXP alpha_lam_sexp, SEXP logr_lam_sexp,
    SEXP extra_lam_sexp, SEXP ctrl_threads_sexp);

SEXP C_xnicherrust_pen_hessian(
    SEXP lik_kind_sexp, SEXP theta_sexp, SEXP env_occ_sexp, SEXP m_den_sexp,
    SEXP w_occ_sexp, SEXP w_den_sexp, SEXP eta_sexp,
    SEXP mu_c_sexp, SEXP mu_lam_sexp, SEXP ls_c_sexp, SEXP ls_lam_sexp,
    SEXP v_lam_sexp, SEXP alpha_lam_sexp, SEXP logr_lam_sexp,
    SEXP beta_lam_sexp, SEXP delta_lam_sexp);

SEXP C_xnicherrust_niche_mode(
    SEXP p_sexp, SEXP kind_sexp, SEXP mu_sexp, SEXP linv_sexp,
    SEXP alpha_sexp, SEXP r_sexp, SEXP beta_sexp, SEXP delta_sexp, SEXP ret_log_sexp);

#endif
