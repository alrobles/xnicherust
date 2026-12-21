#include <R.h>
#include <Rinternals.h>
#include <R_ext/Rdynload.h>
#include <R_ext/Visibility.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef void (*ucminf_xptr_cb)(int n, const double *x, double *f, double *g, void *ctx);

typedef struct {
    ucminf_xptr_cb cb;
    void *ctx;
    void (*free_ctx)(void *);
    int kind;
    size_t expected_n;
} UcminfXptrWrap;

typedef struct {
    size_t p;
    size_t n_occ;
    size_t n_den;
    double eta;
    int lik_kind;
    int grad_mode;
    double gradstep_rel;
    double gradstep_abs;
    const double *env_occ;
    const double *m_den;
    const double *w_occ;
    const double *w_den;
    const double *mu_center;
    double mu_lambda;
    const double *log_sigma_center;
    double log_sigma_lambda;
    double alpha_lambda;
    double *a_buf;
    double *x_pert;
} NicheXptrCtx;

extern void xnicherrust_xptr_eval(int n, const double *x, double *f, double *g, void *ctx);
extern int xnicherrust_cvine_cholesky_c(const double *v, size_t v_len, size_t d, double eta, double *l_out);
extern int xnicherrust_kde_gaussian_c(const double *x, size_t n_eval, const double *data, size_t n_data, size_t p, double *out);
extern int xnicherrust_suitability_c(const double *env, size_t n_loc, size_t p, const double *mu, const double *l_inv, int return_log, double na_value, double *out);
extern double xnicherrust_eval_loglik_c(
    int lik_kind, const double *theta, size_t n_theta,
    const double *env_occ, size_t n_occ, const double *m_den, size_t n_den,
    const double *w_occ, const double *w_den, size_t p, double eta,
    const double *mu_center, double mu_lambda,
    const double *log_sigma_center, double log_sigma_lambda, double alpha_lambda,
    double *a_buf, double *g_out, double gradstep_rel, double gradstep_abs);
extern int xnicherrust_sobol_c(
    size_t nseq, size_t dim, const double *lower, const double *upper,
    size_t skip, double *out_colmajor);

static int expected_theta_len_c(int lik_kind, int p) {
    int n_v = p * (p - 1) / 2;
    if (lik_kind >= 0 && lik_kind <= 3) return 2 * p + n_v;
    if (lik_kind == 4 || lik_kind == 5) return 3 * p + n_v;
    if (lik_kind >= 6 && lik_kind <= 9) return 3 * p + n_v + 1;
    return -1;
}

void rust_eh_personality(void) {}

static void col_to_row_major(const double *src, size_t n, size_t p, double *dst) {
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < p; ++j) {
            dst[i * p + j] = src[j * n + i];
        }
    }
}

static SEXP xptr_tag(void) {
    static SEXP tag = NULL;
    if (tag == NULL) tag = Rf_install("ucminfrust_xptr_v1");
    return tag;
}

static void free_niche_ctx(void *p) {
    NicheXptrCtx *c = (NicheXptrCtx *)p;
    if (!c) return;
    free((void *)c->env_occ);
    free((void *)c->m_den);
    free((void *)c->w_occ);
    free((void *)c->w_den);
    free((void *)c->mu_center);
    free((void *)c->log_sigma_center);
    free(c->a_buf);
    free(c->x_pert);
    free(c);
}

static void finalize_xptr_wrap(SEXP ptr) {
    UcminfXptrWrap *w = (UcminfXptrWrap *)R_ExternalPtrAddr(ptr);
    if (w) {
        if (w->free_ctx && w->ctx) w->free_ctx(w->ctx);
        free(w);
        R_ClearExternalPtr(ptr);
    }
}

static void check_matrix_dims(SEXP mat, const char *name, int *out_n, int *out_p) {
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

SEXP C_xnicherrust_cvine_cholesky(SEXP v_sexp, SEXP d_sexp, SEXP eta_sexp) {
    int d = Rf_asInteger(d_sexp);
    double eta = Rf_asReal(eta_sexp);
    if (d < 1 || d > 32) Rf_error("d must be between 1 and 32");
    if (!(eta > 0.0)) Rf_error("eta must be > 0");
    int m_needed = d * (d - 1) / 2;
    if (Rf_length(v_sexp) != m_needed) {
        Rf_error("v must have length %d for d=%d", m_needed, d);
    }
    SEXP v_dbl = PROTECT(Rf_coerceVector(v_sexp, REALSXP));
    double *l_row = (double *)R_alloc((size_t)d * (size_t)d, sizeof(double));
    int ok = xnicherrust_cvine_cholesky_c(REAL(v_dbl), (size_t)m_needed, (size_t)d, eta, l_row);
    if (!ok) Rf_error("cvine_cholesky failed");
    SEXP out = PROTECT(Rf_allocMatrix(REALSXP, d, d));
    double *dst = REAL(out);
    for (int i = 0; i < d; ++i) {
        for (int j = 0; j < d; ++j) {
            dst[(size_t)i + (size_t)d * (size_t)j] = l_row[(size_t)i * (size_t)d + (size_t)j];
        }
    }
    UNPROTECT(2);
    return out;
}

SEXP C_xnicherrust_kde_gaussian(SEXP x_sexp, SEXP data_sexp) {
    int n_eval = 0, p_x = 0, n_data = 0, p_d = 0;
    check_matrix_dims(x_sexp, "x", &n_eval, &p_x);
    check_matrix_dims(data_sexp, "data", &n_data, &p_d);
    if (p_x != p_d) Rf_error("x and data must have the same number of columns");
    SEXP x_dbl = PROTECT(Rf_coerceVector(x_sexp, REALSXP));
    SEXP d_dbl = PROTECT(Rf_coerceVector(data_sexp, REALSXP));
    double *x_rm = (double *)R_alloc((size_t)n_eval * (size_t)p_x, sizeof(double));
    double *d_rm = (double *)R_alloc((size_t)n_data * (size_t)p_d, sizeof(double));
    col_to_row_major(REAL(x_dbl), (size_t)n_eval, (size_t)p_x, x_rm);
    col_to_row_major(REAL(d_dbl), (size_t)n_data, (size_t)p_d, d_rm);
    SEXP out = PROTECT(Rf_allocVector(REALSXP, n_eval));
    int ok = xnicherrust_kde_gaussian_c(x_rm, (size_t)n_eval, d_rm, (size_t)n_data, (size_t)p_x, REAL(out));
    if (!ok) Rf_error("kde_gaussian failed");
    UNPROTECT(3);
    return out;
}

SEXP C_xnicherrust_suitability(SEXP env_vec_sexp, SEXP dims_sexp, SEXP mu_sexp, SEXP linv_sexp, SEXP ret_log_sexp) {
    if (Rf_length(dims_sexp) != 2) Rf_error("env_dat_dims must be c(n_loc, p)");
    SEXP dims_int = PROTECT(Rf_coerceVector(dims_sexp, INTSXP));
    int n_loc = INTEGER(dims_int)[0];
    int p = INTEGER(dims_int)[1];
    if (n_loc < 0 || p <= 0 || p > 32) Rf_error("invalid env_dat_dims");
    if (Rf_length(env_vec_sexp) != (R_xlen_t)n_loc * (R_xlen_t)p) Rf_error("env_dat_vec length mismatch");
    if (Rf_length(mu_sexp) != p) Rf_error("mu length must equal p");
    int nr = 0, nc = 0;
    check_matrix_dims(linv_sexp, "L_inv", &nr, &nc);
    if (nr != p || nc != p) Rf_error("L_inv must be a p x p matrix");

    SEXP env_dbl = PROTECT(Rf_coerceVector(env_vec_sexp, REALSXP));
    SEXP mu_dbl = PROTECT(Rf_coerceVector(mu_sexp, REALSXP));
    SEXP linv_dbl = PROTECT(Rf_coerceVector(linv_sexp, REALSXP));
    int ret_log = Rf_asLogical(ret_log_sexp) == TRUE;
    SEXP out = PROTECT(Rf_allocVector(REALSXP, n_loc));
    if (n_loc > 0) {
        int ok = xnicherrust_suitability_c(
            REAL(env_dbl), (size_t)n_loc, (size_t)p,
            REAL(mu_dbl), REAL(linv_dbl), ret_log, NA_REAL, REAL(out));
        if (!ok) Rf_error("niche_suitability failed");
    }
    UNPROTECT(5);
    return out;
}

SEXP C_xnicherrust_eval_loglik(
    SEXP lik_kind_sexp, SEXP theta_sexp, SEXP env_occ_sexp,
    SEXP m_den_sexp, SEXP w_occ_sexp, SEXP w_den_sexp, SEXP eta_sexp,
    SEXP mu_c_sexp, SEXP mu_lam_sexp, SEXP ls_c_sexp, SEXP ls_lam_sexp,
    SEXP alpha_lam_sexp, SEXP want_grad_sexp, SEXP gs_rel_sexp, SEXP gs_abs_sexp) {
    int lik_kind = Rf_asInteger(lik_kind_sexp);
    int n_occ = 0, p = 0;
    check_matrix_dims(env_occ_sexp, "env_occ", &n_occ, &p);
    int n_theta = expected_theta_len_c(lik_kind, p);
    if (n_theta < 0) Rf_error("unknown likelihood kind %d", lik_kind);
    if (Rf_length(theta_sexp) != n_theta) Rf_error("theta length mismatch");

    SEXP th_dbl = PROTECT(Rf_coerceVector(theta_sexp, REALSXP));
    SEXP occ_dbl = PROTECT(Rf_coerceVector(env_occ_sexp, REALSXP));
    double *occ_rm = (double *)R_alloc((size_t)n_occ * (size_t)p, sizeof(double));
    col_to_row_major(REAL(occ_dbl), (size_t)n_occ, (size_t)p, occ_rm);

    double *den_rm = NULL;
    const double *wo_ptr = NULL;
    const double *wd_ptr = NULL;
    double *a_buf = NULL;
    int n_den = 0;
    int n_prot = 2;

    if (lik_kind == 0 || lik_kind == 1 || lik_kind == 3 || lik_kind == 5 || lik_kind == 7 || lik_kind == 9) {
        int p_d = 0;
        check_matrix_dims(m_den_sexp, "M_den", &n_den, &p_d);
        if (p_d != p) Rf_error("M_den must have p columns");
        SEXP den_dbl = PROTECT(Rf_coerceVector(m_den_sexp, REALSXP));
        n_prot += 1;
        den_rm = (double *)R_alloc((size_t)n_den * (size_t)p, sizeof(double));
        col_to_row_major(REAL(den_dbl), (size_t)n_den, (size_t)p, den_rm);
        a_buf = (double *)R_alloc((size_t)n_den, sizeof(double));
        if (lik_kind != 0) {
            if (Rf_length(w_occ_sexp) != n_occ) Rf_error("w_occ length mismatch");
            if (Rf_length(w_den_sexp) != n_den) Rf_error("w_den length mismatch");
            SEXP wo_dbl = PROTECT(Rf_coerceVector(w_occ_sexp, REALSXP));
            SEXP wd_dbl = PROTECT(Rf_coerceVector(w_den_sexp, REALSXP));
            n_prot += 2;
            wo_ptr = REAL(wo_dbl);
            wd_ptr = REAL(wd_dbl);
        }
    }

    const double *mu_c_ptr = NULL;
    if (mu_c_sexp != R_NilValue) {
        if (Rf_length(mu_c_sexp) != p) Rf_error("prior_mu_center length mismatch");
        SEXP mc = PROTECT(Rf_coerceVector(mu_c_sexp, REALSXP));
        n_prot += 1;
        mu_c_ptr = REAL(mc);
    }
    const double *ls_c_ptr = NULL;
    if (ls_c_sexp != R_NilValue) {
        if (Rf_length(ls_c_sexp) != p) Rf_error("prior_log_sigma_center length mismatch");
        SEXP lc = PROTECT(Rf_coerceVector(ls_c_sexp, REALSXP));
        n_prot += 1;
        ls_c_ptr = REAL(lc);
    }

    int want_grad = Rf_asLogical(want_grad_sexp) == TRUE;
    double *g_out = want_grad ? (double *)R_alloc((size_t)n_theta, sizeof(double)) : NULL;
    double val = xnicherrust_eval_loglik_c(
        lik_kind, REAL(th_dbl), (size_t)n_theta,
        occ_rm, (size_t)n_occ, den_rm, (size_t)n_den, wo_ptr, wd_ptr,
        (size_t)p, Rf_asReal(eta_sexp),
        mu_c_ptr, Rf_asReal(mu_lam_sexp), ls_c_ptr, Rf_asReal(ls_lam_sexp),
        Rf_asReal(alpha_lam_sexp),
        a_buf, g_out, Rf_asReal(gs_rel_sexp), Rf_asReal(gs_abs_sexp));

    if (!want_grad) {
        UNPROTECT(n_prot);
        return Rf_ScalarReal(val);
    }

    SEXP out = PROTECT(Rf_allocVector(VECSXP, 2));
    SEXP nms = PROTECT(Rf_allocVector(STRSXP, 2));
    SEXP g_sexp = PROTECT(Rf_allocVector(REALSXP, n_theta));
    memcpy(REAL(g_sexp), g_out, (size_t)n_theta * sizeof(double));
    SET_STRING_ELT(nms, 0, Rf_mkChar("f"));
    SET_STRING_ELT(nms, 1, Rf_mkChar("g"));
    SET_VECTOR_ELT(out, 0, Rf_ScalarReal(val));
    SET_VECTOR_ELT(out, 1, g_sexp);
    Rf_setAttrib(out, R_NamesSymbol, nms);
    UNPROTECT(n_prot + 3);
    return out;
}

SEXP C_create_niche_obj_ptr(
    SEXP lik_kind_sexp, SEXP grad_mode_sexp, SEXP env_occ_sexp,
    SEXP m_den_sexp, SEXP w_occ_sexp, SEXP w_den_sexp, SEXP eta_sexp,
    SEXP gs_sexp, SEXP mu_c_sexp, SEXP mu_lam_sexp, SEXP ls_c_sexp, SEXP ls_lam_sexp,
    SEXP alpha_lam_sexp) {
    int lik_kind = Rf_asInteger(lik_kind_sexp);
    int grad_mode = Rf_asInteger(grad_mode_sexp);
    int n_occ = 0, p = 0;
    check_matrix_dims(env_occ_sexp, "env_occ", &n_occ, &p);
    int n_theta = expected_theta_len_c(lik_kind, p);
    if (n_theta < 0) Rf_error("unknown likelihood kind %d", lik_kind);
    if (Rf_length(gs_sexp) != 2) Rf_error("gradstep must have length 2");

    int has_den = (lik_kind == 0 || lik_kind == 1 || lik_kind == 3 || lik_kind == 5 || lik_kind == 7 || lik_kind == 9);
    int n_den = 0, p_d = 0;
    if (has_den) {
        check_matrix_dims(m_den_sexp, "M_den", &n_den, &p_d);
        if (p_d != p) Rf_error("M_den must have p columns");
        if (lik_kind != 0 && (Rf_length(w_occ_sexp) != n_occ || Rf_length(w_den_sexp) != n_den)) {
            Rf_error("w_occ/w_den length mismatch");
        }
    }
    if (mu_c_sexp != R_NilValue && Rf_length(mu_c_sexp) != p) {
        Rf_error("prior_mu_center length mismatch");
    }
    if (ls_c_sexp != R_NilValue && Rf_length(ls_c_sexp) != p) {
        Rf_error("prior_log_sigma_center length mismatch");
    }

    SEXP occ_dbl = PROTECT(Rf_coerceVector(env_occ_sexp, REALSXP));
    SEXP gs_dbl = PROTECT(Rf_coerceVector(gs_sexp, REALSXP));
    SEXP den_dbl = R_NilValue, wo_dbl = R_NilValue, wd_dbl = R_NilValue;
    SEXP mc_dbl = R_NilValue, lc_dbl = R_NilValue;
    int n_prot = 2;
    if (has_den) {
        den_dbl = PROTECT(Rf_coerceVector(m_den_sexp, REALSXP));
        n_prot += 1;
        if (lik_kind != 0) {
            wo_dbl = PROTECT(Rf_coerceVector(w_occ_sexp, REALSXP));
            wd_dbl = PROTECT(Rf_coerceVector(w_den_sexp, REALSXP));
            n_prot += 2;
        }
    }
    if (mu_c_sexp != R_NilValue) {
        mc_dbl = PROTECT(Rf_coerceVector(mu_c_sexp, REALSXP));
        n_prot += 1;
    }
    if (ls_c_sexp != R_NilValue) {
        lc_dbl = PROTECT(Rf_coerceVector(ls_c_sexp, REALSXP));
        n_prot += 1;
    }

    NicheXptrCtx *c = (NicheXptrCtx *)calloc(1, sizeof(NicheXptrCtx));
    UcminfXptrWrap *w = (UcminfXptrWrap *)calloc(1, sizeof(UcminfXptrWrap));
    if (!c || !w) {
        free(c);
        free(w);
        Rf_error("out of memory");
    }

    size_t expected_n = (size_t)n_theta;
    c->p = (size_t)p;
    c->n_occ = (size_t)n_occ;
    c->eta = Rf_asReal(eta_sexp);
    c->lik_kind = lik_kind;
    c->grad_mode = grad_mode;
    c->gradstep_rel = REAL(gs_dbl)[0];
    c->gradstep_abs = REAL(gs_dbl)[1];
    c->mu_lambda = Rf_asReal(mu_lam_sexp);
    c->log_sigma_lambda = Rf_asReal(ls_lam_sexp);
    c->alpha_lambda = Rf_asReal(alpha_lam_sexp);

    double *occ_buf = (double *)malloc((size_t)n_occ * (size_t)p * sizeof(double));
    double *x_pert = (double *)malloc(expected_n * sizeof(double));
    if (!occ_buf || !x_pert) {
        free(occ_buf);
        free(x_pert);
        free(c);
        free(w);
        Rf_error("out of memory");
    }
    col_to_row_major(REAL(occ_dbl), (size_t)n_occ, (size_t)p, occ_buf);
    c->env_occ = occ_buf;
    c->x_pert = x_pert;

    if (has_den) {
        c->n_den = (size_t)n_den;
        double *den_buf = (double *)malloc((size_t)n_den * (size_t)p * sizeof(double));
        double *a_buf = (double *)malloc((size_t)n_den * sizeof(double));
        if (!den_buf || !a_buf) {
            free(den_buf); free(a_buf);
            free_niche_ctx(c); free(w); Rf_error("out of memory");
        }
        col_to_row_major(REAL(den_dbl), (size_t)n_den, (size_t)p, den_buf);
        c->m_den = den_buf;
        c->a_buf = a_buf;

        if (lik_kind != 0) {
            double *wo_buf = (double *)malloc((size_t)n_occ * sizeof(double));
            double *wd_buf = (double *)malloc((size_t)n_den * sizeof(double));
            if (!wo_buf || !wd_buf) {
                free(wo_buf); free(wd_buf);
                free_niche_ctx(c); free(w); Rf_error("out of memory");
            }
            memcpy(wo_buf, REAL(wo_dbl), (size_t)n_occ * sizeof(double));
            memcpy(wd_buf, REAL(wd_dbl), (size_t)n_den * sizeof(double));
            c->w_occ = wo_buf;
            c->w_den = wd_buf;
        }
    }

    if (mc_dbl != R_NilValue) {
        double *mc_buf = (double *)malloc((size_t)p * sizeof(double));
        if (!mc_buf) { free_niche_ctx(c); free(w); Rf_error("out of memory"); }
        memcpy(mc_buf, REAL(mc_dbl), (size_t)p * sizeof(double));
        c->mu_center = mc_buf;
    }
    if (lc_dbl != R_NilValue) {
        double *lc_buf = (double *)malloc((size_t)p * sizeof(double));
        if (!lc_buf) { free_niche_ctx(c); free(w); Rf_error("out of memory"); }
        memcpy(lc_buf, REAL(lc_dbl), (size_t)p * sizeof(double));
        c->log_sigma_center = lc_buf;
    }

    w->cb = xnicherrust_xptr_eval;
    w->ctx = c;
    w->free_ctx = free_niche_ctx;
    w->kind = 100;
    w->expected_n = expected_n;

    SEXP ptr = PROTECT(R_MakeExternalPtr(w, xptr_tag(), R_NilValue));
    R_RegisterCFinalizerEx(ptr, finalize_xptr_wrap, TRUE);
    UNPROTECT(n_prot + 1);
    return ptr;
}

SEXP C_xnicherrust_sobol(SEXP nseq_sexp, SEXP lower_sexp, SEXP upper_sexp, SEXP skip_sexp) {
    int nseq = Rf_asInteger(nseq_sexp);
    int skip = Rf_asInteger(skip_sexp);
    if (nseq < 1) Rf_error("nseq must be >= 1");
    if (skip < 1) Rf_error("skip must be >= 1");
    R_xlen_t dim = Rf_xlength(lower_sexp);
    if (dim < 1 || dim > 128) Rf_error("dim must be between 1 and 128");
    if (Rf_xlength(upper_sexp) != dim) Rf_error("lower and upper must have equal length");

    SEXP lo_dbl = PROTECT(Rf_coerceVector(lower_sexp, REALSXP));
    SEXP hi_dbl = PROTECT(Rf_coerceVector(upper_sexp, REALSXP));
    SEXP out = PROTECT(Rf_allocMatrix(REALSXP, nseq, (int)dim));
    int ok = xnicherrust_sobol_c(
        (size_t)nseq, (size_t)dim,
        REAL(lo_dbl), REAL(hi_dbl),
        (size_t)skip, REAL(out));
    if (!ok) Rf_error("sobol sequence generation failed (check finite lower <= upper)");
    UNPROTECT(3);
    return out;
}

static const R_CallMethodDef CallEntries[] = {
    {"C_xnicherrust_cvine_cholesky", (DL_FUNC)&C_xnicherrust_cvine_cholesky, 3},
    {"C_xnicherrust_kde_gaussian", (DL_FUNC)&C_xnicherrust_kde_gaussian, 2},
    {"C_xnicherrust_suitability", (DL_FUNC)&C_xnicherrust_suitability, 5},
    {"C_xnicherrust_eval_loglik", (DL_FUNC)&C_xnicherrust_eval_loglik, 15},
    {"C_create_niche_obj_ptr", (DL_FUNC)&C_create_niche_obj_ptr, 13},
    {"C_xnicherrust_sobol", (DL_FUNC)&C_xnicherrust_sobol, 4},
    {NULL, NULL, 0}
};

void attribute_visible R_init_xnicherrust(DllInfo *dll) {
    R_registerRoutines(dll, NULL, CallEntries, NULL, NULL);
    R_useDynamicSymbols(dll, FALSE);
    R_forceSymbols(dll, TRUE);
}
