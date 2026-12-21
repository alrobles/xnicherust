#include "xnicherrust_internal.h"
#include <R_ext/Visibility.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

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
    double v_lambda;
    double alpha_lambda;
    double log_r_center;
    double log_r_lambda;
    double beta_lambda;
    double delta_lambda;
    double *a_buf;
    double *x_pert;
} NicheXptrCtx;

extern void xnicherrust_xptr_eval(int n, const double *x, double *f, double *g, void *ctx);
extern int xnicherrust_cvine_cholesky_c(const double *v, size_t v_len, size_t d, double eta, double *l_out);
extern int xnicherrust_kde_gaussian_c(const double *x, size_t n_eval, const double *data, size_t n_data, size_t p, double *out);
extern int xnicherrust_sobol_c(
    size_t nseq, size_t dim, const double *lower, const double *upper,
    size_t skip, double *out_colmajor);

void rust_eh_personality(void) {}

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
    check_matrix_dims_c(x_sexp, "x", &n_eval, &p_x);
    check_matrix_dims_c(data_sexp, "data", &n_data, &p_d);
    if (p_x != p_d) Rf_error("x and data must have the same number of columns");
    SEXP x_dbl = PROTECT(Rf_coerceVector(x_sexp, REALSXP));
    SEXP d_dbl = PROTECT(Rf_coerceVector(data_sexp, REALSXP));
    double *x_rm = (double *)R_alloc((size_t)n_eval * (size_t)p_x, sizeof(double));
    double *d_rm = (double *)R_alloc((size_t)n_data * (size_t)p_d, sizeof(double));
    col_to_row_major_c(REAL(x_dbl), (size_t)n_eval, (size_t)p_x, x_rm);
    col_to_row_major_c(REAL(d_dbl), (size_t)n_data, (size_t)p_d, d_rm);
    SEXP out = PROTECT(Rf_allocVector(REALSXP, n_eval));
    int ok = xnicherrust_kde_gaussian_c(x_rm, (size_t)n_eval, d_rm, (size_t)n_data, (size_t)p_x, REAL(out));
    if (!ok) Rf_error("kde_gaussian failed");
    UNPROTECT(3);
    return out;
}

SEXP C_xnicherrust_suitability(
    SEXP env_vec_sexp, SEXP dims_sexp, SEXP mu_sexp, SEXP linv_sexp, SEXP ret_log_sexp,
    SEXP kind_sexp, SEXP proj_type_sexp, SEXP alpha_sexp, SEXP r_sexp,
    SEXP beta_sexp, SEXP delta_sexp, SEXP threads_sexp) {

    if (Rf_length(dims_sexp) != 2) Rf_error("env_dat_dims must be c(n_loc, p)");
    SEXP dims_int = PROTECT(Rf_coerceVector(dims_sexp, INTSXP));
    int n_loc = INTEGER(dims_int)[0];
    int p = INTEGER(dims_int)[1];
    if (n_loc < 0 || p <= 0 || p > 32) Rf_error("invalid env_dat_dims");
    if (Rf_length(env_vec_sexp) != (R_xlen_t)n_loc * (R_xlen_t)p) Rf_error("env_dat_vec length mismatch");
    if (Rf_length(mu_sexp) != p) Rf_error("mu length must equal p");
    int nr = 0, nc = 0;
    check_matrix_dims_c(linv_sexp, "L_inv", &nr, &nc);
    if (nr != p || nc != p) Rf_error("L_inv must be a p x p matrix");

    SEXP env_dbl = PROTECT(Rf_coerceVector(env_vec_sexp, REALSXP));
    SEXP mu_dbl = PROTECT(Rf_coerceVector(mu_sexp, REALSXP));
    SEXP linv_dbl = PROTECT(Rf_coerceVector(linv_sexp, REALSXP));
    int n_prot = 4;
    const double *al_ptr = NULL, *dl_ptr = NULL;
    if (alpha_sexp != R_NilValue && Rf_length(alpha_sexp) == p) {
        SEXP al = PROTECT(Rf_coerceVector(alpha_sexp, REALSXP));
        al_ptr = REAL(al);
        n_prot += 1;
    }
    if (delta_sexp != R_NilValue && Rf_length(delta_sexp) == p) {
        SEXP dl = PROTECT(Rf_coerceVector(delta_sexp, REALSXP));
        dl_ptr = REAL(dl);
        n_prot += 1;
    }

    int ret_log = Rf_asLogical(ret_log_sexp) == TRUE;
    int kind_code = Rf_asInteger(kind_sexp);
    int proj_type = Rf_asInteger(proj_type_sexp);
    double r_val = Rf_asReal(r_sexp);
    double beta_val = Rf_asReal(beta_sexp);
    int req_threads = Rf_asInteger(threads_sexp);

    SEXP out = PROTECT(Rf_allocVector(REALSXP, n_loc));
    if (n_loc > 0) {
        size_t pbytes = xnicherrust_suitability_plan_bytes_c();
        void *plan_buf = R_alloc(pbytes, 1);
        int ok = xnicherrust_suitability_prepare_c(
            plan_buf, (size_t)p, kind_code, proj_type, ret_log,
            REAL(mu_dbl), REAL(linv_dbl), al_ptr, r_val, beta_val, dl_ptr, NULL, NULL);
        if (!ok) Rf_error("niche_suitability prepare failed");

        const double *env_ptr = REAL(env_dbl);
        double *out_ptr = REAL(out);
        int chunk = 1024;
        int n_chunks = (n_loc + chunk - 1) / chunk;
        int eff_threads = (n_loc >= 4096) ? resolve_eff_threads_c(req_threads, n_chunks) : 1;

        if (eff_threads <= 1) {
            if (!xnicherrust_suitability_eval_range_c(plan_buf, env_ptr, (size_t)n_loc, 0, (size_t)n_loc, NA_REAL, out_ptr)) {
                Rf_error("niche_suitability failed");
            }
        } else {
            double na_val = NA_REAL;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(eff_threads)
#endif
            for (int c = 0; c < n_chunks; ++c) {
                size_t start = (size_t)c * (size_t)chunk;
                size_t count = (size_t)n_loc - start;
                if (count > (size_t)chunk) count = (size_t)chunk;
                xnicherrust_suitability_eval_range_c(plan_buf, env_ptr, (size_t)n_loc, start, count, na_val, out_ptr + start);
            }
        }
    }
    UNPROTECT(n_prot + 1);
    return out;
}

SEXP C_xnicherrust_eval_loglik(
    SEXP lik_kind_sexp, SEXP theta_sexp, SEXP env_occ_sexp,
    SEXP m_den_sexp, SEXP w_occ_sexp, SEXP w_den_sexp, SEXP eta_sexp,
    SEXP mu_c_sexp, SEXP mu_lam_sexp, SEXP ls_c_sexp, SEXP ls_lam_sexp,
    SEXP v_lam_sexp, SEXP alpha_lam_sexp, SEXP logr_lam_sexp,
    SEXP beta_lam_sexp, SEXP delta_lam_sexp,
    SEXP want_grad_sexp, SEXP gs_rel_sexp, SEXP gs_abs_sexp) {

    int lik_kind = Rf_asInteger(lik_kind_sexp);
    int n_occ = 0, p = 0;
    check_matrix_dims_c(env_occ_sexp, "env_occ", &n_occ, &p);
    int n_theta = expected_theta_len_c(lik_kind, p);
    if (n_theta < 0) Rf_error("unknown likelihood kind %d", lik_kind);
    if (Rf_length(theta_sexp) != n_theta) Rf_error("theta length mismatch");

    SEXP th_dbl = PROTECT(Rf_coerceVector(theta_sexp, REALSXP));
    SEXP occ_dbl = PROTECT(Rf_coerceVector(env_occ_sexp, REALSXP));
    double *occ_rm = (double *)R_alloc((size_t)n_occ * (size_t)p, sizeof(double));
    col_to_row_major_c(REAL(occ_dbl), (size_t)n_occ, (size_t)p, occ_rm);

    double *den_rm = NULL, *a_buf = NULL;
    const double *wo_ptr = NULL, *wd_ptr = NULL;
    int n_den = 0, n_prot = 2;
    int has_den = has_den_kind_c(lik_kind);
    int has_w = has_weights_kind_c(lik_kind);
    if (has_den) {
        int p_d = 0;
        check_matrix_dims_c(m_den_sexp, "M_den", &n_den, &p_d);
        if (p_d != p) Rf_error("M_den must have p columns");
        SEXP den_dbl = PROTECT(Rf_coerceVector(m_den_sexp, REALSXP));
        n_prot += 1;
        den_rm = (double *)R_alloc((size_t)n_den * (size_t)p, sizeof(double));
        col_to_row_major_c(REAL(den_dbl), (size_t)n_den, (size_t)p, den_rm);
        a_buf = (double *)R_alloc((size_t)n_den, sizeof(double));
        if (has_w) {
            if (Rf_length(w_occ_sexp) != n_occ || Rf_length(w_den_sexp) != n_den) {
                Rf_error("w_occ/w_den length mismatch");
            }
            SEXP wo_dbl = PROTECT(Rf_coerceVector(w_occ_sexp, REALSXP));
            SEXP wd_dbl = PROTECT(Rf_coerceVector(w_den_sexp, REALSXP));
            n_prot += 2;
            wo_ptr = REAL(wo_dbl);
            wd_ptr = REAL(wd_dbl);
        }
    }

    const double *mu_c_ptr = NULL, *ls_c_ptr = NULL;
    if (mu_c_sexp != R_NilValue) {
        if (Rf_length(mu_c_sexp) != p) Rf_error("prior_mu_center length mismatch");
        SEXP mc = PROTECT(Rf_coerceVector(mu_c_sexp, REALSXP));
        n_prot += 1;
        mu_c_ptr = REAL(mc);
    }
    if (ls_c_sexp != R_NilValue) {
        if (Rf_length(ls_c_sexp) != p) Rf_error("prior_log_sigma_center length mismatch");
        SEXP lc = PROTECT(Rf_coerceVector(ls_c_sexp, REALSXP));
        n_prot += 1;
        ls_c_ptr = REAL(lc);
    }

    NicheProblem prob;
    memset(&prob, 0, sizeof(prob));
    prob.p = (size_t)p;
    prob.n_occ = (size_t)n_occ;
    prob.n_den = (size_t)n_den;
    prob.eta = Rf_asReal(eta_sexp);
    prob.gradstep_rel = Rf_asReal(gs_rel_sexp);
    prob.gradstep_abs = Rf_asReal(gs_abs_sexp);
    prob.lik_kind = lik_kind;
    prob.grad_mode = 0;
    prob.env_occ = occ_rm;
    prob.m_den = den_rm;
    prob.w_occ = wo_ptr;
    prob.w_den = wd_ptr;
    prob.mu_center = mu_c_ptr;
    prob.log_sigma_center = ls_c_ptr;
    prob.log_r_center = log(10.0);
    prob.mu_lambda = Rf_asReal(mu_lam_sexp);
    prob.log_sigma_lambda = Rf_asReal(ls_lam_sexp);
    prob.v_lambda = Rf_asReal(v_lam_sexp);
    prob.alpha_lambda = Rf_asReal(alpha_lam_sexp);
    prob.log_r_lambda = Rf_asReal(logr_lam_sexp);
    prob.beta_lambda = Rf_asReal(beta_lam_sexp);
    prob.delta_lambda = Rf_asReal(delta_lam_sexp);

    int want_grad = Rf_asLogical(want_grad_sexp) == TRUE;
    if (!want_grad) {
        double val = xnicherrust_eval_prob_c(&prob, REAL(th_dbl), (size_t)n_theta, a_buf);
        UNPROTECT(n_prot);
        return Rf_ScalarReal(val);
    }

    NicheEvalCtx ctx;
    ctx.prob = &prob;
    ctx.a_buf = a_buf;
    ctx.x_pert = NULL;
    SEXP g_sexp = PROTECT(Rf_allocVector(REALSXP, n_theta));
    double val = 0.0;
    xnicherrust_batch_eval_cb(n_theta, REAL(th_dbl), &val, REAL(g_sexp), &ctx);

    SEXP out = PROTECT(Rf_allocVector(VECSXP, 2));
    SEXP nms = PROTECT(Rf_allocVector(STRSXP, 2));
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
    SEXP v_lam_sexp, SEXP alpha_lam_sexp, SEXP logr_lam_sexp,
    SEXP beta_lam_sexp, SEXP delta_lam_sexp) {

    int lik_kind = Rf_asInteger(lik_kind_sexp);
    int grad_mode = Rf_asInteger(grad_mode_sexp);
    int n_occ = 0, p = 0;
    check_matrix_dims_c(env_occ_sexp, "env_occ", &n_occ, &p);
    int n_theta = expected_theta_len_c(lik_kind, p);
    if (n_theta < 0) Rf_error("unknown likelihood kind %d", lik_kind);
    if (Rf_length(gs_sexp) != 2) Rf_error("gradstep must have length 2");

    int has_den = has_den_kind_c(lik_kind);
    int has_w = has_weights_kind_c(lik_kind);
    int n_den = 0, p_d = 0;
    if (has_den) {
        check_matrix_dims_c(m_den_sexp, "M_den", &n_den, &p_d);
        if (p_d != p) Rf_error("M_den must have p columns");
        if (has_w && (Rf_length(w_occ_sexp) != n_occ || Rf_length(w_den_sexp) != n_den)) {
            Rf_error("w_occ/w_den length mismatch");
        }
    }
    if (mu_c_sexp != R_NilValue && Rf_length(mu_c_sexp) != p) Rf_error("prior_mu_center mismatch");
    if (ls_c_sexp != R_NilValue && Rf_length(ls_c_sexp) != p) Rf_error("prior_log_sigma_center mismatch");

    SEXP occ_dbl = PROTECT(Rf_coerceVector(env_occ_sexp, REALSXP));
    SEXP gs_dbl = PROTECT(Rf_coerceVector(gs_sexp, REALSXP));
    SEXP den_dbl = R_NilValue, wo_dbl = R_NilValue, wd_dbl = R_NilValue;
    SEXP mc_dbl = R_NilValue, lc_dbl = R_NilValue;
    int n_prot = 2;
    if (has_den) {
        den_dbl = PROTECT(Rf_coerceVector(m_den_sexp, REALSXP));
        n_prot += 1;
        if (has_w) {
            wo_dbl = PROTECT(Rf_coerceVector(w_occ_sexp, REALSXP));
            wd_dbl = PROTECT(Rf_coerceVector(w_den_sexp, REALSXP));
            n_prot += 2;
        }
    }
    if (mu_c_sexp != R_NilValue) { mc_dbl = PROTECT(Rf_coerceVector(mu_c_sexp, REALSXP)); n_prot += 1; }
    if (ls_c_sexp != R_NilValue) { lc_dbl = PROTECT(Rf_coerceVector(ls_c_sexp, REALSXP)); n_prot += 1; }

    NicheXptrCtx *c = (NicheXptrCtx *)calloc(1, sizeof(NicheXptrCtx));
    UcminfXptrWrap *w = (UcminfXptrWrap *)calloc(1, sizeof(UcminfXptrWrap));
    if (!c || !w) { free(c); free(w); Rf_error("out of memory"); }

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
    c->v_lambda = Rf_asReal(v_lam_sexp);
    c->alpha_lambda = Rf_asReal(alpha_lam_sexp);
    c->log_r_center = log(10.0);
    c->log_r_lambda = Rf_asReal(logr_lam_sexp);
    c->beta_lambda = Rf_asReal(beta_lam_sexp);
    c->delta_lambda = Rf_asReal(delta_lam_sexp);

    double *occ_buf = (double *)malloc((size_t)n_occ * (size_t)p * sizeof(double));
    double *x_pert = (double *)malloc(expected_n * sizeof(double));
    if (!occ_buf || !x_pert) {
        free(occ_buf); free(x_pert); free(c); free(w); Rf_error("out of memory");
    }
    col_to_row_major_c(REAL(occ_dbl), (size_t)n_occ, (size_t)p, occ_buf);
    c->env_occ = occ_buf;
    c->x_pert = x_pert;

    if (has_den) {
        c->n_den = (size_t)n_den;
        double *den_buf = (double *)malloc((size_t)n_den * (size_t)p * sizeof(double));
        double *a_buf = (double *)malloc((size_t)n_den * sizeof(double));
        if (!den_buf || !a_buf) {
            free(den_buf); free(a_buf); free_niche_ctx(c); free(w); Rf_error("out of memory");
        }
        col_to_row_major_c(REAL(den_dbl), (size_t)n_den, (size_t)p, den_buf);
        c->m_den = den_buf;
        c->a_buf = a_buf;
        if (has_w) {
            double *wo_buf = (double *)malloc((size_t)n_occ * sizeof(double));
            double *wd_buf = (double *)malloc((size_t)n_den * sizeof(double));
            if (!wo_buf || !wd_buf) {
                free(wo_buf); free(wd_buf); free_niche_ctx(c); free(w); Rf_error("out of memory");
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
    if (nseq < 1 || skip < 1) Rf_error("nseq and skip must be >= 1");
    R_xlen_t dim = Rf_xlength(lower_sexp);
    if (dim < 1 || dim > 128 || Rf_xlength(upper_sexp) != dim) {
        Rf_error("invalid lower/upper length");
    }
    SEXP lo_dbl = PROTECT(Rf_coerceVector(lower_sexp, REALSXP));
    SEXP hi_dbl = PROTECT(Rf_coerceVector(upper_sexp, REALSXP));
    SEXP out = PROTECT(Rf_allocMatrix(REALSXP, nseq, (int)dim));
    int ok = xnicherrust_sobol_c(
        (size_t)nseq, (size_t)dim, REAL(lo_dbl), REAL(hi_dbl), (size_t)skip, REAL(out));
    if (!ok) Rf_error("sobol sequence generation failed");
    UNPROTECT(3);
    return out;
}

static const R_CallMethodDef CallEntries[] = {
    {"C_xnicherrust_cvine_cholesky", (DL_FUNC)&C_xnicherrust_cvine_cholesky, 3},
    {"C_xnicherrust_kde_gaussian", (DL_FUNC)&C_xnicherrust_kde_gaussian, 2},
    {"C_xnicherrust_suitability", (DL_FUNC)&C_xnicherrust_suitability, 12},
    {"C_xnicherrust_eval_loglik", (DL_FUNC)&C_xnicherrust_eval_loglik, 19},
    {"C_create_niche_obj_ptr", (DL_FUNC)&C_create_niche_obj_ptr, 17},
    {"C_xnicherrust_sobol", (DL_FUNC)&C_xnicherrust_sobol, 4},
    {"C_xnicherrust_optimize_batch", (DL_FUNC)&C_xnicherrust_optimize_batch, 20},
    {"C_xnicherrust_cv_batch", (DL_FUNC)&C_xnicherrust_cv_batch, 20},
    {"C_xnicherrust_pen_hessian", (DL_FUNC)&C_xnicherrust_pen_hessian, 16},
    {"C_xnicherrust_niche_mode", (DL_FUNC)&C_xnicherrust_niche_mode, 9},
    {NULL, NULL, 0}
};

void attribute_visible R_init_xnicherrust(DllInfo *dll) {
    R_registerRoutines(dll, NULL, CallEntries, NULL, NULL);
    R_useDynamicSymbols(dll, FALSE);
    R_forceSymbols(dll, TRUE);
}
