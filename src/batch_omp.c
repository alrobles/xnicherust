#include "xnicherrust_internal.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

SEXP C_xnicherrust_optimize_batch(
    SEXP lik_kind_sexp, SEXP grad_mode_sexp, SEXP starts_mat_sexp,
    SEXP env_occ_sexp, SEXP m_den_sexp, SEXP w_occ_sexp, SEXP w_den_sexp,
    SEXP eta_sexp, SEXP gs_sexp,
    SEXP mu_c_sexp, SEXP mu_lam_sexp, SEXP ls_c_sexp, SEXP ls_lam_sexp,
    SEXP v_lam_sexp, SEXP alpha_lam_sexp, SEXP logr_lam_sexp,
    SEXP beta_lam_sexp, SEXP delta_lam_sexp, SEXP ctrl_sexp, SEXP threads_sexp) {

    int lik_kind = Rf_asInteger(lik_kind_sexp);
    int grad_mode = Rf_asInteger(grad_mode_sexp);
    int n_occ = 0, p = 0;
    check_matrix_dims_c(env_occ_sexp, "env_occ", &n_occ, &p);
    int n_theta = expected_theta_len_c(lik_kind, p);
    if (n_theta < 0) Rf_error("unknown likelihood kind %d", lik_kind);

    SEXP st_dim = Rf_getAttrib(starts_mat_sexp, R_DimSymbol);
    if (st_dim == R_NilValue || Rf_length(st_dim) != 2) {
        Rf_error("starts_mat must be a numeric matrix [n_theta x S]");
    }
    int st_r = INTEGER(st_dim)[0];
    int S = INTEGER(st_dim)[1];
    if (st_r != n_theta || S < 1) Rf_error("starts_mat dimensions mismatch");
    if (Rf_length(gs_sexp) != 2) Rf_error("gradstep must have length 2");
    if (Rf_length(ctrl_sexp) != 4) Rf_error("ctrl_vec must have length 4");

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

    SEXP st_dbl = PROTECT(Rf_coerceVector(starts_mat_sexp, REALSXP));
    SEXP occ_dbl = PROTECT(Rf_coerceVector(env_occ_sexp, REALSXP));
    SEXP gs_dbl = PROTECT(Rf_coerceVector(gs_sexp, REALSXP));
    SEXP ctrl_dbl = PROTECT(Rf_coerceVector(ctrl_sexp, REALSXP));
    int n_prot = 4;
    SEXP den_dbl = R_NilValue, wo_dbl = R_NilValue, wd_dbl = R_NilValue;
    SEXP mc_dbl = R_NilValue, lc_dbl = R_NilValue;
    if (has_den) {
        den_dbl = PROTECT(Rf_coerceVector(m_den_sexp, REALSXP));
        n_prot += 1;
        if (has_w) {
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

    double *occ_rm = (double *)R_alloc((size_t)n_occ * (size_t)p, sizeof(double));
    col_to_row_major_c(REAL(occ_dbl), (size_t)n_occ, (size_t)p, occ_rm);
    double *den_rm = NULL;
    if (has_den) {
        den_rm = (double *)R_alloc((size_t)n_den * (size_t)p, sizeof(double));
        col_to_row_major_c(REAL(den_dbl), (size_t)n_den, (size_t)p, den_rm);
    }

    NicheProblem prob;
    memset(&prob, 0, sizeof(prob));
    prob.p = (size_t)p;
    prob.n_occ = (size_t)n_occ;
    prob.n_den = (size_t)n_den;
    prob.eta = Rf_asReal(eta_sexp);
    prob.gradstep_rel = REAL(gs_dbl)[0];
    prob.gradstep_abs = REAL(gs_dbl)[1];
    prob.lik_kind = lik_kind;
    prob.grad_mode = grad_mode;
    prob.env_occ = occ_rm;
    prob.m_den = den_rm;
    prob.w_occ = has_w ? REAL(wo_dbl) : NULL;
    prob.w_den = has_w ? REAL(wd_dbl) : NULL;
    prob.mu_center = mc_dbl != R_NilValue ? REAL(mc_dbl) : NULL;
    prob.log_sigma_center = lc_dbl != R_NilValue ? REAL(lc_dbl) : NULL;
    prob.log_r_center = log(10.0);
    prob.mu_lambda = Rf_asReal(mu_lam_sexp);
    prob.log_sigma_lambda = Rf_asReal(ls_lam_sexp);
    prob.v_lambda = Rf_asReal(v_lam_sexp);
    prob.alpha_lambda = Rf_asReal(alpha_lam_sexp);
    prob.log_r_lambda = Rf_asReal(logr_lam_sexp);
    prob.beta_lambda = Rf_asReal(beta_lam_sexp);
    prob.delta_lambda = Rf_asReal(delta_lam_sexp);

    UcminfApi api;
    ucminfrust_load_api(&api);
    size_t work_len = api.work_len((size_t)n_theta);
    double grtol = REAL(ctrl_dbl)[0];
    double xtol = REAL(ctrl_dbl)[1];
    double stepmax = REAL(ctrl_dbl)[2];
    int maxeval = (int)REAL(ctrl_dbl)[3];

    SEXP par_mat = PROTECT(Rf_allocMatrix(REALSXP, n_theta, S));
    SEXP val_vec = PROTECT(Rf_allocVector(REALSXP, S));
    SEXP conv_vec = PROTECT(Rf_allocVector(INTSXP, S));
    SEXP neval_vec = PROTECT(Rf_allocVector(INTSXP, S));

    const double *starts_ptr = REAL(st_dbl);
    double *par_ptr = REAL(par_mat);
    double *val_ptr = REAL(val_vec);
    int *conv_ptr = INTEGER(conv_vec);
    int *neval_ptr = INTEGER(neval_vec);

    int eff_threads = resolve_eff_threads_c(Rf_asInteger(threads_sexp), S);
    size_t stride = (work_len + (size_t)n_den + (size_t)n_theta + 7ULL) & ~7ULL;
    double *slab = (double *)calloc((size_t)eff_threads * stride, sizeof(double));
    if (!slab) Rf_error("out of memory allocating batch scratch slab");

#ifdef _OPENMP
#pragma omp parallel num_threads(eff_threads)
#endif
    {
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        double *base = slab + (size_t)tid * stride;
        double *work_t = base;
        double *a_buf_t = (n_den > 0) ? (base + work_len) : NULL;
        double *x_pert_t = base + work_len + (size_t)n_den;
        NicheEvalCtx ctx_t;
        ctx_t.prob = &prob;
        ctx_t.a_buf = a_buf_t;
        ctx_t.x_pert = x_pert_t;

#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
        for (int s = 0; s < S; ++s) {
            const double *x0 = starts_ptr + (size_t)s * (size_t)n_theta;
            double *par_out = par_ptr + (size_t)s * (size_t)n_theta;
            memset(work_t, 0, work_len * sizeof(double));
            memcpy(work_t, x0, (size_t)n_theta * sizeof(double));
            double fval = 0.0, maxgrad = 0.0, laststep = 0.0;
            int neval = 0, status = 0;
            api.xptr_run_c(
                (size_t)n_theta, work_t, work_len,
                grtol, xtol, stepmax, maxeval, 0,
                xnicherrust_batch_eval_cb, &ctx_t,
                &fval, &neval, &maxgrad, &laststep, &status);
            memcpy(par_out, work_t, (size_t)n_theta * sizeof(double));
            val_ptr[s] = fval;
            conv_ptr[s] = status;
            neval_ptr[s] = neval;
        }
    }
    free(slab);

    SEXP out = PROTECT(Rf_allocVector(VECSXP, 4));
    SEXP nms = PROTECT(Rf_allocVector(STRSXP, 4));
    SET_STRING_ELT(nms, 0, Rf_mkChar("par"));
    SET_STRING_ELT(nms, 1, Rf_mkChar("value"));
    SET_STRING_ELT(nms, 2, Rf_mkChar("convergence"));
    SET_STRING_ELT(nms, 3, Rf_mkChar("neval"));
    SET_VECTOR_ELT(out, 0, par_mat);
    SET_VECTOR_ELT(out, 1, val_vec);
    SET_VECTOR_ELT(out, 2, conv_vec);
    SET_VECTOR_ELT(out, 3, neval_vec);
    Rf_setAttrib(out, R_NamesSymbol, nms);
    UNPROTECT(n_prot + 6);
    return out;
}

SEXP C_xnicherrust_cv_batch(
    SEXP lik_kind_sexp, SEXP grad_mode_sexp, SEXP fold_id_sexp, SEXP k_eff_sexp,
    SEXP starts_all_sexp, SEXP env_occ_sexp, SEXP m_den_sexp, SEXP w_occ_sexp, SEXP w_den_sexp,
    SEXP eta_sexp, SEXP gs_sexp,
    SEXP mu_centers_sexp, SEXP mu_lam_sexp, SEXP ls_centers_sexp, SEXP ls_lam_sexp,
    SEXP v_lam_sexp, SEXP alpha_lam_sexp, SEXP logr_lam_sexp,
    SEXP extra_lam_sexp, SEXP ctrl_threads_sexp) {

    int lik_kind = Rf_asInteger(lik_kind_sexp);
    int grad_mode = Rf_asInteger(grad_mode_sexp);
    int k_eff = Rf_asInteger(k_eff_sexp);
    int n_occ = 0, p = 0;
    check_matrix_dims_c(env_occ_sexp, "env_occ", &n_occ, &p);
    int n_theta = expected_theta_len_c(lik_kind, p);
    if (n_theta < 0) Rf_error("unknown likelihood kind %d", lik_kind);
    if (k_eff < 2 || Rf_length(fold_id_sexp) != n_occ) Rf_error("invalid fold_id or k_eff");
    if (Rf_length(extra_lam_sexp) != 2 || Rf_length(ctrl_threads_sexp) != 5) {
        Rf_error("extra_lam_vec / ctrl_threads_vec length mismatch");
    }

    SEXP st_dim = Rf_getAttrib(starts_all_sexp, R_DimSymbol);
    if (st_dim == R_NilValue || Rf_length(st_dim) != 2) Rf_error("starts_all must be a matrix");
    int st_r = INTEGER(st_dim)[0];
    int total_starts = INTEGER(st_dim)[1];
    if (st_r != n_theta || total_starts < k_eff || (total_starts % k_eff) != 0) {
        Rf_error("starts_all dimensions incompatible with n_theta and k_eff");
    }
    int S = total_starts / k_eff;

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

    SEXP fid_int = PROTECT(Rf_coerceVector(fold_id_sexp, INTSXP));
    SEXP st_dbl = PROTECT(Rf_coerceVector(starts_all_sexp, REALSXP));
    SEXP occ_dbl = PROTECT(Rf_coerceVector(env_occ_sexp, REALSXP));
    SEXP gs_dbl = PROTECT(Rf_coerceVector(gs_sexp, REALSXP));
    SEXP mc_dbl = PROTECT(Rf_coerceVector(mu_centers_sexp, REALSXP));
    SEXP lc_dbl = PROTECT(Rf_coerceVector(ls_centers_sexp, REALSXP));
    SEXP ex_dbl = PROTECT(Rf_coerceVector(extra_lam_sexp, REALSXP));
    SEXP ct_dbl = PROTECT(Rf_coerceVector(ctrl_threads_sexp, REALSXP));
    int n_prot = 8;
    SEXP den_dbl = R_NilValue, wo_dbl = R_NilValue, wd_dbl = R_NilValue;
    if (has_den) {
        den_dbl = PROTECT(Rf_coerceVector(m_den_sexp, REALSXP));
        n_prot += 1;
        if (has_w) {
            wo_dbl = PROTECT(Rf_coerceVector(w_occ_sexp, REALSXP));
            wd_dbl = PROTECT(Rf_coerceVector(w_den_sexp, REALSXP));
            n_prot += 2;
        }
    }

    double *occ_rm = (double *)R_alloc((size_t)n_occ * (size_t)p, sizeof(double));
    col_to_row_major_c(REAL(occ_dbl), (size_t)n_occ, (size_t)p, occ_rm);
    double *den_rm = NULL;
    if (has_den) {
        den_rm = (double *)R_alloc((size_t)n_den * (size_t)p, sizeof(double));
        col_to_row_major_c(REAL(den_dbl), (size_t)n_den, (size_t)p, den_rm);
    }

    const int *fid = INTEGER(fid_int);
    const double *wo_src = has_w ? REAL(wo_dbl) : NULL;
    const double *wd_src = has_w ? REAL(wd_dbl) : NULL;
    const double *mc_all = REAL(mc_dbl);
    const double *lc_all = REAL(lc_dbl);
    const double *starts_all = REAL(st_dbl);

    double eta = Rf_asReal(eta_sexp);
    double gs_rel = REAL(gs_dbl)[0], gs_abs = REAL(gs_dbl)[1];
    double mu_lam = Rf_asReal(mu_lam_sexp), ls_lam = Rf_asReal(ls_lam_sexp);
    double v_lam = Rf_asReal(v_lam_sexp), alpha_lam = Rf_asReal(alpha_lam_sexp);
    double logr_lam = Rf_asReal(logr_lam_sexp);
    double beta_lam = REAL(ex_dbl)[0], delta_lam = REAL(ex_dbl)[1];
    double grtol = REAL(ct_dbl)[0], xtol = REAL(ct_dbl)[1], stepmax = REAL(ct_dbl)[2];
    int maxeval = (int)REAL(ct_dbl)[3], req_threads = (int)REAL(ct_dbl)[4];

    UcminfApi api;
    ucminfrust_load_api(&api);
    size_t work_len = api.work_len((size_t)n_theta);
    int eff_threads = resolve_eff_threads_c(req_threads, total_starts);

    double *sol_par = (double *)calloc((size_t)total_starts * (size_t)n_theta, sizeof(double));
    double *sol_val = (double *)calloc((size_t)total_starts, sizeof(double));
    int *sol_conv = (int *)calloc((size_t)total_starts, sizeof(int));
    size_t stride = (work_len + (size_t)n_den + (size_t)n_theta + (size_t)n_occ * (size_t)(p + 1) + 7ULL) & ~7ULL;
    double *slab = (double *)calloc((size_t)eff_threads * stride, sizeof(double));
    if (!sol_par || !sol_val || !sol_conv || !slab) {
        free(sol_par); free(sol_val); free(sol_conv); free(slab);
        Rf_error("out of memory in cv_batch");
    }

#ifdef _OPENMP
#pragma omp parallel num_threads(eff_threads)
#endif
    {
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        double *base = slab + (size_t)tid * stride;
        double *work_t = base;
        double *a_buf_t = (n_den > 0) ? (base + work_len) : NULL;
        double *x_pert_t = base + work_len + (size_t)n_den;
        double *fold_occ_t = x_pert_t + (size_t)n_theta;
        double *fold_wo_t = fold_occ_t + (size_t)n_occ * (size_t)p;

#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
        for (int t = 0; t < total_starts; ++t) {
            int f = t / S;
            size_t n_tr = 0;
            for (int i = 0; i < n_occ; ++i) {
                if (fid[i] != f) {
                    memcpy(fold_occ_t + n_tr * (size_t)p, occ_rm + (size_t)i * (size_t)p, (size_t)p * sizeof(double));
                    if (has_w) fold_wo_t[n_tr] = wo_src[i];
                    n_tr++;
                }
            }
            NicheProblem prob;
            memset(&prob, 0, sizeof(prob));
            prob.p = (size_t)p;
            prob.n_occ = n_tr;
            prob.n_den = (size_t)n_den;
            prob.eta = eta;
            prob.gradstep_rel = gs_rel;
            prob.gradstep_abs = gs_abs;
            prob.lik_kind = lik_kind;
            prob.grad_mode = grad_mode;
            prob.env_occ = fold_occ_t;
            prob.m_den = den_rm;
            prob.w_occ = has_w ? fold_wo_t : NULL;
            prob.w_den = wd_src;
            prob.mu_center = mc_all + (size_t)f * (size_t)p;
            prob.log_sigma_center = lc_all + (size_t)f * (size_t)p;
            prob.log_r_center = log(10.0);
            prob.mu_lambda = mu_lam;
            prob.log_sigma_lambda = ls_lam;
            prob.v_lambda = v_lam;
            prob.alpha_lambda = alpha_lam;
            prob.log_r_lambda = logr_lam;
            prob.beta_lambda = beta_lam;
            prob.delta_lambda = delta_lam;

            NicheEvalCtx ctx_t;
            ctx_t.prob = &prob;
            ctx_t.a_buf = a_buf_t;
            ctx_t.x_pert = x_pert_t;

            const double *x0 = starts_all + (size_t)t * (size_t)n_theta;
            memset(work_t, 0, work_len * sizeof(double));
            memcpy(work_t, x0, (size_t)n_theta * sizeof(double));
            double fval = 0.0, maxgrad = 0.0, laststep = 0.0;
            int neval = 0, status = 0;
            api.xptr_run_c(
                (size_t)n_theta, work_t, work_len,
                grtol, xtol, stepmax, maxeval, 0,
                xnicherrust_batch_eval_cb, &ctx_t,
                &fval, &neval, &maxgrad, &laststep, &status);
            memcpy(sol_par + (size_t)t * (size_t)n_theta, work_t, (size_t)n_theta * sizeof(double));
            sol_val[t] = fval;
            sol_conv[t] = status;
        }
    }

    SEXP theta_mat = PROTECT(Rf_allocMatrix(REALSXP, n_theta, k_eff));
    SEXP tr_ll = PROTECT(Rf_allocVector(REALSXP, k_eff));
    SEXP te_ll = PROTECT(Rf_allocVector(REALSXP, k_eff));
    SEXP conv_out = PROTECT(Rf_allocVector(INTSXP, k_eff));
    SEXP n_test_out = PROTECT(Rf_allocVector(INTSXP, k_eff));

    double *test_occ_buf = slab;
    double *test_wo_buf = test_occ_buf + (size_t)n_occ * (size_t)p;
    double *a_buf_seq = (n_den > 0) ? (test_wo_buf + (size_t)n_occ) : NULL;

    for (int f = 0; f < k_eff; ++f) {
        int best_t = f * S;
        int best_is_conv = (sol_conv[best_t] == 1 || sol_conv[best_t] == 2);
        double best_ll = -sol_val[best_t];
        for (int s = 1; s < S; ++s) {
            int t = f * S + s;
            int is_c = (sol_conv[t] == 1 || sol_conv[t] == 2);
            double ll = -sol_val[t];
            if ((is_c && !best_is_conv) || (is_c == best_is_conv && ll > best_ll)) {
                best_t = t;
                best_is_conv = is_c;
                best_ll = ll;
            }
        }
        const double *th_best = sol_par + (size_t)best_t * (size_t)n_theta;
        memcpy(REAL(theta_mat) + (size_t)f * (size_t)n_theta, th_best, (size_t)n_theta * sizeof(double));
        REAL(tr_ll)[f] = best_ll;
        INTEGER(conv_out)[f] = sol_conv[best_t];

        size_t n_te = 0;
        for (int i = 0; i < n_occ; ++i) {
            if (fid[i] == f) {
                memcpy(test_occ_buf + n_te * (size_t)p, occ_rm + (size_t)i * (size_t)p, (size_t)p * sizeof(double));
                if (has_w) test_wo_buf[n_te] = wo_src[i];
                n_te++;
            }
        }
        INTEGER(n_test_out)[f] = (int)n_te;
        NicheProblem te_prob;
        memset(&te_prob, 0, sizeof(te_prob));
        te_prob.p = (size_t)p;
        te_prob.n_occ = n_te;
        te_prob.n_den = (size_t)n_den;
        te_prob.eta = eta;
        te_prob.lik_kind = lik_kind;
        te_prob.env_occ = test_occ_buf;
        te_prob.m_den = den_rm;
        te_prob.w_occ = has_w ? test_wo_buf : NULL;
        te_prob.w_den = wd_src;
        double nll_te = xnicherrust_eval_prob_c(&te_prob, th_best, (size_t)n_theta, a_buf_seq);
        REAL(te_ll)[f] = -nll_te;
    }

    free(sol_par); free(sol_val); free(sol_conv); free(slab);

    SEXP out = PROTECT(Rf_allocVector(VECSXP, 5));
    SEXP nms = PROTECT(Rf_allocVector(STRSXP, 5));
    SET_STRING_ELT(nms, 0, Rf_mkChar("theta_mat"));
    SET_STRING_ELT(nms, 1, Rf_mkChar("train_loglik"));
    SET_STRING_ELT(nms, 2, Rf_mkChar("test_loglik"));
    SET_STRING_ELT(nms, 3, Rf_mkChar("convergence"));
    SET_STRING_ELT(nms, 4, Rf_mkChar("n_test"));
    SET_VECTOR_ELT(out, 0, theta_mat);
    SET_VECTOR_ELT(out, 1, tr_ll);
    SET_VECTOR_ELT(out, 2, te_ll);
    SET_VECTOR_ELT(out, 3, conv_out);
    SET_VECTOR_ELT(out, 4, n_test_out);
    Rf_setAttrib(out, R_NamesSymbol, nms);
    UNPROTECT(n_prot + 7);
    return out;
}

SEXP C_xnicherrust_pen_hessian(
    SEXP lik_kind_sexp, SEXP theta_sexp, SEXP env_occ_sexp, SEXP m_den_sexp,
    SEXP w_occ_sexp, SEXP w_den_sexp, SEXP eta_sexp,
    SEXP mu_c_sexp, SEXP mu_lam_sexp, SEXP ls_c_sexp, SEXP ls_lam_sexp,
    SEXP v_lam_sexp, SEXP alpha_lam_sexp, SEXP logr_lam_sexp,
    SEXP beta_lam_sexp, SEXP delta_lam_sexp) {

    int lik_kind = Rf_asInteger(lik_kind_sexp);
    int n_occ = 0, p = 0;
    check_matrix_dims_c(env_occ_sexp, "env_occ", &n_occ, &p);
    int n_theta = expected_theta_len_c(lik_kind, p);
    if (n_theta < 0 || Rf_length(theta_sexp) != n_theta) Rf_error("invalid lik_kind or theta length");

    int has_den = has_den_kind_c(lik_kind);
    int has_w = has_weights_kind_c(lik_kind);
    int n_den = 0, p_d = 0;
    if (has_den) {
        check_matrix_dims_c(m_den_sexp, "M_den", &n_den, &p_d);
        if (p_d != p) Rf_error("M_den must have p columns");
    }

    SEXP th_dbl = PROTECT(Rf_coerceVector(theta_sexp, REALSXP));
    SEXP occ_dbl = PROTECT(Rf_coerceVector(env_occ_sexp, REALSXP));
    int n_prot = 2;
    SEXP den_dbl = R_NilValue, wo_dbl = R_NilValue, wd_dbl = R_NilValue;
    SEXP mc_dbl = R_NilValue, lc_dbl = R_NilValue;
    if (has_den) {
        den_dbl = PROTECT(Rf_coerceVector(m_den_sexp, REALSXP));
        n_prot += 1;
        if (has_w) {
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

    double *occ_rm = (double *)R_alloc((size_t)n_occ * (size_t)p, sizeof(double));
    col_to_row_major_c(REAL(occ_dbl), (size_t)n_occ, (size_t)p, occ_rm);
    double *den_rm = NULL, *a_buf = NULL;
    if (has_den) {
        den_rm = (double *)R_alloc((size_t)n_den * (size_t)p, sizeof(double));
        col_to_row_major_c(REAL(den_dbl), (size_t)n_den, (size_t)p, den_rm);
        a_buf = (double *)R_alloc((size_t)n_den, sizeof(double));
    }

    NicheProblem prob;
    memset(&prob, 0, sizeof(prob));
    prob.p = (size_t)p;
    prob.n_occ = (size_t)n_occ;
    prob.n_den = (size_t)n_den;
    prob.eta = Rf_asReal(eta_sexp);
    prob.lik_kind = lik_kind;
    prob.env_occ = occ_rm;
    prob.m_den = den_rm;
    prob.w_occ = has_w ? REAL(wo_dbl) : NULL;
    prob.w_den = has_w ? REAL(wd_dbl) : NULL;
    prob.mu_center = mc_dbl != R_NilValue ? REAL(mc_dbl) : NULL;
    prob.log_sigma_center = lc_dbl != R_NilValue ? REAL(lc_dbl) : NULL;
    prob.log_r_center = log(10.0);
    prob.mu_lambda = Rf_asReal(mu_lam_sexp);
    prob.log_sigma_lambda = Rf_asReal(ls_lam_sexp);
    prob.v_lambda = Rf_asReal(v_lam_sexp);
    prob.alpha_lambda = Rf_asReal(alpha_lam_sexp);
    prob.log_r_lambda = Rf_asReal(logr_lam_sexp);
    prob.beta_lambda = Rf_asReal(beta_lam_sexp);
    prob.delta_lambda = Rf_asReal(delta_lam_sexp);

    SEXP h_mat = PROTECT(Rf_allocMatrix(REALSXP, n_theta, n_theta));
    int ok = xnicherrust_pen_hessian_c(&prob, REAL(th_dbl), (size_t)n_theta, a_buf, REAL(h_mat));
    (void)ok;
    UNPROTECT(n_prot + 1);
    return h_mat;
}

SEXP C_xnicherrust_niche_mode(
    SEXP p_sexp, SEXP kind_sexp, SEXP mu_sexp, SEXP linv_sexp,
    SEXP alpha_sexp, SEXP r_sexp, SEXP beta_sexp, SEXP delta_sexp, SEXP ret_log_sexp) {
    int p = Rf_asInteger(p_sexp);
    int kind_code = Rf_asInteger(kind_sexp);
    int ret_log = Rf_asLogical(ret_log_sexp) == TRUE;
    if (p < 1 || p > 32 || Rf_length(mu_sexp) != p) Rf_error("invalid p or mu");

    SEXP mu_dbl = PROTECT(Rf_coerceVector(mu_sexp, REALSXP));
    SEXP linv_dbl = PROTECT(Rf_coerceVector(linv_sexp, REALSXP));
    int n_prot = 2;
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

    size_t pbytes = xnicherrust_suitability_plan_bytes_c();
    void *plan_buf = R_alloc(pbytes, 1);
    SEXP mode_out = PROTECT(Rf_allocVector(REALSXP, p));
    double l_mode = 0.0;
    int ok = xnicherrust_suitability_prepare_c(
        plan_buf, (size_t)p, kind_code, 0, ret_log,
        REAL(mu_dbl), REAL(linv_dbl), al_ptr,
        Rf_asReal(r_sexp), Rf_asReal(beta_sexp), dl_ptr,
        REAL(mode_out), &l_mode);
    if (!ok) Rf_error("niche_mode calculation failed");

    SEXP out = PROTECT(Rf_allocVector(VECSXP, 2));
    SEXP nms = PROTECT(Rf_allocVector(STRSXP, 2));
    SET_STRING_ELT(nms, 0, Rf_mkChar("mode"));
    SET_STRING_ELT(nms, 1, Rf_mkChar("log_kernel_mode"));
    SET_VECTOR_ELT(out, 0, mode_out);
    SET_VECTOR_ELT(out, 1, Rf_ScalarReal(l_mode));
    Rf_setAttrib(out, R_NamesSymbol, nms);
    UNPROTECT(n_prot + 3);
    return out;
}
