#include "tcatch_interno.h"

/* ---------- Extremos de la S-ACF (versión 0.2.0; ver la referencia) ---------- */

/* Centinela N: los features de la S-ACF no pasan de N (NaN queda NaN). */
static double acotar_en_n(double valor, int64_t n) {
    return (valor > (double)n) ? (double)n : valor;
}

/* ¿El mínimo local r[j] tiene prominencia >= umbral? Prominencia topográfica
 * (la de scipy.signal.peak_prominences sobre -r): a ambos lados de j debe
 * aparecer un valor >= r[j] + umbral antes de un valor < r[j]. El lado
 * izquierdo recorre r[inicio .. j - 1]. Devuelve 1 (sí), 0 (no) o -1 si el lado
 * derecho llegó al final de r sin decidir y todavía faltan lags (completo = 0).
 * Misma lógica que _decidir_minimo en la referencia. */
static int decidir_minimo(const double *r, int64_t len, int64_t j, double umbral,
                          int completo, int64_t inicio) {
    double v = r[j];
    double alto = v + umbral;
    int izquierda = 0;
    for (int64_t i = j - 1; i >= inicio; --i) {
        if (r[i] >= alto) {
            izquierda = 1;
            break;
        }
        if (r[i] < v) {
            break;
        }
    }
    if (!izquierda) {
        return 0;
    }
    for (int64_t i = j + 1; i < len; ++i) {
        if (r[i] >= alto) {
            return 1;
        }
        if (r[i] < v) {
            return 0;
        }
    }
    return completo ? 0 : -1;
}

/* 1. SB_BinaryStats_mean_longstretch1_T */
static double feat_mean_longstretch1(tc_workspace *ws) {
    int64_t n = ws->n;
    const double *y = (const double *)ws->y_buf.ptr;
    const double *x = (const double *)ws->x_buf.ptr;

    int hay = 0;
    double max_d = 0.0;
    int64_t i = 0;
    while (i < n) {
        if (y[i] > 0.0) {
            int64_t ini = i;
            while (i + 1 < n && y[i + 1] > 0.0) {
                i++;
            }
            double d = x[i] - x[ini];
            if (!hay || d > max_d) {
                max_d = d;
                hay = 1;
            }
        }
        i++;
    }
    return hay ? max_d : 0.0;
}

/* 2. SB_BinaryStats_diff_longstretch0_T */
static double feat_diff_longstretch0(tc_workspace *ws) {
    int64_t n = ws->n;
    const double *y = (const double *)ws->y_buf.ptr;
    const double *x = (const double *)ws->x_buf.ptr;

    int hay = 0;
    double max_d = 0.0;
    int64_t i = 0;
    while (i < n - 1) {
        if (!((y[i + 1] - y[i]) > 0.0)) {
            int64_t ini = i;
            while (i + 1 < n - 1 && !((y[i + 2] - y[i + 1]) > 0.0)) {
                i++;
            }
            double d = x[i + 1] - x[ini];
            if (!hay || d > max_d) {
                max_d = d;
                hay = 1;
            }
        }
        i++;
    }
    return hay ? max_d : 0.0;
}

/* 3. FC_LocalSimple_mean3_stderr_T */
static double feat_fc_mean3_stderr(tc_workspace *ws, int *err) {
    double *r = NULL, *xr = NULL;
    int64_t nr = 0;
    int rc = tc_residuos_ventana(ws, 3.0, &r, &xr, &nr);
    if (rc != TC_ERR_OK) {
        *err = rc;
        return NAN;
    }
    if (nr < 2) {
        return NAN;
    }
    double suma = tc_suma_pares(r, nr);
    double media = suma / (double)nr;
    for (int64_t i = 0; i < nr; ++i) {
        double d = r[i] - media;
        r[i] = d * d;
    }
    double sq = tc_suma_pares(r, nr);
    return sqrt(sq / (double)(nr - 1));
}

/* 4. MD_hrv_classic_pnn40_T */
static double feat_pnn40(tc_workspace *ws) {
    int64_t n = ws->n;
    const double *y = (const double *)ws->y_buf.ptr;
    const double *x = (const double *)ws->x_buf.ptr;
    double dt_ref = ws->dt_ref;

    int64_t cnt = 0;
    for (int64_t i = 0; i < n - 1; ++i) {
        double dt_norm = (x[i + 1] - x[i]) / dt_ref;
        double r = fabs((y[i + 1] - y[i]) / dt_norm);
        if (r > 0.04) {
            cnt++;
        }
    }
    return (double)cnt / (double)(n - 1);
}

/* 5 & 6. DN_HistogramMode_5 / DN_HistogramMode_10 */
static double feat_histogram_mode(tc_workspace *ws, int k) {
    int64_t n = ws->n;
    const double *y = (const double *)ws->y_buf.ptr;

    double first_edge = y[0];
    double last_edge = y[0];
    for (int64_t i = 1; i < n; ++i) {
        if (y[i] < first_edge) first_edge = y[i];
        if (y[i] > last_edge) last_edge = y[i];
    }
    if (first_edge == last_edge) {
        first_edge -= 0.5;
        last_edge += 0.5;
    }
    double delta = last_edge - first_edge;
    double step = delta / (double)k;

    double bordes[11];
    bordes[0] = first_edge;
    for (int b = 1; b < k; ++b) {
        bordes[b] = (step == 0.0) ? (first_edge + ((double)b / (double)k) * delta)
                                  : (first_edge + (double)b * step);
    }
    bordes[k] = last_edge;

    int64_t conteos[10] = {0};
    for (int64_t i = 0; i < n; ++i) {
        double v = y[i];
        if (v < first_edge || v > last_edge) {
            continue;
        }
        double f_idx = ((v - first_edge) / delta) * (double)k;
        int64_t idx = (int64_t)f_idx;
        if (idx >= k) idx = k - 1;
        if (idx < 0) idx = 0;
        while (idx > 0 && v < bordes[idx]) {
            idx--;
        }
        while (idx < k - 1 && v >= bordes[idx + 1]) {
            idx++;
        }
        conteos[idx]++;
    }

    int64_t max_c = conteos[0];
    for (int b = 1; b < k; ++b) {
        if (conteos[b] > max_c) max_c = conteos[b];
    }
    double sum_centros = 0.0;
    int n_empates = 0;
    for (int b = 0; b < k; ++b) {
        if (conteos[b] == max_c) {
            sum_centros += 0.5 * (bordes[b] + bordes[b + 1]);
            n_empates++;
        }
    }
    return sum_centros / (double)n_empates;
}

/* 7. CO_trev_1_num_T */
static double feat_trev_1_num(tc_workspace *ws) {
    int64_t n = ws->n;
    const double *y = (const double *)ws->y_buf.ptr;
    const double *x = (const double *)ws->x_buf.ptr;
    double dt_ref = ws->dt_ref;

    double suma = 0.0;
    for (int64_t i = 0; i < n - 1; ++i) {
        double dt_norm = (x[i + 1] - x[i]) / dt_ref;
        double r = (y[i + 1] - y[i]) / dt_norm;
        suma += r * r * r;
    }
    return suma / (double)(n - 1);
}

/* 8. SB_MotifThree_quantile_hh_T */
static double feat_motifthree_hh(tc_workspace *ws, int *err) {
    int64_t n = ws->n;
    const double *y = (const double *)ws->y_buf.ptr;
    const double *x = (const double *)ws->x_buf.ptr;
    double tau = ws->dt_ref;

    int8_t *s = (int8_t *)tc_asegurar_buf(&ws->tmp_i1, n, sizeof(int8_t));
    double *w = (double *)tc_asegurar_buf(&ws->tmp_d1, n - 1, sizeof(double));
    if (s == NULL || w == NULL) {
        *err = TC_ERR_MEMORIA;
        return NAN;
    }

    int rc = tc_simbolos_cuantiles(y, n, s, &ws->tmp_d2);
    if (rc != TC_ERR_OK) {
        *err = rc;
        return NAN;
    }

    double sum_w = 0.0;
    for (int64_t i = 0; i < n - 1; ++i) {
        double dt = x[i + 1] - x[i];
        double denom = (dt < tau) ? tau : dt;
        double wi = 1.0 / denom;
        w[i] = wi;
        sum_w += wi;
    }

    double p[9] = {0.0};
    for (int64_t i = 0; i < n - 1; ++i) {
        int par = 3 * (int)s[i] + (int)s[i + 1];
        p[par] += w[i] / sum_w;
    }

    double ent = 0.0;
    for (int k = 0; k < 9; ++k) {
        if (p[k] > 0.0) {
            ent -= p[k] * log(p[k]);
        }
    }
    return ent;
}

/* 9. CO_f1ecac_T */
static double feat_f1ecac(tc_workspace *ws, int *err) {
    double theta = 1.0 / M_E;
    int64_t J = ws->J;
    int64_t largo = 64;
    int64_t revisado = 0;

    for (;;) {
        int64_t lim = (largo < J) ? largo : J;
        int rc = tc_sacf_primaria_hasta(ws, lim);
        if (rc != TC_ERR_OK) {
            *err = rc;
            return NAN;
        }
        const double *rho = (const double *)ws->sacf_rho.ptr;
        for (int64_t k = revisado; k < lim - 1; ++k) {
            if (rho[k + 1] < theta) {
                return acotar_en_n((double)k + (theta - rho[k]) / (rho[k + 1] - rho[k]), ws->n);
            }
        }
        revisado = lim - 1;
        if (lim >= J) {
            return acotar_en_n((double)J, ws->n);
        }
        largo = (largo > INT64_MAX / 2) ? J : (largo * 2);
    }
}

/* 10. CO_FirstMin_ac_T */
static double feat_firstmin_ac(tc_workspace *ws, int *err) {
    int64_t J = ws->J;
    int64_t largo = 64;
    int64_t revisado = 1;

    double umbral = SACF_PROMINENCIA * tc_irregularidad(ws, err);
    if (*err != TC_ERR_OK) {
        return NAN;
    }

    for (;;) {
        int64_t lim = (largo < J) ? largo : J;
        int rc = tc_sacf_primaria_hasta(ws, lim);
        if (rc != TC_ERR_OK) {
            *err = rc;
            return NAN;
        }
        const double *rho = (const double *)ws->sacf_rho.ptr;
        int completo = (lim >= J);
        int64_t j = revisado;
        for (; j < lim - 1; ++j) {
            if (rho[j] < rho[j - 1] && rho[j] < rho[j + 1]) {
                int decision = decidir_minimo(rho, lim, j, umbral, completo, 0);
                if (decision > 0) {
                    return acotar_en_n((double)j, ws->n);
                }
                if (decision < 0) {
                    break; /* hacen falta más lags para decidir este mínimo */
                }
            }
        }
        if (j > revisado) {
            revisado = j;
        }
        if (completo) {
            return acotar_en_n((double)J, ws->n);
        }
        largo = (largo > INT64_MAX / 2) ? J : (largo * 2);
    }
}

/* 11. IN_AutoMutualInfoStats_40_gaussian_fmmi_T */
static double feat_fmmi(tc_workspace *ws, int *err) {
    int64_t J = ws->J;
    int64_t j_max = (J + 1) / 2;
    if (j_max > 40) j_max = 40;

    double umbral = SACF_PROMINENCIA * tc_irregularidad(ws, err);
    if (*err != TC_ERR_OK) {
        return NAN;
    }

    int64_t lim = j_max + 1;
    if (lim > J) lim = J;
    int rc = tc_sacf_primaria_hasta(ws, lim);
    if (rc != TC_ERR_OK) {
        *err = rc;
        return NAN;
    }
    const double *rho = (const double *)ws->sacf_rho.ptr;

    /* |rho| en los lags 0 .. lim - 1 (lim <= 41): la prominencia se mide en |rho| */
    double abs_rho[41];
    for (int64_t j = 0; j < lim; ++j) {
        abs_rho[j] = fabs(rho[j]);
    }

    /* j = 2 .. lim - 2: r2[j] < r2[j-1] && r2[j] < r2[j+1] */
    for (int64_t j = 2; j < lim - 1; ++j) {
        double r_prev = rho[j - 1] * rho[j - 1];
        double r_curr = rho[j] * rho[j];
        double r_next = rho[j + 1] * rho[j + 1];
        if (r_curr < r_prev && r_curr < r_next) {
            if (decidir_minimo(abs_rho, lim, j, umbral, 1, 1) > 0) {
                return acotar_en_n((double)j, ws->n);
            }
        }
    }
    return acotar_en_n((double)j_max, ws->n);
}

/* 12. CO_HistogramAMI_even_2_5_T */
static double feat_histogram_ami_even_2_5(tc_workspace *ws, int *err) {
    int64_t n = ws->n;
    const double *y = (const double *)ws->y_buf.ptr;
    const double *x = (const double *)ws->x_buf.ptr;
    double dt_ref = ws->dt_ref;

    int64_t *nu = (int64_t *)tc_asegurar_buf(&ws->tmp_i1, n, sizeof(int64_t));
    double *w = (double *)tc_asegurar_buf(&ws->tmp_d1, n, sizeof(double));
    int8_t *beta = (int8_t *)tc_asegurar_buf(&ws->tmp_i2, n, sizeof(int8_t));
    if (nu == NULL || w == NULL || beta == NULL) {
        *err = TC_ERR_MEMORIA;
        return NAN;
    }

    int64_t n_pares = tc_pares_lag(x, n, 2.0 * dt_ref, dt_ref, nu, w);
    if (n_pares == 0) {
        return NAN;
    }

    double y_min = y[0], y_max = y[0];
    for (int64_t i = 1; i < n; ++i) {
        if (y[i] < y_min) y_min = y[i];
        if (y[i] > y_max) y_max = y[i];
    }
    const int n_bins = 5;
    double ancho = (y_max - y_min + 0.2) / (double)n_bins;
    double bordes[6];
    for (int b = 0; b <= n_bins; ++b) {
        bordes[b] = y_min - 0.1 + ancho * (double)b;
    }

    /* searchsorted(bordes, y[i], side="right") - 1, recorte a [0, 4] */
    for (int64_t i = 0; i < n; ++i) {
        double v = y[i];
        int b = 0;
        while (b <= n_bins && bordes[b] <= v) {
            b++;
        }
        int idx = b - 1;
        if (idx < 0) idx = 0;
        if (idx >= n_bins) idx = n_bins - 1;
        beta[i] = (int8_t)idx;
    }

    double p[5][5] = {{0.0}};
    double sum_w = 0.0;
    for (int64_t k = 0; k < n_pares; ++k) {
        int a = beta[k];
        int b = beta[nu[k]];
        p[a][b] += w[k];
        sum_w += w[k];
    }

    double pa[5] = {0.0};
    double pb[5] = {0.0};
    for (int a = 0; a < n_bins; ++a) {
        for (int b = 0; b < n_bins; ++b) {
            p[a][b] /= sum_w;
            pa[a] += p[a][b];
            pb[b] += p[a][b];
        }
    }

    double mi = 0.0;
    for (int a = 0; a < n_bins; ++a) {
        for (int b = 0; b < n_bins; ++b) {
            double q = p[a][b];
            if (q != 0.0) {
                mi += q * log(q / (pa[a] * pb[b]));
            }
        }
    }
    return mi;
}

/* 13. PD_PeriodicityWang_th0_01_T */
static double feat_periodicity_wang(tc_workspace *ws, int *err) {
    int64_t n = ws->n;
    const double *y = (const double *)ws->y_buf.ptr;
    const double *x = (const double *)ws->x_buf.ptr;
    double dt_ref = ws->dt_ref;
    int64_t J = ws->J;

    double umbral_prom = SACF_PROMINENCIA * tc_irregularidad(ws, err);
    if (*err != TC_ERR_OK) {
        return NAN;
    }

    double *u = (double *)tc_asegurar_buf(&ws->tmp_d1, n, sizeof(double));
    if (u == NULL) {
        *err = TC_ERR_MEMORIA;
        return NAN;
    }

    double t_kappa = x[n / 2 - 1];
    int rc = tc_qr_residuos_wang(x, y, n, t_kappa, u, &ws->tmp_d2);
    if (rc != TC_ERR_OK) {
        *err = rc;
        return NAN;
    }

    double sum_u2 = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        sum_u2 += u[i] * u[i];
    }
    if (sum_u2 <= 1e-12 * (double)n) {
        return 0.0;
    }

    int64_t K = (J + 2) / 3;
    int64_t limite = (K + 1 < J) ? (K + 1) : J;
    if (limite < 4) {
        return 0.0;
    }

    double *rho_u = (double *)tc_asegurar_buf(&ws->sacf2_rho, limite, sizeof(double));
    double *acf = (double *)tc_asegurar_buf(&ws->tmp_d2, limite, sizeof(double));
    if (rho_u == NULL || acf == NULL) {
        *err = TC_ERR_MEMORIA;
        return NAN;
    }

    double tol = 1e-6 * dt_ref;
    double subida_minima = umbral_prom * sum_u2 / (double)n;
    if (subida_minima < 0.01) {
        subida_minima = 0.01;
    }
    int64_t calc = 0;
    int64_t largo = 64;
    double ultimo_valle_val = 0.0;
    int tiene_valle = 0;
    int64_t revisado_pend = 1; /* índice acf[i] revisado para picos/valles (0-based, acf[i] = lag i+1) */

    /* Puntero descendente p_nj para n_j = searchsorted(x, x[n-1] - j*dt_ref + tol, side="right") */
    int64_t p_nj = n;

    for (;;) {
        int64_t lim = (largo < limite) ? largo : limite;
        rc = tc_sacf_serie_hasta(u, x, n, dt_ref, calc, lim, sum_u2, rho_u + calc, NULL,
                                 ws->cancel_flag);
        if (rc != TC_ERR_OK) {
            *err = rc;
            return NAN;
        }
        for (int64_t j = (calc < 1 ? 1 : calc); j < lim; ++j) {
            double umbral = x[n - 1] - (double)j * dt_ref + tol;
            while (p_nj > 0 && x[p_nj - 1] > umbral) {
                p_nj--;
            }
            acf[j - 1] = (sum_u2 / (double)p_nj) * rho_u[j];
        }
        calc = lim;

        int64_t n_acf = lim - 1;
        /* Picos/valles en índice p de acf: 1 <= p <= n_acf - 2 */
        for (int64_t p = revisado_pend; p < n_acf - 1; ++p) {
            double entra = acf[p] - acf[p - 1];
            double sale = acf[p + 1] - acf[p];
            if (entra < 0.0 && sale > 0.0) {
                ultimo_valle_val = acf[p];
                tiene_valle = 1;
            } else if (entra > 0.0 && sale < 0.0) {
                if (tiene_valle && (acf[p] - ultimo_valle_val >= subida_minima) && (acf[p] >= 0.0)) {
                    /* acf[p] es el lag p + 1: se devuelve el lag, como catch22 */
                    return acotar_en_n((double)(p + 1), n);
                }
            }
        }
        if (n_acf - 1 > revisado_pend) {
            revisado_pend = n_acf - 1;
        }
        if (lim >= limite) {
            return 0.0;
        }
        largo = (largo > INT64_MAX / 2) ? limite : (largo * 2);
    }
}

/* 14. FC_LocalSimple_mean1_tauresrat_T */
static double feat_fc_mean1_tauresrat(tc_workspace *ws, int *err) {
    double dt_ref = ws->dt_ref;

    double *e = NULL, *xe = NULL;
    int64_t ne = 0;
    int rc = tc_residuos_ventana(ws, 1.0, &e, &xe, &ne);
    if (rc != TC_ERR_OK) {
        *err = rc;
        return NAN;
    }
    if (ne < 2) {
        return NAN;
    }

    double sum_e = tc_suma_pares(e, ne);
    double mean_e = sum_e / (double)ne;
    double *sq_buf = (double *)tc_asegurar_buf(&ws->tmp_d4, ne, sizeof(double));
    if (sq_buf == NULL) {
        *err = TC_ERR_MEMORIA;
        return NAN;
    }
    for (int64_t i = 0; i < ne; ++i) {
        e[i] -= mean_e;
        sq_buf[i] = e[i] * e[i];
    }
    double sum_e2 = tc_suma_pares(sq_buf, ne);
    if (sum_e2 <= 1e-12 * (double)ne) {
        return NAN;
    }

    int64_t Je = tc_n_lags_sacf(xe, ne, dt_ref);
    if (Je <= 0) {
        *err = TC_ERR_RANGO_INVALIDO;
        return NAN;
    }

    double *rho_e = (double *)tc_asegurar_buf(&ws->sacf2_rho, Je < 64 ? Je : 64, sizeof(double));
    if (rho_e == NULL) {
        *err = TC_ERR_MEMORIA;
        return NAN;
    }

    double tau_e = (double)Je;
    int64_t calc = 0;
    int64_t largo = 64;
    int64_t rev = 1;
    int encontrado = 0;
    for (;;) {
        int64_t lim = (largo < Je) ? largo : Je;
        rho_e = (double *)tc_asegurar_buf(&ws->sacf2_rho, lim, sizeof(double));
        if (rho_e == NULL) {
            *err = TC_ERR_MEMORIA;
            return NAN;
        }
        rc = tc_sacf_serie_hasta(e, xe, ne, dt_ref, calc, lim, sum_e2, rho_e + calc, NULL,
                                 ws->cancel_flag);
        if (rc != TC_ERR_OK) {
            *err = rc;
            return NAN;
        }
        for (int64_t j = rev; j < lim; ++j) {
            if (rho_e[j] <= 0.0) {
                tau_e = (double)j;
                encontrado = 1;
                break;
            }
        }
        if (encontrado || lim >= Je) {
            break;
        }
        calc = lim;
        rev = lim;
        largo = (largo > INT64_MAX / 2) ? Je : (largo * 2);
    }

    double tau_y = tc_sacf_primaria_primer_cero(ws, err);
    if (*err != TC_ERR_OK) {
        return NAN;
    }
    return tau_e / tau_y;
}

/* 15. CO_Embed2_Dist_tau_d_expfit_meandiff_T */
static double feat_embed2_expfit(tc_workspace *ws, int *err) {
    int64_t n = ws->n;
    const double *y = (const double *)ws->y_buf.ptr;
    const double *x = (const double *)ws->x_buf.ptr;
    double dt_ref = ws->dt_ref;
    int64_t J = ws->J;

    double tau_d = tc_sacf_primaria_primer_cero(ws, err);
    if (*err != TC_ERR_OK) {
        return NAN;
    }
    int64_t tau = (int64_t)tau_d;
    if ((double)tau > (double)J / 10.0) {
        tau = J / 10;
    }

    int64_t nr = n - 1;
    if (nr < 2) {
        return NAN;
    }

    double *r = (double *)tc_asegurar_buf(&ws->tmp_d1, nr, sizeof(double));
    int64_t *nu = (int64_t *)tc_asegurar_buf(&ws->tmp_i1, nr, sizeof(int64_t));
    double *w = (double *)tc_asegurar_buf(&ws->tmp_d2, nr, sizeof(double));
    double *d = (double *)tc_asegurar_buf(&ws->tmp_d3, nr, sizeof(double));
    if (r == NULL || nu == NULL || w == NULL || d == NULL) {
        *err = TC_ERR_MEMORIA;
        return NAN;
    }

    for (int64_t i = 0; i < nr; ++i) {
        double dt_norm = (x[i + 1] - x[i]) / dt_ref;
        r[i] = (y[i + 1] - y[i]) / dt_norm;
    }

    int64_t M = tc_pares_lag(x, nr, (double)tau * dt_ref, dt_ref, nu, w);
    if (M < 2) {
        return NAN;
    }

    for (int64_t i = 0; i < M; ++i) {
        double ri = r[i];
        double rnu = r[nu[i]];
        d[i] = sqrt(ri * ri + rnu * rnu);
    }
    double mean_d = tc_suma_pares(d, M) / (double)M;
    double *sq_d = (double *)tc_asegurar_buf(&ws->tmp_d4, M, sizeof(double));
    if (sq_d == NULL) {
        *err = TC_ERR_MEMORIA;
        return NAN;
    }
    for (int64_t i = 0; i < M; ++i) {
        double diff = d[i] - mean_d;
        sq_d[i] = diff * diff;
    }
    double sq = tc_suma_pares(sq_d, M);
    double sd = sqrt(sq / (double)(M - 1));
    if (sd < 0.001) {
        return 0.0;
    }

    double d_min = d[0], d_max = d[0];
    for (int64_t i = 1; i < M; ++i) {
        if (d[i] < d_min) d_min = d[i];
        if (d[i] > d_max) d_max = d[i];
    }

    double denom = 3.5 * sd * pow((double)M, -1.0 / 3.0);
    double n_bins_d = ceil((d_max - d_min) / denom);
    if (!isfinite(n_bins_d) || n_bins_d < 1.0 || n_bins_d > (double)INT64_MAX) {
        *err = TC_ERR_CONVERSION_ENTERO;
        return NAN;
    }
    int64_t n_bins = (int64_t)n_bins_d;

    double *p = (double *)tc_asegurar_buf(&ws->tmp_d4, n_bins, sizeof(double));
    if (p == NULL) {
        *err = TC_ERR_MEMORIA;
        return NAN;
    }
    memset(p, 0, (size_t)n_bins * sizeof(double));

    double ancho = (d_max - d_min) / (double)n_bins;
    double sum_w = 0.0;
    double sum_wd = 0.0;
    for (int64_t i = 0; i < M; ++i) {
        double frac = (d[i] - d_min) / ancho;
        int64_t b = isfinite(frac) ? (int64_t)frac : 0;
        if (b < 0) b = 0;
        if (b >= n_bins) b = n_bins - 1;
        p[b] += w[i];
        sum_w += w[i];
        sum_wd += w[i] * d[i];
    }

    double media = sum_wd / sum_w;
    double abs_diff_sum = 0.0;
    for (int64_t b = 0; b < n_bins; ++b) {
        double pb = p[b] / sum_w;
        double centro = d_min + ancho * ((double)b + 0.5);
        double expon = exp(-centro / media) / media;
        abs_diff_sum += fabs(pb - expon);
    }
    return abs_diff_sum / (double)n_bins;
}

/* 16 & 17. DN_OutlierInclude_{p,n}_001_mdrmd_T (barrido O(N log N) con Fenwick) */
static double feat_outlier_include(tc_workspace *ws, double signo, int *err) {
    int64_t n = ws->n;
    const double *y = (const double *)ws->y_buf.ptr;
    const double *x = (const double *)ws->x_buf.ptr;
    const double delta = 0.01;

    double *ys = (double *)tc_asegurar_buf(&ws->tmp_d1, n, sizeof(double));
    int64_t *idx = (int64_t *)tc_asegurar_buf(&ws->tmp_i1, n, sizeof(int64_t));
    int64_t *bit = (int64_t *)tc_asegurar_buf(&ws->tmp_i2, n + 1, sizeof(int64_t));
    if (ys == NULL || idx == NULL || bit == NULL) {
        *err = TC_ERR_MEMORIA;
        return NAN;
    }

    double maximo = -INFINITY;
    for (int64_t i = 0; i < n; ++i) {
        double v = signo * y[i];
        ys[i] = v;
        if (v > maximo) maximo = v;
    }
    if (maximo < delta) {
        return 0.0;
    }

    double nu_d = maximo / delta + 1.0;
    if (!isfinite(nu_d) || nu_d < 1.0 || nu_d > (double)INT64_MAX) {
        *err = TC_ERR_CONVERSION_ENTERO;
        return NAN;
    }
    int64_t n_umbrales = (int64_t)nu_d;
    /* Por redondeo, maximo / delta + 1 puede agregar un umbral mayor que el
     * máximo (sin eventos): se descarta antes de contar, como la referencia. */
    while (n_umbrales > 1 && (double)(n_umbrales - 1) * delta > maximo) {
        n_umbrales--;
    }

    int rc = tc_ordenar_indices_por_valor_asc(ys, idx, n, &ws->tmp_i3);
    if (rc != TC_ERR_OK) {
        *err = rc;
        return NAN;
    }

    int64_t *n_ev = (int64_t *)tc_asegurar_buf(&ws->tmp_i3, n_umbrales, sizeof(int64_t));
    double *g = (double *)tc_asegurar_buf(&ws->tmp_d2, n_umbrales, sizeof(double));
    if (n_ev == NULL || g == NULL) {
        *err = TC_ERR_MEMORIA;
        return NAN;
    }

    /* n_eventos[r] = #{ys >= r * delta} usando puntero creciente sobre idx ordenado */
    int64_t pos = 0;
    int64_t corte_1 = n_umbrales - 1;
    int tiene_c1 = 0;
    int64_t corte_2 = 0;
    int64_t n_sobre_media = 0;

    for (int64_t r = 0; r < n_umbrales; ++r) {
        double theta = (double)r * delta;
        while (pos < n && ys[idx[pos]] < theta) {
            pos++;
        }
        int64_t cnt = n - pos;
        n_ev[r] = cnt;
        if (r == 0) {
            n_sobre_media = cnt;
        }
        if (!tiene_c1 && cnt < 2) {
            corte_1 = r;
            tiene_c1 = 1;
        }
        if (100.0 * (double)(cnt - 1) / (double)n_sobre_media > 2.0) {
            corte_2 = r;
        }
    }

    int64_t n_filas = (corte_1 < corte_2 ? corte_1 : corte_2) + 1;

    /* Barrido descendente de umbrales con árbol de Fenwick sobre posiciones 1..n */
    memset(bit, 0, (size_t)(n + 1) * sizeof(int64_t));
    int64_t ptr = n - 1;
    double t_c = 0.5 * (x[0] + x[n - 1]);
    double half_T = 0.5 * (x[n - 1] - x[0]);

    for (int64_t r = n_filas - 1; r >= 0; --r) {
        double theta = (double)r * delta;
        while (ptr >= 0 && ys[idx[ptr]] >= theta) {
            tc_fenwick_add(bit, n, idx[ptr] + 1, 1);
            ptr--;
        }
        int64_t cnt = n_ev[r];
        int64_t i_bajo = 0;
        int64_t i_alto = 0;
        if (cnt >= 1) {
            int64_t rango_bajo = (cnt - 1) / 2 + 1;
            int64_t rango_alto = cnt / 2 + 1;
            i_bajo = tc_fenwick_kth(bit, n, rango_bajo) - 1;
            i_alto = tc_fenwick_kth(bit, n, rango_alto) - 1;
        }
        double med_t = 0.5 * (x[i_bajo] + x[i_alto]);
        g[r] = (med_t - t_c) / half_T;
    }

    return tc_mediana_in_place(g, n_filas);
}

/* 18. SB_TransitionMatrix_3ac_sumdiagcov_T */
static double feat_transition_matrix(tc_workspace *ws, int *err) {
    int64_t n = ws->n;
    const double *y = (const double *)ws->y_buf.ptr;
    const double *x = (const double *)ws->x_buf.ptr;
    double dt_ref = ws->dt_ref;

    double tau = tc_sacf_primaria_primer_cero(ws, err);
    if (*err != TC_ERR_OK) {
        return NAN;
    }
    double paso = tau * dt_ref;
    double mf = floor((x[n - 1] - x[0]) / paso + 1e-6) + 1.0;
    if (!isfinite(mf) || mf < 1.0 || mf > (double)INT64_MAX) {
        *err = TC_ERR_CONVERSION_ENTERO;
        return NAN;
    }
    int64_t M = (int64_t)mf;

    double *y_diez = (double *)tc_asegurar_buf(&ws->tmp_d1, M, sizeof(double));
    int8_t *resuelto = (int8_t *)tc_asegurar_buf(&ws->tmp_i1, M, sizeof(int8_t));
    int8_t *s = (int8_t *)tc_asegurar_buf(&ws->tmp_i2, M, sizeof(int8_t));
    if (y_diez == NULL || resuelto == NULL || s == NULL) {
        *err = TC_ERR_MEMORIA;
        return NAN;
    }

    int64_t p = 0;
    double half_paso = 0.5 * paso;
    double x0 = x[0];
    for (int64_t m = 0; m < M; ++m) {
        double um = x0 + (double)m * paso;
        while (p < n && x[p] < um) {
            p++;
        }
        int64_t der = (p < n) ? p : (n - 1);
        int64_t izq = (der > 0) ? (der - 1) : 0;
        double d_izq = fabs(um - x[izq]);
        double d_der = fabs(um - x[der]);
        int64_t sel;
        double d_sel;
        if (d_izq < d_der) {
            sel = izq;
            d_sel = d_izq;
        } else {
            sel = der;
            d_sel = d_der;
        }
        y_diez[m] = y[sel];
        resuelto[m] = (d_sel <= half_paso) ? 1 : 0;
    }

    int rc = tc_simbolos_cuantiles(y_diez, M, s, &ws->tmp_d2);
    if (rc != TC_ERR_OK) {
        *err = rc;
        return NAN;
    }

    int64_t cnt_mat[3][3] = {{0}};
    int64_t n_validos = 0;
    for (int64_t m = 0; m < M - 1; ++m) {
        if (resuelto[m] && resuelto[m + 1]) {
            cnt_mat[s[m]][s[m + 1]]++;
            n_validos++;
        }
    }
    if (n_validos == 0) {
        return NAN;
    }

    double sum_var = 0.0;
    for (int b = 0; b < 3; ++b) {
        double c0 = (double)cnt_mat[0][b] / (double)n_validos;
        double c1 = (double)cnt_mat[1][b] / (double)n_validos;
        double c2 = (double)cnt_mat[2][b] / (double)n_validos;
        double mean_col = (c0 + c1 + c2) / 3.0;
        double d0 = c0 - mean_col;
        double d1 = c1 - mean_col;
        double d2 = c2 - mean_col;
        sum_var += (d0 * d0 + d1 * d1 + d2 * d2) / 2.0; /* ddof = 1 sobre 3 filas */
    }
    return sum_var;
}

double tc_calcular_feature(tc_workspace *ws, int feature_id, int *err_code) {
    *err_code = TC_ERR_OK;
    switch (feature_id) {
    case TC_FEAT_SB_MEAN_LONGSTRETCH1:
        return feat_mean_longstretch1(ws);
    case TC_FEAT_SB_DIFF_LONGSTRETCH0:
        return feat_diff_longstretch0(ws);
    case TC_FEAT_FC_MEAN3_STDERR:
        return feat_fc_mean3_stderr(ws, err_code);
    case TC_FEAT_MD_PNN40:
        return feat_pnn40(ws);
    case TC_FEAT_DN_HIST_MODE_5:
        return feat_histogram_mode(ws, 5);
    case TC_FEAT_DN_HIST_MODE_10:
        return feat_histogram_mode(ws, 10);
    case TC_FEAT_CO_TREV_1_NUM:
        return feat_trev_1_num(ws);
    case TC_FEAT_SB_MOTIFTHREE_HH:
        return feat_motifthree_hh(ws, err_code);
    case TC_FEAT_CO_F1ECAC:
        return feat_f1ecac(ws, err_code);
    case TC_FEAT_CO_FIRSTMIN_AC:
        return feat_firstmin_ac(ws, err_code);
    case TC_FEAT_IN_FMMI:
        return feat_fmmi(ws, err_code);
    case TC_FEAT_CO_HIST_AMI_2_5:
        return feat_histogram_ami_even_2_5(ws, err_code);
    case TC_FEAT_PD_PERIODICITY_WANG:
        return feat_periodicity_wang(ws, err_code);
    case TC_FEAT_FC_MEAN1_TAURESRAT:
        return feat_fc_mean1_tauresrat(ws, err_code);
    case TC_FEAT_CO_EMBED2_EXPFIT:
        return feat_embed2_expfit(ws, err_code);
    case TC_FEAT_DN_OUTLIER_P:
        return feat_outlier_include(ws, +1.0, err_code);
    case TC_FEAT_DN_OUTLIER_N:
        return feat_outlier_include(ws, -1.0, err_code);
    case TC_FEAT_SB_TRANSITION_MATRIX:
        return feat_transition_matrix(ws, err_code);
    case TC_FEAT_SC_FLUCT_DFA:
        return tc_feature_fluct_dfa(ws, err_code);
    case TC_FEAT_SC_FLUCT_RSRANGE:
        return tc_feature_fluct_rsrange(ws, err_code);
    case TC_FEAT_SP_AREA_5_1:
        return tc_feature_sp_area_5_1(ws, err_code);
    case TC_FEAT_SP_CENTROID:
        return tc_feature_sp_centroid(ws, err_code);
    default:
        return NAN;
    }
}
