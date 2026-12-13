#include "tcatch_interno.h"

double tc_dt_ref(const double *x, int64_t n, tc_buf *scratch, int *err) {
    if (n < 2) {
        return NAN;
    }
    double *dt = (double *)tc_asegurar_buf(scratch, n - 1, sizeof(double));
    if (dt == NULL) {
        *err = TC_ERR_MEMORIA;
        return NAN;
    }
    for (int64_t i = 0; i < n - 1; ++i) {
        dt[i] = x[i + 1] - x[i];
    }
    return tc_mediana_in_place(dt, n - 1);
}

int64_t tc_n_lags_sacf(const double *x, int64_t n, double dt_ref) {
    if (n < 2 || !isfinite(dt_ref) || dt_ref <= 0.0) {
        return 0;
    }
    double jf = floor((x[n - 1] - x[0]) / dt_ref + 1e-6) + 1.0;
    if (!isfinite(jf) || jf < 0.0 || jf > (double)INT64_MAX) {
        return -1;
    }
    return (int64_t)jf;
}

/* S-ACF de los lags j_ini .. j_fin - 1, dividida por el peso medio w̄_j de los
 * pares válidos de cada lag (corrección de la versión 0.2.0; ver la referencia,
 * _sacf_lags). Si out_wbar no es NULL, guarda también w̄_j. */
int tc_sacf_serie_hasta(const double *y, const double *x, int64_t n, double dt_ref,
                        int64_t j_ini, int64_t j_fin, double sum_y2, double *out_rho,
                        double *out_wbar, const volatile int *cancel_flag) {
    if (n <= 0 || j_fin <= j_ini) {
        return TC_ERR_OK;
    }
    double tol = 1e-6 * dt_ref;
    double x_max_tol = x[n - 1] + tol;

    for (int64_t j = j_ini; j < j_fin; ++j) {
        if (cancel_flag != NULL && ((j - j_ini) & 15) == 0 && *cancel_flag) {
            return TC_ERR_CANCELADO;
        }
        double k = (double)j * dt_ref;
        double acc = 0.0;
        double suma_w = 0.0;
        int64_t n_pares = 0;
        int64_t p = 0;

        for (int64_t i = 0; i < n; ++i) {
            double bus = x[i] + k;
            if (bus > x_max_tol) {
                break;
            }
            while (p < n && x[p] < bus) {
                p++;
            }
            int64_t der = (p < n) ? p : (n - 1);
            int64_t izq = (der > 0) ? (der - 1) : 0;
            double d_izq = fabs(bus - x[izq]);
            double d_der = fabs(bus - x[der]);
            int64_t sel;
            double d_sel;
            if (d_izq < d_der) {
                sel = izq;
                d_sel = d_izq;
            } else {
                sel = der;
                d_sel = d_der;
            }
            double w = 1.0 / (1.0 + d_sel / dt_ref);
            acc += y[i] * y[sel] * w;
            suma_w += w;
            n_pares++;
        }
        /* Todo lag j < J tiene al menos un par válido (i = 0), así que w̄ > 0 */
        double w_bar = (n_pares > 0) ? suma_w / (double)n_pares : 1.0;
        out_rho[j - j_ini] = (acc / sum_y2) / w_bar;
        if (out_wbar != NULL) {
            out_wbar[j - j_ini] = w_bar;
        }
    }
    return TC_ERR_OK;
}

int tc_sacf_primaria_hasta(tc_workspace *ws, int64_t j_fin) {
    if (j_fin > ws->J) {
        j_fin = ws->J;
    }
    if (j_fin <= ws->sacf_calc) {
        return TC_ERR_OK;
    }
    double *rho = (double *)tc_asegurar_buf(&ws->sacf_rho, j_fin, sizeof(double));
    double *wbar = (double *)tc_asegurar_buf(&ws->sacf_wbar, j_fin, sizeof(double));
    if (rho == NULL || wbar == NULL) {
        return TC_ERR_MEMORIA;
    }
    const double *y = (const double *)ws->y_buf.ptr;
    const double *x = (const double *)ws->x_buf.ptr;
    int rc = tc_sacf_serie_hasta(y, x, ws->n, ws->dt_ref, ws->sacf_calc, j_fin,
                                 ws->sum_y2, rho + ws->sacf_calc, wbar + ws->sacf_calc,
                                 ws->cancel_flag);
    if (rc != TC_ERR_OK) {
        return rc;
    }
    ws->sacf_calc = j_fin;
    return TC_ERR_OK;
}

/* Irregularidad de la serie: mediana de 1 - w̄_j en los lags
 * 1 .. SACF_LAGS_IRREGULARIDAD (los que existan). Es 0 con muestreo regular:
 * los valores menores que 1e-9 son redondeo y se llevan a 0. */
double tc_irregularidad(tc_workspace *ws, int *err) {
    if (ws->irregularidad_cache >= 0.0) {
        return ws->irregularidad_cache;
    }
    int64_t lim = (int64_t)SACF_LAGS_IRREGULARIDAD + 1;
    if (lim > ws->J) {
        lim = ws->J;
    }
    int rc = tc_sacf_primaria_hasta(ws, lim);
    if (rc != TC_ERR_OK) {
        *err = rc;
        return NAN;
    }
    double irregularidad = 0.0;
    int64_t m = lim - 1;
    if (m > 0) {
        const double *wbar = (const double *)ws->sacf_wbar.ptr;
        double *d = (double *)tc_asegurar_buf(&ws->tmp_d5, m, sizeof(double));
        if (d == NULL) {
            *err = TC_ERR_MEMORIA;
            return NAN;
        }
        for (int64_t j = 1; j <= m; ++j) {
            d[j - 1] = 1.0 - wbar[j];
        }
        irregularidad = tc_mediana_in_place(d, m);
        if (irregularidad < 1e-9) {
            irregularidad = 0.0;
        }
    }
    ws->irregularidad_cache = irregularidad;
    return irregularidad;
}

double tc_sacf_primaria_primer_cero(tc_workspace *ws, int *err) {
    if (ws->primer_cero_cache >= 0.0) {
        return ws->primer_cero_cache;
    }
    int64_t J = ws->J;
    int64_t largo = 64;
    int64_t revisado_hasta = 1; /* rho[0] no se revisa */

    for (;;) {
        int64_t lim = largo < J ? largo : J;
        int rc = tc_sacf_primaria_hasta(ws, lim);
        if (rc != TC_ERR_OK) {
            *err = rc;
            return NAN;
        }
        const double *rho = (const double *)ws->sacf_rho.ptr;
        for (int64_t j = revisado_hasta; j < lim; ++j) {
            if (rho[j] <= 0.0) {
                ws->primer_cero_cache = (double)j;
                return ws->primer_cero_cache;
            }
        }
        revisado_hasta = lim;
        if (lim >= J) {
            ws->primer_cero_cache = (double)J;
            return ws->primer_cero_cache;
        }
        if (largo > INT64_MAX / 2) {
            largo = J;
        } else {
            largo *= 2;
        }
    }
}

int64_t tc_pares_lag(const double *x, int64_t n, double k, double dt_ref,
                     int64_t *out_nu, double *out_w) {
    double tol = 1e-6 * dt_ref;
    double x_max_tol = x[n - 1] + tol;
    int64_t p = 0;
    int64_t cnt = 0;

    for (int64_t i = 0; i < n; ++i) {
        double bus = x[i] + k;
        if (bus > x_max_tol) {
            break;
        }
        while (p < n && x[p] < bus) {
            p++;
        }
        int64_t der = (p < n) ? p : (n - 1);
        int64_t izq = (der > 0) ? (der - 1) : 0;
        double d_izq = fabs(bus - x[izq]);
        double d_der = fabs(bus - x[der]);
        int64_t sel;
        double d_sel;
        if (d_izq < d_der) {
            sel = izq;
            d_sel = d_izq;
        } else {
            sel = der;
            d_sel = d_der;
        }
        out_nu[cnt] = sel;
        out_w[cnt] = 1.0 / (1.0 + d_sel / dt_ref);
        cnt++;
    }
    return cnt;
}

int tc_residuos_ventana(tc_workspace *ws, double n_espaciados,
                        double **out_r, double **out_xr, int64_t *out_nr) {
    int64_t n = ws->n;
    const double *y = (const double *)ws->y_buf.ptr;
    const double *x = (const double *)ws->x_buf.ptr;

    double *acum = (double *)tc_asegurar_buf(&ws->tmp_d1, n + 1, sizeof(double));
    double *r = (double *)tc_asegurar_buf(&ws->tmp_d2, n, sizeof(double));
    double *xr = (double *)tc_asegurar_buf(&ws->tmp_d3, n, sizeof(double));
    if (acum == NULL || r == NULL || xr == NULL) {
        return TC_ERR_MEMORIA;
    }

    acum[0] = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        acum[i + 1] = acum[i] + y[i];
    }

    double W = n_espaciados * ws->dt_ref;
    double tol = 1e-9 * W;
    double x0_tol = x[0] - tol;

    int64_t lo = 0;
    int64_t hi = 0;
    int64_t cnt = 0;

    for (int64_t i = 0; i < n; ++i) {
        double x_left = x[i] - W - tol;
        while (lo < n && x[lo] < x_left) {
            lo++;
        }
        while (hi < n && x[hi] < x[i]) {
            hi++;
        }
        int64_t n_vent = hi - lo;
        if ((x[i] - W >= x0_tol) && (n_vent > 0)) {
            double media_v = (acum[hi] - acum[lo]) / (double)n_vent;
            r[cnt] = y[i] - media_v;
            xr[cnt] = x[i];
            cnt++;
        }
    }

    *out_r = r;
    *out_xr = xr;
    *out_nr = cnt;
    return TC_ERR_OK;
}
