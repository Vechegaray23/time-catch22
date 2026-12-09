#include "tcatch_interno.h"

/* Valor centinela NaT de numpy datetime64/timedelta64 y pandas Asi8 */
#define TC_I64_NAT INT64_MIN

static double x_en_k_sin_offset(const tc_serie_entrada *ent, int64_t k, int64_t min_i64) {
    if (!ent->es_i64) {
        return ent->x_f64[k];
    }
    int64_t v = ent->x_i64[k];
    if (v == TC_I64_NAT) {
        return NAN;
    }
    /* Resta sin desbordamiento con signo antes de pasar a double */
    uint64_t diff = (uint64_t)v - (uint64_t)min_i64;
    return (double)diff;
}

static int64_t buscar_min_i64_valido(const tc_serie_entrada *ent) {
    int64_t min_v = INT64_MAX;
    int hay = 0;
    for (int64_t i = 0; i < ent->n; ++i) {
        int64_t v = ent->x_i64[i];
        if (v != TC_I64_NAT && (!hay || v < min_v)) {
            min_v = v;
            hay = 1;
        }
    }
    return hay ? min_v : 0;
}

/* Estimación O(1) del costo computacional para ordenar las series de mayor a menor */
double tc_estimar_costo_serie(const tc_serie_entrada *ent, int usa_grilla) {
    if (ent->pre_invalida || ent->n < MIN_OBSERVACIONES) {
        return (double)(ent->n > 0 ? ent->n : 0);
    }

    int64_t n = ent->n;
    double n_d = (double)n;
    if (!usa_grilla) {
        return n_d * (1.0 + log2(n_d + 1.0));
    }

    int64_t min_i64 = ent->es_i64 ? buscar_min_i64_valido(ent) : 0;
    const int MAX_MUESTRAS = 64;
    double dts[64];
    int n_dts = 0;
    double xmin = 0.0, xmax = 0.0;
    int hay_x = 0;

    int64_t paso = (n - 1) / MAX_MUESTRAS;
    if (paso < 1) paso = 1;

    for (int64_t i = 0; i < n; i += paso) {
        double xi = x_en_k_sin_offset(ent, i, min_i64);
        if (!isfinite(xi)) continue;
        if (!hay_x) {
            xmin = xi;
            xmax = xi;
            hay_x = 1;
        } else {
            if (xi < xmin) xmin = xi;
            if (xi > xmax) xmax = xi;
        }
        if (i + 1 < n && n_dts < MAX_MUESTRAS) {
            double xnext = x_en_k_sin_offset(ent, i + 1, min_i64);
            if (isfinite(xnext)) {
                double d = fabs(xnext - xi);
                if (d > 0.0) {
                    dts[n_dts++] = d;
                }
            }
        }
    }
    /* Asegura incluir el último punto para capturar mejor el span */
    double xlast = x_en_k_sin_offset(ent, n - 1, min_i64);
    if (isfinite(xlast)) {
        if (!hay_x) {
            xmin = xlast; xmax = xlast; hay_x = 1;
        } else {
            if (xlast < xmin) xmin = xlast;
            if (xlast > xmax) xmax = xlast;
        }
    }

    if (!hay_x || n_dts == 0 || xmax <= xmin) {
        return n_d * (1.0 + log2(n_d + 1.0));
    }

    double dt_med = tc_mediana_in_place(dts, n_dts);
    if (!isfinite(dt_med) || dt_med <= 0.0) {
        return n_d * (1.0 + log2(n_d + 1.0));
    }

    double j_est = (xmax - xmin) / dt_med + 1.0;
    if (!isfinite(j_est) || j_est / n_d > (double)JN_MAXIMO * 1.2) {
        return n_d * (1.0 + log2(n_d + 1.0));
    }
    return n_d * (1.0 + j_est);
}

int tc_preprocesar_serie(tc_workspace *ws, const tc_serie_entrada *ent,
                         double tol_duplicados, tc_reporte_serie *rep, int *err_code) {
    *err_code = TC_ERR_OK;
    tc_ws_reset_serie(ws);

    rep->n_entrada = ent->n;
    rep->n_no_finitos = 0;
    rep->n_duplicados_exactos = 0;
    rep->n_casi_duplicados = 0;
    rep->n_final = 0;
    rep->J_N = NAN;
    rep->estado = TC_SERIE_OK;

    int64_t n_in = ent->n;
    if (n_in == 0) {
        rep->estado = TC_SERIE_MENOS_FINITAS;
        return 0;
    }

    double *y_work = (double *)tc_asegurar_buf(&ws->y_buf, n_in, sizeof(double));
    double *x_work = (double *)tc_asegurar_buf(&ws->x_buf, n_in, sizeof(double));
    if (y_work == NULL || x_work == NULL) {
        *err_code = TC_ERR_MEMORIA;
        return 0;
    }

    int64_t min_i64 = ent->es_i64 ? buscar_min_i64_valido(ent) : 0;

    /* 1. Filtrado de pares no finitos */
    int64_t n_fin = 0;
    for (int64_t i = 0; i < n_in; ++i) {
        double yi = ent->y[i];
        double xi = x_en_k_sin_offset(ent, i, min_i64);
        if (isfinite(yi) && isfinite(xi)) {
            y_work[n_fin] = yi;
            x_work[n_fin] = xi;
            n_fin++;
        }
    }
    rep->n_no_finitos = n_in - n_fin;

    if (n_fin < MIN_OBSERVACIONES) {
        rep->estado = TC_SERIE_MENOS_FINITAS;
        return 0;
    }

    /* 2. Ordenamiento estable por tiempo y fusión de duplicados en cadena */
    int rc = tc_ordenar_estable_xy(x_work, y_work, n_fin, &ws->tmp_d1, &ws->tmp_d2);
    if (rc != TC_ERR_OK) {
        *err_code = rc;
        return 0;
    }

    double *dt_buf = (double *)tc_asegurar_buf(&ws->tmp_d1, n_fin, sizeof(double));
    double *pos_buf = (double *)tc_asegurar_buf(&ws->tmp_d2, n_fin, sizeof(double));
    if (dt_buf == NULL || pos_buf == NULL) {
        *err_code = TC_ERR_MEMORIA;
        return 0;
    }

    int64_t n_exactos = 0;
    int64_t n_pos = 0;
    for (int64_t i = 0; i < n_fin - 1; ++i) {
        double d = x_work[i + 1] - x_work[i];
        dt_buf[i] = d;
        if (d == 0.0) {
            n_exactos++;
        } else if (d > 0.0) {
            pos_buf[n_pos++] = d;
        }
    }

    double tol = 0.0;
    if (n_pos > 0) {
        double med_pos = tc_mediana_in_place(pos_buf, n_pos);
        tol = tol_duplicados * med_pos;
    }

    int64_t n_grupos = 0;
    int64_t g_ini = 0;
    double x_base = x_work[0];
    double sum_disp = 0.0;
    double sum_y = y_work[0];
    int64_t cnt = 1;

    for (int64_t i = 1; i < n_fin; ++i) {
        if (dt_buf[i - 1] > tol) {
            x_work[n_grupos] = x_base + sum_disp / (double)cnt;
            y_work[n_grupos] = sum_y / (double)cnt;
            n_grupos++;

            g_ini = i;
            x_base = x_work[g_ini];
            sum_disp = 0.0;
            sum_y = y_work[i];
            cnt = 1;
        } else {
            sum_disp += (x_work[i] - x_base);
            sum_y += y_work[i];
            cnt++;
        }
    }
    x_work[n_grupos] = x_base + sum_disp / (double)cnt;
    y_work[n_grupos] = sum_y / (double)cnt;
    n_grupos++;

    rep->n_duplicados_exactos = n_exactos;
    rep->n_casi_duplicados = n_fin - n_grupos - n_exactos;
    rep->n_final = n_grupos;

    if (n_grupos < MIN_OBSERVACIONES) {
        rep->estado = TC_SERIE_MENOS_DISTINTOS;
        return 0;
    }

    /* 3. Serie constante: se detecta antes de normalizar (y.max() == y.min()).
     *    Con valores no representables en binario (p. ej. 0.1) la media puede
     *    diferir de y[0] en 1 ULP y la desviación quedar en ~1e-17 en lugar de 0. */
    double y_max = y_work[0];
    double y_min = y_work[0];
    for (int64_t i = 1; i < n_grupos; ++i) {
        if (y_work[i] > y_max) y_max = y_work[i];
        if (y_work[i] < y_min) y_min = y_work[i];
    }
    if (y_max == y_min) {
        rep->estado = TC_SERIE_CONSTANTE;
        return 0;
    }

    /* 4. Normalización: z-score (ddof=1) en y, min-max en x */
    double y_sum = tc_suma_pares(y_work, n_grupos);
    double y_mean = y_sum / (double)n_grupos;

    double *sq_buf = dt_buf; /* Reutiliza buffer ya asignado de tamaño >= n_grupos */
    for (int64_t i = 0; i < n_grupos; ++i) {
        double d = y_work[i] - y_mean;
        sq_buf[i] = d * d;
    }
    double sq_sum = tc_suma_pares(sq_buf, n_grupos);
    double y_std = sqrt(sq_sum / (double)(n_grupos - 1));

    /* Valores tan grandes que la media o la desviación se desbordan */
    if (!isfinite(y_mean) || !isfinite(y_std)) {
        rep->estado = TC_SERIE_FUERA_RANGO;
        return 0;
    }

    double x_min = x_work[0];
    double x_max = x_work[n_grupos - 1];
    double x_span = x_max - x_min;

    for (int64_t i = 0; i < n_grupos; ++i) {
        double yn = (y_work[i] - y_mean) / y_std;
        if (!isfinite(yn)) {
            rep->estado = TC_SERIE_CONSTANTE;
            return 0;
        }
        y_work[i] = yn;
        x_work[i] = (x_work[i] - x_min) / x_span;
    }

    ws->n = n_grupos;
    for (int64_t i = 0; i < n_grupos; ++i) {
        sq_buf[i] = y_work[i] * y_work[i];
    }
    ws->sum_y2 = tc_suma_pares(sq_buf, n_grupos);

    /* 5. Cálculo de dt_ref y J / N tras normalizar x */
    int err_dt = TC_ERR_OK;
    double dt_ref = tc_dt_ref(x_work, n_grupos, &ws->tmp_d1, &err_dt);
    if (err_dt != TC_ERR_OK) {
        *err_code = err_dt;
        return 0;
    }

    /* Grilla degenerada: la normalización de x colapsó los intervalos */
    if (!isfinite(dt_ref) || dt_ref <= 0.0) {
        rep->estado = TC_SERIE_GRILLA_DEGENERADA;
        return 0;
    }
    double span_norm = x_work[n_grupos - 1] - x_work[0];
    double j_piso = floor(span_norm / dt_ref + 1e-6);
    if (!isfinite(j_piso)) {
        rep->estado = TC_SERIE_GRILLA_DEGENERADA;
        return 0;
    }
    ws->dt_ref = dt_ref;

    double j_f = j_piso + 1.0;
    rep->J_N = j_f / (double)n_grupos;
    if (j_f > (double)INT64_MAX) {
        /* J finito pero fuera de int64: la referencia lo acepta (int de Python)
         * y, como J/N > JN_MAXIMO, omite los features de grilla, que son los
         * únicos que usan ws->J. */
        if (!(rep->J_N > (double)JN_MAXIMO)) {
            *err_code = TC_ERR_RANGO_INVALIDO;
            return 0;
        }
        ws->J = INT64_MAX;
        rep->estado = TC_SERIE_OMITIR_GRILLA;
        return 1;
    }

    ws->J = (int64_t)j_f;

    if (rep->J_N > (double)JN_MAXIMO) {
        rep->estado = TC_SERIE_OMITIR_GRILLA;
    } else if (rep->J_N > (double)JN_AVISO) {
        rep->estado = TC_SERIE_AVISO_JN;
    } else {
        rep->estado = TC_SERIE_OK;
    }

    return 1;
}
