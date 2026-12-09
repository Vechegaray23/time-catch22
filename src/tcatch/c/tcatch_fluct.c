#include "tcatch_interno.h"

/* Calcula las escalas únicas según _escalas_fluct */
static int64_t escalas_fluct(const double *x, int64_t n, double dt_ref,
                             double *out_T, double *out_taus) {
    double T = x[n - 1] - x[0] + dt_ref;
    *out_T = T;
    double M = floor(T / (2.0 * dt_ref) + 1e-6);
    if (!isfinite(M) || M < (double)FLUCT_ESCALA_MIN) {
        return 0;
    }

    double log_min = log((double)FLUCT_ESCALA_MIN);
    double log_max = log(M);
    double step = (FLUCT_N_ESCALAS > 1)
                  ? (log_max - log_min) / (double)(FLUCT_N_ESCALAS - 1)
                  : 0.0;

    double mults[FLUCT_N_ESCALAS];
    int64_t n_m = 0;
    for (int i = 0; i < FLUCT_N_ESCALAS; ++i) {
        double e = (i == FLUCT_N_ESCALAS - 1) ? log_max : (log_min + (double)i * step);
        double m = floor(exp(e) + 0.5);
        if (n_m == 0 || m > mults[n_m - 1]) {
            mults[n_m++] = m;
        }
    }
    for (int64_t i = 0; i < n_m; ++i) {
        out_taus[i] = mults[i] * dt_ref;
    }
    return n_m;
}

/* Evalúa (F_dfa, F_rsrange) en O(N) para una escala tau */
static void fluctuaciones_escala(const double *perfil, const double *x, int64_t n,
                                 double tau, double T, double *out_dfa, double *out_rs) {
    double n_ventanas_d = floor(T / tau + 1e-6);
    if (!isfinite(n_ventanas_d) || n_ventanas_d <= 0.0) {
        *out_dfa = NAN;
        *out_rs = NAN;
        return;
    }

    double x0 = x[0];

    /* Primera pasada: contar puntos dentro de [0, n_ventanas) y ventanas válidas */
    int64_t n_val = 0;
    int64_t n_pts_val = 0;
    int64_t i = 0;
    while (i < n) {
        double j_cur = floor((x[i] - x0) / tau + 1e-6);
        if (!isfinite(j_cur) || j_cur >= n_ventanas_d) {
            break;
        }
        int64_t ini = i;
        i++;
        while (i < n) {
            double j_nxt = floor((x[i] - x0) / tau + 1e-6);
            if (!isfinite(j_nxt) || j_nxt != j_cur) {
                break;
            }
            i++;
        }
        int64_t cnt = i - ini;
        if (cnt >= FLUCT_MIN_PUNTOS_VENTANA) {
            n_val++;
            n_pts_val += cnt;
        }
    }
    (void)n_pts_val;

    if (n_val == 0 || (double)n_val * tau < (double)FLUCT_COBERTURA_MIN * T) {
        *out_dfa = NAN;
        *out_rs = NAN;
        return;
    }

    /* Segunda pasada: ajuste OLS centrado en cada ventana válida */
    double sum_mean_r2 = 0.0;
    double sum_range2 = 0.0;

    i = 0;
    while (i < n) {
        double j_cur = floor((x[i] - x0) / tau + 1e-6);
        if (!isfinite(j_cur) || j_cur >= n_ventanas_d) {
            break;
        }
        int64_t ini = i;
        i++;
        while (i < n) {
            double j_nxt = floor((x[i] - x0) / tau + 1e-6);
            if (!isfinite(j_nxt) || j_nxt != j_cur) {
                break;
            }
            i++;
        }
        int64_t cnt = i - ini;
        if (cnt < FLUCT_MIN_PUNTOS_VENTANA) {
            continue;
        }

        double sum_s = 0.0, sum_p = 0.0;
        for (int64_t k = ini; k < i; ++k) {
            sum_s += x[k];
            sum_p += perfil[k];
        }
        double s_mean = sum_s / (double)cnt;
        double p_mean = sum_p / (double)cnt;

        double s_sc_pc = 0.0;
        double s_sc_sc = 0.0;
        for (int64_t k = ini; k < i; ++k) {
            double sc = x[k] - s_mean;
            double pc = perfil[k] - p_mean;
            s_sc_pc += sc * pc;
            s_sc_sc += sc * sc;
        }
        double m = s_sc_pc / s_sc_sc;

        double sum_r2 = 0.0;
        double r_min = 0.0, r_max = 0.0;
        for (int64_t k = ini; k < i; ++k) {
            double r = (perfil[k] - p_mean) - m * (x[k] - s_mean);
            sum_r2 += r * r;
            if (k == ini) {
                r_min = r;
                r_max = r;
            } else {
                if (r < r_min) r_min = r;
                if (r > r_max) r_max = r;
            }
        }
        sum_mean_r2 += sum_r2 / (double)cnt;
        double rango = r_max - r_min;
        sum_range2 += rango * rango;
    }

    *out_dfa = sqrt(sum_mean_r2 / (double)n_val);
    *out_rs = sqrt(sum_range2 / (double)n_val);
}

static int asegurar_curvas_fluct(tc_workspace *ws) {
    if (ws->fluct_calculado) {
        return TC_ERR_OK;
    }
    ws->fluct_calculado = 1;
    ws->fluct_valido = 0;

    int64_t n = ws->n;
    const double *y = (const double *)ws->y_buf.ptr;
    const double *x = (const double *)ws->x_buf.ptr;
    double dt_ref = ws->dt_ref;

    double T = 0.0;
    int64_t n_taus = escalas_fluct(x, n, dt_ref, &T, ws->fluct_taus);
    ws->fluct_n_taus = n_taus;
    if (n_taus < FLUCT_MIN_ESCALAS) {
        return TC_ERR_OK;
    }

    double *perfil = (double *)tc_asegurar_buf(&ws->tmp_d1, n, sizeof(double));
    if (perfil == NULL) {
        ws->fluct_calculado = 0;
        return TC_ERR_MEMORIA;
    }

    perfil[0] = 0.0;
    if (FLUCT_PERFIL_PONDERADO) {
        double tope = (double)FLUCT_TOPE_HUECOS * dt_ref;
        for (int64_t k = 1; k < n; ++k) {
            double dx = x[k] - x[k - 1];
            double paso = (dx < tope) ? dx : tope;
            perfil[k] = perfil[k - 1] + y[k] * paso;
        }
    } else {
        for (int64_t k = 1; k < n; ++k) {
            perfil[k] = perfil[k - 1] + y[k];
        }
    }

    for (int64_t s = 0; s < n_taus; ++s) {
        if (ws->cancel_flag != NULL && *ws->cancel_flag) {
            ws->fluct_calculado = 0;
            return TC_ERR_CANCELADO;
        }
        fluctuaciones_escala(perfil, x, n, ws->fluct_taus[s], T,
                             &ws->fluct_dfa[s], &ws->fluct_rs[s]);
    }
    ws->fluct_valido = 1;
    return TC_ERR_OK;
}

/* Norma euclidiana de los residuos del ajuste lineal y = m*x + b sobre [ini, fin) */
static double norma_residuos_recta(const double *u, const double *v, int64_t ini, int64_t fin) {
    int64_t m = fin - ini;
    double su = 0.0, sv = 0.0;
    for (int64_t k = ini; k < fin; ++k) {
        su += u[k];
        sv += v[k];
    }
    double u_bar = su / (double)m;
    double v_bar = sv / (double)m;

    double suu = 0.0, suv = 0.0;
    for (int64_t k = ini; k < fin; ++k) {
        double du = u[k] - u_bar;
        double dv = v[k] - v_bar;
        suu += du * du;
        suv += du * dv;
    }
    double slope = suv / suu;
    double intercept = v_bar - slope * u_bar;

    double err2 = 0.0;
    for (int64_t k = ini; k < fin; ++k) {
        double r = (slope * u[k] + intercept) - v[k];
        err2 += r * r;
    }
    return sqrt(err2);
}

static double codo_fluct(const double *u, const double *v, int64_t n) {
    int64_t k = FLUCT_MIN_PUNTOS_RECTA;
    int64_t i_mejor = k;
    double err_mejor = INFINITY;
    int hay_mejor = 0;

    for (int64_t i = k; i <= n - k; ++i) {
        double e_izq = norma_residuos_recta(u, v, 0, i);
        double e_der = norma_residuos_recta(u, v, i - 1, n);
        double e = e_izq + e_der;
        if (!hay_mejor || e < err_mejor) {
            err_mejor = e;
            i_mejor = i;
            hay_mejor = 1;
        }
    }
    return (double)i_mejor / (double)n;
}

static double calcular_fluct_metodo(tc_workspace *ws, int es_rsrange, int *err) {
    int rc = asegurar_curvas_fluct(ws);
    if (rc != TC_ERR_OK) {
        *err = rc;
        return NAN;
    }
    if (!ws->fluct_valido) {
        return (double)FLUCT_VALOR_CORTO;
    }

    const double *F = es_rsrange ? ws->fluct_rs : ws->fluct_dfa;
    double u[FLUCT_N_ESCALAS];
    double v[FLUCT_N_ESCALAS];
    int64_t m = 0;
    for (int64_t i = 0; i < ws->fluct_n_taus; ++i) {
        if (isfinite(F[i]) && F[i] > 0.0) {
            u[m] = log(ws->fluct_taus[i]);
            v[m] = log(F[i]);
            m++;
        }
    }
    if (m < FLUCT_MIN_ESCALAS) {
        return (double)FLUCT_VALOR_CORTO;
    }
    return codo_fluct(u, v, m);
}

double tc_feature_fluct_dfa(tc_workspace *ws, int *err) {
    return calcular_fluct_metodo(ws, 0, err);
}

double tc_feature_fluct_rsrange(tc_workspace *ws, int *err) {
    return calcular_fluct_metodo(ws, 1, err);
}
