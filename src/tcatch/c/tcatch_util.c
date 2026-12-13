#include "tcatch_interno.h"

/* ---------- Nombres oficiales, grilla y mensajes de error ---------- */

static const char *const NOMBRES_FEATURES[TCATCH_NUM_FEATURES] = {
    "SB_BinaryStats_mean_longstretch1_T",
    "SB_BinaryStats_diff_longstretch0_T",
    "FC_LocalSimple_mean3_stderr_T",
    "MD_hrv_classic_pnn40_T",
    "DN_HistogramMode_5",
    "DN_HistogramMode_10",
    "CO_trev_1_num_T",
    "SB_MotifThree_quantile_hh_T",
    "CO_f1ecac_T",
    "CO_FirstMin_ac_T",
    "IN_AutoMutualInfoStats_40_gaussian_fmmi_T",
    "CO_HistogramAMI_even_2_5_T",
    "PD_PeriodicityWang_th0_01_T",
    "FC_LocalSimple_mean1_tauresrat_T",
    "CO_Embed2_Dist_tau_d_expfit_meandiff_T",
    "DN_OutlierInclude_p_001_mdrmd_T",
    "DN_OutlierInclude_n_001_mdrmd_T",
    "SB_TransitionMatrix_3ac_sumdiagcov_T",
    "SC_FluctAnal_2_dfa_50_1_2_logi_prop_r1_T",
    "SC_FluctAnal_2_rsrange_50_1_logi_prop_r1_T",
    "SP_Summaries_welch_rect_area_5_1_LS",
    "SP_Summaries_welch_rect_centroid_LS"
};

static const int ES_GRILLA[TCATCH_NUM_FEATURES] = {
    0, 0, 0, 0, 0, 0, 0, 0,
    1, 1, 1, 1, 1, 1, 1,
    0, 0,
    1,
    0, 0,
    1, 1
};

int tc_es_feature_grilla(int feature_id) {
    if (feature_id < 0 || feature_id >= TCATCH_NUM_FEATURES) {
        return 0;
    }
    return ES_GRILLA[feature_id];
}

const char *tc_nombre_feature(int feature_id) {
    if (feature_id < 0 || feature_id >= TCATCH_NUM_FEATURES) {
        return "";
    }
    return NOMBRES_FEATURES[feature_id];
}

const char *tc_codigo_error_tipo(int codigo) {
    switch (codigo) {
    case TC_ERR_OK:
        return "OK";
    case TC_ERR_MEMORIA:
        return "ERR_MEMORIA";
    case TC_ERR_CONVERSION_ENTERO:
        return "ERR_CONVERSION_ENTERO";
    case TC_ERR_RANGO_INVALIDO:
        return "ERR_RANGO_INVALIDO";
    case TC_ERR_ALGEBRA_LINEAL:
        return "ERR_ALGEBRA_LINEAL";
    case TC_ERR_CANCELADO:
        return "ERR_CANCELADO";
    default:
        return "ERR_DESCONOCIDO";
    }
}

const char *tc_codigo_error_mensaje(int codigo) {
    switch (codigo) {
    case TC_ERR_OK:
        return "";
    case TC_ERR_MEMORIA:
        return "fallo de asignación de memoria en C";
    case TC_ERR_CONVERSION_ENTERO:
        return "valor no finito o fuera de rango al convertir a entero";
    case TC_ERR_RANGO_INVALIDO:
        return "rango temporal o grilla numérica inválida tras normalizar";
    case TC_ERR_ALGEBRA_LINEAL:
        return "fallo numérico en ajuste por mínimos cuadrados";
    case TC_ERR_CANCELADO:
        return "ejecución interrumpida por el usuario";
    default:
        return "error interno desconocido en C";
    }
}

/* ---------- Manejo de buffers y espacio de trabajo ---------- */

void tc_ws_init(tc_workspace *ws) {
    memset(ws, 0, sizeof(*ws));
    ws->primer_cero_cache = -1.0;
    ws->irregularidad_cache = -1.0;
}

void tc_ws_reset_serie(tc_workspace *ws) {
    ws->n = 0;
    ws->dt_ref = 0.0;
    ws->J = 0;
    ws->sum_y2 = 0.0;
    ws->sacf_calc = 0;
    ws->primer_cero_cache = -1.0;
    ws->irregularidad_cache = -1.0;
    ws->fluct_calculado = 0;
    ws->fluct_valido = 0;
    ws->fluct_n_taus = 0;
    ws->ls_calculado = 0;
    ws->ls_tiene_inf = 0;
    ws->ls_len_S = 0;
    ws->ls_nfft = 0;
}

static void tc_buf_compactar(tc_buf *b, size_t elem_size) {
    int64_t limite = TC_POOL_MAX_ELEMENTOS * (int64_t)elem_size;
    if (b->ptr != NULL && b->cap_bytes > limite) {
        free(b->ptr);
        b->ptr = NULL;
        b->cap_bytes = 0;
    }
}

static void tc_buf_liberar(tc_buf *b) {
    free(b->ptr);
    b->ptr = NULL;
    b->cap_bytes = 0;
}

void tc_ws_compactar(tc_workspace *ws) {
    tc_buf_compactar(&ws->y_buf, sizeof(double));
    tc_buf_compactar(&ws->x_buf, sizeof(double));
    tc_buf_compactar(&ws->sacf_rho, sizeof(double));
    tc_buf_compactar(&ws->sacf_wbar, sizeof(double));
    tc_buf_compactar(&ws->sacf2_rho, sizeof(double));
    tc_buf_compactar(&ws->ls_Sw, sizeof(double));
    tc_buf_compactar(&ws->tmp_d1, sizeof(double));
    tc_buf_compactar(&ws->tmp_d2, sizeof(double));
    tc_buf_compactar(&ws->tmp_d3, sizeof(double));
    tc_buf_compactar(&ws->tmp_d4, sizeof(double));
    tc_buf_compactar(&ws->tmp_d5, sizeof(double));
    tc_buf_compactar(&ws->tmp_i1, sizeof(int64_t));
    tc_buf_compactar(&ws->tmp_i2, sizeof(int64_t));
    tc_buf_compactar(&ws->tmp_i3, sizeof(int64_t));
    tc_buf_compactar(&ws->tmp_c1, sizeof(tc_complex));
    tc_buf_compactar(&ws->tmp_c2, sizeof(tc_complex));
}

void tc_ws_liberar(tc_workspace *ws) {
    tc_buf_liberar(&ws->y_buf);
    tc_buf_liberar(&ws->x_buf);
    tc_buf_liberar(&ws->sacf_rho);
    tc_buf_liberar(&ws->sacf_wbar);
    tc_buf_liberar(&ws->sacf2_rho);
    tc_buf_liberar(&ws->ls_Sw);
    tc_buf_liberar(&ws->tmp_d1);
    tc_buf_liberar(&ws->tmp_d2);
    tc_buf_liberar(&ws->tmp_d3);
    tc_buf_liberar(&ws->tmp_d4);
    tc_buf_liberar(&ws->tmp_d5);
    tc_buf_liberar(&ws->tmp_i1);
    tc_buf_liberar(&ws->tmp_i2);
    tc_buf_liberar(&ws->tmp_i3);
    tc_buf_liberar(&ws->tmp_c1);
    tc_buf_liberar(&ws->tmp_c2);
    tc_ws_reset_serie(ws);
}

void *tc_asegurar_buf(tc_buf *b, int64_t count, size_t elem_size) {
    if (count <= 0) {
        return b->ptr;
    }
    if ((uint64_t)count > (uint64_t)INT64_MAX / (uint64_t)elem_size) {
        return NULL;
    }
    int64_t need = count * (int64_t)elem_size;
    if (b->cap_bytes >= need && b->ptr != NULL) {
        return b->ptr;
    }
    int64_t new_cap = b->cap_bytes > 0 ? b->cap_bytes : 256;
    while (new_cap < need) {
        if (new_cap > INT64_MAX / 2) {
            new_cap = need;
            break;
        }
        new_cap *= 2;
    }
    void *np = realloc(b->ptr, (size_t)new_cap);
    if (np == NULL) {
        /* Reintento con el tamaño exacto solicitado si la duplicación excedió RAM */
        np = realloc(b->ptr, (size_t)need);
        if (np == NULL) {
            return NULL;
        }
        new_cap = need;
    }
    b->ptr = np;
    b->cap_bytes = new_cap;
    return b->ptr;
}

/* Suma por pares de 8 vías (idéntica en estructura a NumPy pairwise_sum) */
double tc_suma_pares(const double *a, int64_t n) {
    if (n < 8) {
        double s = 0.0;
        for (int64_t i = 0; i < n; ++i) {
            s += a[i];
        }
        return s;
    }
    if (n <= 128) {
        double r[8];
        for (int k = 0; k < 8; ++k) {
            r[k] = a[k];
        }
        int64_t limit = n - (n % 8);
        for (int64_t i = 8; i < limit; i += 8) {
            r[0] += a[i + 0];
            r[1] += a[i + 1];
            r[2] += a[i + 2];
            r[3] += a[i + 3];
            r[4] += a[i + 4];
            r[5] += a[i + 5];
            r[6] += a[i + 6];
            r[7] += a[i + 7];
        }
        double s = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (int64_t i = limit; i < n; ++i) {
            s += a[i];
        }
        return s;
    }
    int64_t mid = n / 2;
    mid -= (mid % 8);
    return tc_suma_pares(a, mid) + tc_suma_pares(a + mid, n - mid);
}

/* ---------- Ordenamiento y selección ---------- */

static void heapsort_rango_dobles(double *a, int64_t lo, int64_t hi) {
    int64_t n = hi - lo + 1;
    double *arr = a + lo;
    for (int64_t i = n / 2 - 1; i >= 0; --i) {
        int64_t root = i;
        while (2 * root + 1 < n) {
            int64_t child = 2 * root + 1;
            if (child + 1 < n && arr[child] < arr[child + 1]) {
                child++;
            }
            if (arr[root] >= arr[child]) {
                break;
            }
            double tmp = arr[root];
            arr[root] = arr[child];
            arr[child] = tmp;
            root = child;
        }
    }
    for (int64_t end = n - 1; end > 0; --end) {
        double tmp = arr[end];
        arr[end] = arr[0];
        arr[0] = tmp;
        int64_t root = 0;
        while (2 * root + 1 < end) {
            int64_t child = 2 * root + 1;
            if (child + 1 < end && arr[child] < arr[child + 1]) {
                child++;
            }
            if (arr[root] >= arr[child]) {
                break;
            }
            double t2 = arr[root];
            arr[root] = arr[child];
            arr[child] = t2;
            root = child;
        }
    }
}

static void introselect_3way(double *a, int64_t n, int64_t k) {
    int64_t lo = 0;
    int64_t hi = n - 1;
    int max_depth = 16;
    for (int64_t t = n; t > 1; t >>= 1) {
        max_depth += 2;
    }

    while (lo < hi) {
        if (hi - lo <= 16) {
            for (int64_t i = lo + 1; i <= hi; ++i) {
                double val = a[i];
                int64_t j = i - 1;
                while (j >= lo && a[j] > val) {
                    a[j + 1] = a[j];
                    j--;
                }
                a[j + 1] = val;
            }
            return;
        }
        if (max_depth <= 0) {
            heapsort_rango_dobles(a, lo, hi);
            return;
        }
        max_depth--;

        /* Mediana de tres */
        int64_t mid = lo + (hi - lo) / 2;
        if (a[mid] < a[lo]) {
            double t = a[lo]; a[lo] = a[mid]; a[mid] = t;
        }
        if (a[hi] < a[lo]) {
            double t = a[lo]; a[lo] = a[hi]; a[hi] = t;
        }
        if (a[hi] < a[mid]) {
            double t = a[mid]; a[mid] = a[hi]; a[hi] = t;
        }
        double pivot = a[mid];

        /* Partición de 3 vías (Dutch National Flag): maneja repetidos en O(N) */
        int64_t lt = lo;
        int64_t i = lo;
        int64_t gt = hi;
        while (i <= gt) {
            if (a[i] < pivot) {
                double t = a[lt]; a[lt] = a[i]; a[i] = t;
                lt++;
                i++;
            } else if (a[i] > pivot) {
                double t = a[i]; a[i] = a[gt]; a[gt] = t;
                gt--;
            } else {
                i++;
            }
        }

        if (k < lt) {
            hi = lt - 1;
        } else if (k > gt) {
            lo = gt + 1;
        } else {
            return;
        }
    }
}

double tc_mediana_in_place(double *a, int64_t n) {
    if (n <= 0) {
        return NAN;
    }
    if (n == 1) {
        return a[0];
    }
    if (n == 2) {
        return 0.5 * (a[0] + a[1]);
    }
    for (int64_t i = 0; i < n; ++i) {
        if (isnan(a[i])) {
            return NAN;
        }
    }
    if (n % 2 == 1) {
        introselect_3way(a, n, n / 2);
        return a[n / 2];
    }
    int64_t k1 = n / 2 - 1;
    introselect_3way(a, n, k1);
    double v1 = a[k1];
    double v2 = a[k1 + 1];
    for (int64_t i = k1 + 2; i < n; ++i) {
        if (a[i] < v2) {
            v2 = a[i];
        }
    }
    return 0.5 * (v1 + v2);
}

double tc_mediana_copia(const double *a, int64_t n, tc_buf *scratch, int *err) {
    if (n <= 0) {
        return NAN;
    }
    double *buf = (double *)tc_asegurar_buf(scratch, n, sizeof(double));
    if (buf == NULL) {
        *err = TC_ERR_MEMORIA;
        return NAN;
    }
    memcpy(buf, a, (size_t)n * sizeof(double));
    return tc_mediana_in_place(buf, n);
}

static void introsort_dobles(double *a, int64_t lo, int64_t hi, int depth) {
    while (hi - lo > 16) {
        if (depth <= 0) {
            heapsort_rango_dobles(a, lo, hi);
            return;
        }
        depth--;
        int64_t mid = lo + (hi - lo) / 2;
        if (a[mid] < a[lo]) { double t = a[lo]; a[lo] = a[mid]; a[mid] = t; }
        if (a[hi] < a[lo]) { double t = a[lo]; a[lo] = a[hi]; a[hi] = t; }
        if (a[hi] < a[mid]) { double t = a[mid]; a[mid] = a[hi]; a[hi] = t; }
        double pivot = a[mid];

        int64_t lt = lo, i = lo, gt = hi;
        while (i <= gt) {
            if (a[i] < pivot) {
                double t = a[lt]; a[lt] = a[i]; a[i] = t;
                lt++; i++;
            } else if (a[i] > pivot) {
                double t = a[i]; a[i] = a[gt]; a[gt] = t;
                gt--;
            } else {
                i++;
            }
        }
        if (lt - lo < hi - gt) {
            if (lt - 1 > lo) introsort_dobles(a, lo, lt - 1, depth);
            lo = gt + 1;
        } else {
            if (hi > gt + 1) introsort_dobles(a, gt + 1, hi, depth);
            hi = lt - 1;
        }
    }
    for (int64_t i = lo + 1; i <= hi; ++i) {
        double val = a[i];
        int64_t j = i - 1;
        while (j >= lo && a[j] > val) {
            a[j + 1] = a[j];
            j--;
        }
        a[j + 1] = val;
    }
}

void tc_ordenar_dobles_asc(double *a, int64_t n) {
    if (n <= 1) return;
    int ya_ordenado = 1;
    for (int64_t i = 1; i < n; ++i) {
        if (a[i] < a[i - 1]) {
            ya_ordenado = 0;
            break;
        }
    }
    if (ya_ordenado) return;
    int depth = 16;
    for (int64_t t = n; t > 1; t >>= 1) depth += 2;
    introsort_dobles(a, 0, n - 1, depth);
}

/* Merge sort iterativo estable en (x, y), equivalente a argsort(kind="stable") */
int tc_ordenar_estable_xy(double *x, double *y, int64_t n, tc_buf *tmp_x, tc_buf *tmp_y) {
    if (n <= 1) return TC_ERR_OK;

    int ordenado = 1;
    for (int64_t i = 1; i < n; ++i) {
        if (x[i] < x[i - 1]) {
            ordenado = 0;
            break;
        }
    }
    if (ordenado) return TC_ERR_OK;

    double *bx = (double *)tc_asegurar_buf(tmp_x, n, sizeof(double));
    double *by = (double *)tc_asegurar_buf(tmp_y, n, sizeof(double));
    if (bx == NULL || by == NULL) {
        return TC_ERR_MEMORIA;
    }

    const int64_t RUN = 32;
    for (int64_t start = 0; start < n; start += RUN) {
        int64_t end = start + RUN < n ? start + RUN : n;
        for (int64_t i = start + 1; i < end; ++i) {
            double kx = x[i], ky = y[i];
            int64_t j = i - 1;
            while (j >= start && x[j] > kx) {
                x[j + 1] = x[j];
                y[j + 1] = y[j];
                j--;
            }
            x[j + 1] = kx;
            y[j + 1] = ky;
        }
    }

    double *sx = x, *sy = y;
    double *dx = bx, *dy = by;
    int en_tmp = 0;

    for (int64_t width = RUN; width < n; width *= 2) {
        for (int64_t left = 0; left < n; left += 2 * width) {
            int64_t mid = left + width < n ? left + width : n;
            int64_t right = left + 2 * width < n ? left + 2 * width : n;
            int64_t i = left, j = mid, k = left;
            while (i < mid && j < right) {
                if (sx[i] <= sx[j]) {
                    dx[k] = sx[i];
                    dy[k] = sy[i];
                    i++;
                } else {
                    dx[k] = sx[j];
                    dy[k] = sy[j];
                    j++;
                }
                k++;
            }
            while (i < mid) {
                dx[k] = sx[i];
                dy[k] = sy[i];
                i++; k++;
            }
            while (j < right) {
                dx[k] = sx[j];
                dy[k] = sy[j];
                j++; k++;
            }
        }
        double *tx = sx; sx = dx; dx = tx;
        double *ty = sy; sy = dy; dy = ty;
        en_tmp = !en_tmp;
    }

    if (en_tmp) {
        memcpy(x, sx, (size_t)n * sizeof(double));
        memcpy(y, sy, (size_t)n * sizeof(double));
    }
    return TC_ERR_OK;
}

/* Ordena índices idx[0..n-1] ascendentemente según vals[idx[k]] */
int tc_ordenar_indices_por_valor_asc(const double *vals, int64_t *idx, int64_t n, tc_buf *tmp_idx) {
    for (int64_t i = 0; i < n; ++i) {
        idx[i] = i;
    }
    if (n <= 1) return TC_ERR_OK;

    int64_t *buf = (int64_t *)tc_asegurar_buf(tmp_idx, n, sizeof(int64_t));
    if (buf == NULL) return TC_ERR_MEMORIA;

    const int64_t RUN = 32;
    for (int64_t start = 0; start < n; start += RUN) {
        int64_t end = start + RUN < n ? start + RUN : n;
        for (int64_t i = start + 1; i < end; ++i) {
            int64_t id = idx[i];
            double kv = vals[id];
            int64_t j = i - 1;
            while (j >= start && vals[idx[j]] > kv) {
                idx[j + 1] = idx[j];
                j--;
            }
            idx[j + 1] = id;
        }
    }

    int64_t *src = idx, *dst = buf;
    int en_tmp = 0;
    for (int64_t width = RUN; width < n; width *= 2) {
        for (int64_t left = 0; left < n; left += 2 * width) {
            int64_t mid = left + width < n ? left + width : n;
            int64_t right = left + 2 * width < n ? left + 2 * width : n;
            int64_t i = left, j = mid, k = left;
            while (i < mid && j < right) {
                if (vals[src[i]] <= vals[src[j]]) {
                    dst[k++] = src[i++];
                } else {
                    dst[k++] = src[j++];
                }
            }
            while (i < mid) dst[k++] = src[i++];
            while (j < right) dst[k++] = src[j++];
        }
        int64_t *t = src; src = dst; dst = t;
        en_tmp = !en_tmp;
    }

    if (en_tmp) {
        memcpy(idx, src, (size_t)n * sizeof(int64_t));
    }
    return TC_ERR_OK;
}

/* ---------- Simbolización por cuantiles (method="hazen" de NumPy) ---------- */

static double cuantil_hazen_ordenado(const double *sorted, int64_t n, double q) {
    /* alpha = 0.5, beta = 0.5 -> n*q + 0.5 - 1 = n*q - 0.5 */
    double h = (double)n * q + 0.5 - 1.0;
    if (h < 0.0) h = 0.0;
    if (h > (double)(n - 1)) h = (double)(n - 1);
    int64_t prev = (int64_t)floor(h);
    int64_t next = (prev + 1 < n) ? (prev + 1) : (n - 1);
    double t = h - (double)prev;
    double diff = sorted[next] - sorted[prev];
    if (t >= 0.5) {
        return sorted[next] - diff * (1.0 - t);
    }
    return sorted[prev] + diff * t;
}

int tc_simbolos_cuantiles(const double *v, int64_t n, int8_t *out_s, tc_buf *tmp_vals) {
    if (n <= 0) return TC_ERR_OK;
    double *copia = (double *)tc_asegurar_buf(tmp_vals, n, sizeof(double));
    if (copia == NULL) return TC_ERR_MEMORIA;
    memcpy(copia, v, (size_t)n * sizeof(double));
    tc_ordenar_dobles_asc(copia, n);

    double u0 = cuantil_hazen_ordenado(copia, n, 1.0 / 3.0);
    double u1 = cuantil_hazen_ordenado(copia, n, 2.0 / 3.0);

    /* searchsorted([u0, u1], v, side="left"): 0 si v<=u0, 1 si u0<v<=u1, 2 si v>u1 */
    for (int64_t i = 0; i < n; ++i) {
        double val = v[i];
        int8_t s = 0;
        if (val > u0) s++;
        if (val > u1) s++;
        out_s[i] = s;
    }
    return TC_ERR_OK;
}

/* ---------- Árbol de Fenwick (Binary Indexed Tree) ---------- */

void tc_fenwick_add(int64_t *bit, int64_t n, int64_t idx1, int64_t delta) {
    for (int64_t i = idx1; i <= n; i += i & -i) {
        bit[i] += delta;
    }
}

int64_t tc_fenwick_kth(const int64_t *bit, int64_t n, int64_t k) {
    int64_t pos = 0;
    int64_t bit_mask = 1;
    while ((bit_mask << 1) <= n) {
        bit_mask <<= 1;
    }
    for (; bit_mask > 0; bit_mask >>= 1) {
        int64_t next = pos + bit_mask;
        if (next <= n && bit[next] < k) {
            pos = next;
            k -= bit[next];
        }
    }
    return pos + 1;
}

/* ---------- QR de Householder con pivoteo de columnas para Wang (N x 5) ---------- */

int tc_qr_residuos_wang(const double *x, const double *y, int64_t n, double t_kappa,
                        double *out_u, tc_buf *scratch_mat) {
    /* Necesita 5*n doubles para la matriz base (por filas o columnas: usamos columnas contiguas A[col][row]) */
    const int P = 5;
    if (n > INT64_MAX / P) return TC_ERR_MEMORIA;
    double *A = (double *)tc_asegurar_buf(scratch_mat, n * P, sizeof(double));
    if (A == NULL) return TC_ERR_MEMORIA;

    double *col[5];
    for (int c = 0; c < P; ++c) {
        col[c] = A + c * n;
    }
    for (int64_t i = 0; i < n; ++i) {
        double t = x[i];
        double d = t - t_kappa;
        double d3 = (d > 0.0) ? (d * d * d) : 0.0;
        col[0][i] = 1.0;
        col[1][i] = t;
        col[2][i] = t * t;
        col[3][i] = t * t * t;
        col[4][i] = d3;
        out_u[i] = y[i];
    }

    double col_norms2[5];
    for (int c = 0; c < P; ++c) {
        double s = 0.0;
        for (int64_t i = 0; i < n; ++i) {
            s += col[c][i] * col[c][i];
        }
        col_norms2[c] = s;
    }

    /* Almacenamos vectores de Householder sobre col[k][k..n-1] (in-place) */
    double beta[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
    int rango = 0;
    double max_r_diag = 0.0;
    int max_dim = (n > P) ? (int)(n < 100000000 ? n : 100000000) : P;
    /* Tolerancia idéntica en orden de magnitud a np.linalg.lstsq(rcond=None): max(M, N)*eps */
    double tol_rel = (double)(n > (int64_t)max_dim ? n : (int64_t)max_dim) * DBL_EPSILON;
    if (n > 0) {
        tol_rel = (double)(n > P ? n : P) * DBL_EPSILON;
    }

    int max_steps = (n < P) ? (int)n : P;
    for (int k = 0; k < max_steps; ++k) {
        int piv = k;
        for (int c = k + 1; c < P; ++c) {
            if (col_norms2[c] > col_norms2[piv]) {
                piv = c;
            }
        }
        if (piv != k) {
            double *tp = col[k]; col[k] = col[piv]; col[piv] = tp;
            double tn = col_norms2[k]; col_norms2[k] = col_norms2[piv]; col_norms2[piv] = tn;
        }

        double norm_x2 = 0.0;
        for (int64_t i = k; i < n; ++i) {
            norm_x2 += col[k][i] * col[k][i];
        }
        double norm_x = sqrt(norm_x2);
        if (k == 0) {
            max_r_diag = norm_x;
        }
        if (!isfinite(norm_x) || norm_x == 0.0 || norm_x <= tol_rel * max_r_diag) {
            break;
        }

        double v0 = col[k][k] + copysign(norm_x, col[k][k]);
        col[k][k] = v0;
        double v_norm2 = v0 * v0;
        for (int64_t i = k + 1; i < n; ++i) {
            v_norm2 += col[k][i] * col[k][i];
        }
        if (v_norm2 == 0.0) {
            break;
        }
        double b = 2.0 / v_norm2;
        beta[k] = b;

        /* Reflejar columnas restantes k+1 .. P-1 */
        for (int c = k + 1; c < P; ++c) {
            double dot = 0.0;
            for (int64_t i = k; i < n; ++i) {
                dot += col[k][i] * col[c][i];
            }
            double scale = b * dot;
            for (int64_t i = k; i < n; ++i) {
                col[c][i] -= scale * col[k][i];
            }
            double cn2 = 0.0;
            for (int64_t i = k + 1; i < n; ++i) {
                cn2 += col[c][i] * col[c][i];
            }
            col_norms2[c] = cn2;
        }

        /* Reflejar out_u[k..n-1] */
        double dot_y = 0.0;
        for (int64_t i = k; i < n; ++i) {
            dot_y += col[k][i] * out_u[i];
        }
        double scale_y = b * dot_y;
        for (int64_t i = k; i < n; ++i) {
            out_u[i] -= scale_y * col[k][i];
        }
        rango++;
    }

    /* Proyección al complemento ortogonal: anular componentes 0..rango-1 y aplicar Q hacia atrás */
    for (int i = 0; i < rango; ++i) {
        out_u[i] = 0.0;
    }
    for (int k = rango - 1; k >= 0; --k) {
        double dot = 0.0;
        for (int64_t i = k; i < n; ++i) {
            dot += col[k][i] * out_u[i];
        }
        double scale = beta[k] * dot;
        for (int64_t i = k; i < n; ++i) {
            out_u[i] -= scale * col[k][i];
        }
    }
    return TC_ERR_OK;
}

/* ---------- IFFT radix-2 in-place (equivalente a np.fft.ifft para potencias de 2) ---------- */

void tc_ifft_pow2(tc_complex *data, int64_t n) {
    if (n <= 1) return;

    /* Permutación bit-reversal */
    int64_t j = 0;
    for (int64_t i = 1; i < n; ++i) {
        int64_t bit = n >> 1;
        while (j & bit) {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if (i < j) {
            tc_complex tmp = data[i];
            data[i] = data[j];
            data[j] = tmp;
        }
    }

    /* Etapas iterativas con signo positivo (+2*pi) */
    for (int64_t len = 2; len <= n; len <<= 1) {
        int64_t half = len >> 1;
        double ang = (2.0 * M_PI) / (double)len;
        double wlen_re = cos(ang);
        double wlen_im = sin(ang);

        for (int64_t start = 0; start < n; start += len) {
            double w_re = 1.0;
            double w_im = 0.0;
            for (int64_t k = 0; k < half; ++k) {
                int64_t idx1 = start + k;
                int64_t idx2 = idx1 + half;
                double u_re = data[idx1].re;
                double u_im = data[idx1].im;
                double v_re = data[idx2].re * w_re - data[idx2].im * w_im;
                double v_im = data[idx2].re * w_im + data[idx2].im * w_re;
                data[idx1].re = u_re + v_re;
                data[idx1].im = u_im + v_im;
                data[idx2].re = u_re - v_re;
                data[idx2].im = u_im - v_im;

                if ((k & 63) == 63) {
                    double theta = ang * (double)(k + 1);
                    w_re = cos(theta);
                    w_im = sin(theta);
                } else {
                    double next_re = w_re * wlen_re - w_im * wlen_im;
                    w_im = w_re * wlen_im + w_im * wlen_re;
                    w_re = next_re;
                }
            }
        }
    }

    double inv_n = 1.0 / (double)n;
    for (int64_t i = 0; i < n; ++i) {
        data[i].re *= inv_n;
        data[i].im *= inv_n;
    }
}
