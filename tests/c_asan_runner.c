/*
 * Ejecutor independiente en C para verificar el núcleo con ASan y UBSan
 * sobre el corpus completo y casos borde.
 *
 * Formato binario esperado (little-endian):
 *   int64_t n_series
 *   Para cada serie:
 *     int64_t n
 *     double y[n]
 *     double x[n]
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "tcatch_interno.h"

static void probar_casos_borde_manuales(void) {
    tc_workspace ws;
    tc_ws_init(&ws);

    double y_const[4] = {2.0, 2.0, 2.0, 2.0};
    double x_const[4] = {0.0, 1.0, 2.0, 3.0};
    tc_serie_entrada e_const = {y_const, x_const, NULL, 4, 0, 0};
    tc_reporte_serie rep;
    int err = 0;
    tc_preprocesar_serie(&ws, &e_const, TOL_DUPLICADOS, &rep, &err);

    tc_serie_entrada e_vacia = {NULL, NULL, NULL, 0, 0, 0};
    tc_preprocesar_serie(&ws, &e_vacia, TOL_DUPLICADOS, &rep, &err);

    int64_t xi64[4] = {INT64_MIN, 1000000000LL, 2000000000LL, 3500000000LL};
    tc_serie_entrada e_fecha = {x_const, NULL, xi64, 4, 1, 0};
    if (tc_preprocesar_serie(&ws, &e_fecha, TOL_DUPLICADOS, &rep, &err)) {
        for (int f = 0; f < TCATCH_NUM_FEATURES; ++f) {
            (void)tc_calcular_feature(&ws, f, &err);
        }
    }

    tc_ws_liberar(&ws);
}

/* Preprocesa (y, x) y verifica el estado; si es válida, calcula los features */
static int verificar_estado(tc_workspace *ws, const char *nombre, double *y, double *x,
                            int64_t n, double tol, int estado_esperado) {
    tc_serie_entrada ent = {y, x, NULL, n, 0, 0};
    tc_reporte_serie rep;
    int err = TC_ERR_OK;
    int ok = tc_preprocesar_serie(ws, &ent, tol, &rep, &err);
    if (err != TC_ERR_OK || (int)rep.estado != estado_esperado) {
        fprintf(stderr, "Caso %s: estado %d (esperado %d), error %d\n",
                nombre, (int)rep.estado, estado_esperado, err);
        return 1;
    }
    if (ok) {
        int omitir = (rep.estado == TC_SERIE_OMITIR_GRILLA);
        for (int f = 0; f < TCATCH_NUM_FEATURES; ++f) {
            if (omitir && tc_es_feature_grilla(f)) {
                continue;
            }
            int ferr = TC_ERR_OK;
            (void)tc_calcular_feature(ws, f, &ferr);
        }
    }
    return 0;
}

/* Casos de la sección 7 de DECISIONES.md corregidos por decisión del autor */
static int probar_casos_autor(void) {
    tc_workspace ws;
    tc_ws_init(&ws);
    int fallos = 0;
    const double eps = DBL_EPSILON;

    double y_c01[50], x_c01[50];
    for (int i = 0; i < 50; ++i) {
        y_c01[i] = 0.1;
        x_c01[i] = (double)i;
    }
    fallos += verificar_estado(&ws, "p1_constante_0_1", y_c01, x_c01, 50,
                               TOL_DUPLICADOS, TC_SERIE_CONSTANTE);

    double y_dinf[6] = {1e308, -1e308, 1e308, -1e308, 1e308, -1e308};
    double x6[6] = {0.0, 1.0, 2.0, 3.0, 4.0, 5.0};
    fallos += verificar_estado(&ws, "c2_desviacion_inf", y_dinf, x6, 6,
                               TOL_DUPLICADOS, TC_SERIE_FUERA_RANGO);

    double y_minf[4] = {1e308, 1.5e308, 1.2e308, 1.7e308};
    fallos += verificar_estado(&ws, "c2_media_inf", y_minf, x6, 4,
                               TOL_DUPLICADOS, TC_SERIE_FUERA_RANGO);

    double y5[5] = {1.0, -1.0, 2.0, -2.0, 0.5};
    double x_autor[5] = {-1e20, 0.0, 1.0 - 2.0 * eps, 1.0 - eps, 1.0};
    fallos += verificar_estado(&ws, "p2_autor_tol0", y5, x_autor, 5,
                               0.0, TC_SERIE_GRILLA_DEGENERADA);

    double x_cero[5] = {-1e20, 0.0, 1.0, 2.0, 3.0};
    fallos += verificar_estado(&ws, "p2_dt_ref_cero", y5, x_cero, 5,
                               TOL_DUPLICADOS, TC_SERIE_GRILLA_DEGENERADA);

    double x_jinf[5] = {0.0, 1e-320, 2e-320, 3e-320, 1.0};
    fallos += verificar_estado(&ws, "p2_J_infinito", y5, x_jinf, 5,
                               TOL_DUPLICADOS, TC_SERIE_GRILLA_DEGENERADA);

    double x_nan[5] = {-1e308, -1e307, 0.0, 1e307, 1e308};
    fallos += verificar_estado(&ws, "p2_dt_ref_nan", y5, x_nan, 5,
                               TOL_DUPLICADOS, TC_SERIE_GRILLA_DEGENERADA);

    double y7[7] = {1.0, -1.0, 2.0, -2.0, 0.5, 3.0, -3.0};
    double x_p3[7] = {0.0, 1e-25, 2e-25, 3e-25, 4e-25, 5e-25, 1.0};
    fallos += verificar_estado(&ws, "p3_fluct_int64", y7, x_p3, 7,
                               TOL_DUPLICADOS, TC_SERIE_OMITIR_GRILLA);

    tc_ws_liberar(&ws);
    return fallos;
}

int main(int argc, char **argv) {
    probar_casos_borde_manuales();
    if (probar_casos_autor() != 0) {
        return 1;
    }

    if (argc < 2) {
        fprintf(stderr, "Uso: %s <corpus.bin>\n", argv[0]);
        return 1;
    }

    FILE *fp = fopen(argv[1], "rb");
    if (!fp) {
        perror("fopen");
        return 1;
    }

    int64_t n_series = 0;
    if (fread(&n_series, sizeof(int64_t), 1, fp) != 1) {
        fprintf(stderr, "Error leyendo n_series\n");
        fclose(fp);
        return 1;
    }

    tc_workspace ws;
    tc_ws_init(&ws);

    double *y_buf = NULL;
    double *x_buf = NULL;
    int64_t cap = 0;

    for (int64_t s = 0; s < n_series; ++s) {
        int64_t n = 0;
        if (fread(&n, sizeof(int64_t), 1, fp) != 1) {
            fprintf(stderr, "Error leyendo largo de serie %lld\n", (long long)s);
            free(y_buf);
            free(x_buf);
            tc_ws_liberar(&ws);
            fclose(fp);
            return 1;
        }
        if (n > cap) {
            free(y_buf);
            free(x_buf);
            y_buf = (double *)malloc((size_t)n * sizeof(double));
            x_buf = (double *)malloc((size_t)n * sizeof(double));
            if (!y_buf || !x_buf) {
                fprintf(stderr, "Sin memoria en runner\n");
                free(y_buf);
                free(x_buf);
                tc_ws_liberar(&ws);
                fclose(fp);
                return 1;
            }
            cap = n;
        }
        if (n > 0) {
            if (fread(y_buf, sizeof(double), (size_t)n, fp) != (size_t)n ||
                fread(x_buf, sizeof(double), (size_t)n, fp) != (size_t)n) {
                fprintf(stderr, "Error leyendo datos de serie %lld\n", (long long)s);
                free(y_buf);
                free(x_buf);
                tc_ws_liberar(&ws);
                fclose(fp);
                return 1;
            }
        }

        tc_serie_entrada ent = {y_buf, x_buf, NULL, n, 0, 0};
        tc_reporte_serie rep;
        int err = TC_ERR_OK;
        (void)tc_estimar_costo_serie(&ent, 1);

        if (tc_preprocesar_serie(&ws, &ent, TOL_DUPLICADOS, &rep, &err)) {
            int omitir = (rep.estado == TC_SERIE_OMITIR_GRILLA);
            for (int f = 0; f < TCATCH_NUM_FEATURES; ++f) {
                if (omitir && tc_es_feature_grilla(f)) {
                    continue;
                }
                int ferr = TC_ERR_OK;
                (void)tc_calcular_feature(&ws, f, &ferr);
            }
        }
        if (n > TC_POOL_MAX_ELEMENTOS || ws.J > TC_POOL_MAX_ELEMENTOS) {
            tc_ws_compactar(&ws);
        }
    }

    free(y_buf);
    free(x_buf);
    tc_ws_liberar(&ws);
    fclose(fp);
    printf("ASan/UBSan runner OK sobre %lld series.\n", (long long)n_series);
    return 0;
}
