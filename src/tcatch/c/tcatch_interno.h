#ifndef TCATCH_INTERNO_H
#define TCATCH_INTERNO_H

#ifndef _USE_MATH_DEFINES
#define _USE_MATH_DEFINES
#endif

#include <float.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "tcatch_constantes.h"

/* Sin contracción a FMA: a * b + c debe redondear el producto, como NumPy.
 * GCC y Clang reciben -ffp-contract=off desde setup.py. MSVC recibe /fp:precise
 * (sin /fp:contract), que desde Visual Studio 2022 ya no contrae; el pragma lo
 * garantiza también en versiones anteriores, donde /fp:precise sí contraía. */
#if defined(_MSC_VER) && !defined(__clang__)
#pragma fp_contract(off)
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#ifndef M_E
#define M_E 2.71828182845904523536
#endif

/* Límite de retención de buffers del espacio de trabajo tras una serie gigante */
#define TC_POOL_MAX_ELEMENTOS INT64_C(65536)

/* Complejo portable entre C99/C11, GCC, Clang y MSVC (sin <complex.h>) */
typedef struct {
    double re;
    double im;
} tc_complex;

/* Estados de preprocesamiento de una serie */
typedef enum {
    TC_SERIE_OK = 0,
    TC_SERIE_AVISO_JN = 1,
    TC_SERIE_OMITIR_GRILLA = 2,
    TC_SERIE_MENOS_FINITAS = 3,
    TC_SERIE_MENOS_DISTINTOS = 4,
    TC_SERIE_CONSTANTE = 5,
    TC_SERIE_FUERA_RANGO = 6,        /* media o desviación de y no finitas */
    TC_SERIE_GRILLA_DEGENERADA = 7   /* dt_ref <= 0 o no finito, o J no finito, tras normalizar */
} tc_estado_serie;

/* Códigos de error internos capturados dentro de un feature o preprocesamiento */
typedef enum {
    TC_ERR_OK = 0,
    TC_ERR_MEMORIA = 1,
    TC_ERR_CONVERSION_ENTERO = 2,
    TC_ERR_RANGO_INVALIDO = 3,
    TC_ERR_ALGEBRA_LINEAL = 4,
    TC_ERR_CANCELADO = 5
} tc_codigo_error;

/* Índices canónicos de los 22 features en el orden oficial */
typedef enum {
    TC_FEAT_SB_MEAN_LONGSTRETCH1 = 0,
    TC_FEAT_SB_DIFF_LONGSTRETCH0 = 1,
    TC_FEAT_FC_MEAN3_STDERR = 2,
    TC_FEAT_MD_PNN40 = 3,
    TC_FEAT_DN_HIST_MODE_5 = 4,
    TC_FEAT_DN_HIST_MODE_10 = 5,
    TC_FEAT_CO_TREV_1_NUM = 6,
    TC_FEAT_SB_MOTIFTHREE_HH = 7,
    TC_FEAT_CO_F1ECAC = 8,
    TC_FEAT_CO_FIRSTMIN_AC = 9,
    TC_FEAT_IN_FMMI = 10,
    TC_FEAT_CO_HIST_AMI_2_5 = 11,
    TC_FEAT_PD_PERIODICITY_WANG = 12,
    TC_FEAT_FC_MEAN1_TAURESRAT = 13,
    TC_FEAT_CO_EMBED2_EXPFIT = 14,
    TC_FEAT_DN_OUTLIER_P = 15,
    TC_FEAT_DN_OUTLIER_N = 16,
    TC_FEAT_SB_TRANSITION_MATRIX = 17,
    TC_FEAT_SC_FLUCT_DFA = 18,
    TC_FEAT_SC_FLUCT_RSRANGE = 19,
    TC_FEAT_SP_AREA_5_1 = 20,
    TC_FEAT_SP_CENTROID = 21
} tc_feature_id;

/* Metadatos de entrada de una serie (flotantes o enteros de tiempo) */
typedef struct {
    const double *y;
    const double *x_f64;
    const int64_t *x_i64;
    int64_t n;
    int es_i64;
    int pre_invalida; /* Si 1, ya falló validación previa en Python */
} tc_serie_entrada;

/* Reporte por serie */
typedef struct {
    int64_t n_entrada;
    int64_t n_no_finitos;
    int64_t n_duplicados_exactos;
    int64_t n_casi_duplicados;
    int64_t n_final;
    double J_N;
    int32_t estado;
} tc_reporte_serie;

/* Registro de error en un feature */
typedef struct {
    int64_t serie;
    int32_t feature_idx;
    int32_t codigo;
} tc_registro_error;

/* Buffer dinámico tipado reutilizable dentro del workspace de un hilo */
typedef struct {
    void *ptr;
    int64_t cap_bytes;
} tc_buf;

/* Espacio de trabajo por hilo: sin estado global mutable */
typedef struct {
    /* Buffers de la serie preprocesada */
    tc_buf y_buf;
    tc_buf x_buf;
    int64_t n;
    double dt_ref;
    int64_t J;
    double sum_y2;

    /* Caché primaria de S-ACF para la serie actual (rho corregida y peso medio w̄) */
    tc_buf sacf_rho;
    tc_buf sacf_wbar;
    int64_t sacf_calc;
    double primer_cero_cache; /* < 0 si aún no calculado */
    double irregularidad_cache; /* < 0 si aún no calculada */

    /* Caché secundaria de S-ACF (p.ej. residuos de Wang o tauresrat) */
    tc_buf sacf2_rho;

    /* Caché de curvas de fluctuaciones (DFA y RSrange) */
    int fluct_calculado;
    int fluct_valido;
    int64_t fluct_n_taus;
    double fluct_taus[FLUCT_N_ESCALAS];
    double fluct_dfa[FLUCT_N_ESCALAS];
    double fluct_rs[FLUCT_N_ESCALAS];

    /* Caché de espectro Lomb-Scargle */
    int ls_calculado;
    int ls_tiene_inf;
    int64_t ls_len_S;
    int64_t ls_nfft;
    tc_buf ls_Sw;

    /* Buffers auxiliares reutilizables por ordenamiento, ventanas, QR, FFT, etc. */
    tc_buf tmp_d1;
    tc_buf tmp_d2;
    tc_buf tmp_d3;
    tc_buf tmp_d4;
    tc_buf tmp_d5;
    tc_buf tmp_i1;
    tc_buf tmp_i2;
    tc_buf tmp_i3;
    tc_buf tmp_c1;
    tc_buf tmp_c2;

    /* Bandera de cancelación compartida (opcional, puede ser NULL) */
    const volatile int *cancel_flag;
} tc_workspace;

/* --- Utilidades (tcatch_util.c) --- */
void tc_ws_init(tc_workspace *ws);
void tc_ws_reset_serie(tc_workspace *ws);
void tc_ws_compactar(tc_workspace *ws);
void tc_ws_liberar(tc_workspace *ws);
void *tc_asegurar_buf(tc_buf *b, int64_t count, size_t elem_size);
double tc_suma_pares(const double *a, int64_t n);

double tc_mediana_in_place(double *a, int64_t n);
double tc_mediana_copia(const double *a, int64_t n, tc_buf *scratch, int *err);
void tc_ordenar_dobles_asc(double *a, int64_t n);
int tc_ordenar_estable_xy(double *x, double *y, int64_t n, tc_buf *tmp_x, tc_buf *tmp_y);
int tc_ordenar_indices_por_valor_asc(const double *vals, int64_t *idx, int64_t n, tc_buf *tmp_idx);
int tc_simbolos_cuantiles(const double *v, int64_t n, int8_t *out_s, tc_buf *tmp_vals);

void tc_fenwick_add(int64_t *bit, int64_t n, int64_t idx1, int64_t delta);
int64_t tc_fenwick_kth(const int64_t *bit, int64_t n, int64_t k);

int tc_qr_residuos_wang(const double *x, const double *y, int64_t n, double t_kappa,
                        double *out_u, tc_buf *scratch_mat);
void tc_ifft_pow2(tc_complex *data, int64_t n);

int tc_es_feature_grilla(int feature_id);
const char *tc_nombre_feature(int feature_id);
const char *tc_codigo_error_tipo(int codigo);
const char *tc_codigo_error_mensaje(int codigo);

/* --- Preprocesamiento y estimador de costo (tcatch_preproc.c) --- */
double tc_estimar_costo_serie(const tc_serie_entrada *ent, int usa_grilla);
int tc_preprocesar_serie(tc_workspace *ws, const tc_serie_entrada *ent,
                         double tol_duplicados, tc_reporte_serie *rep, int *err_code);

/* --- S-ACF y utilidades de pares/ventanas (tcatch_sacf.c) --- */
int64_t tc_n_lags_sacf(const double *x, int64_t n, double dt_ref);
double tc_dt_ref(const double *x, int64_t n, tc_buf *scratch, int *err);
int tc_sacf_primaria_hasta(tc_workspace *ws, int64_t j_fin);
double tc_sacf_primaria_primer_cero(tc_workspace *ws, int *err);
int tc_sacf_serie_hasta(const double *y, const double *x, int64_t n, double dt_ref,
                        int64_t j_ini, int64_t j_fin, double sum_y2, double *out_rho,
                        double *out_wbar, const volatile int *cancel_flag);
double tc_irregularidad(tc_workspace *ws, int *err);
int64_t tc_pares_lag(const double *x, int64_t n, double k, double dt_ref,
                     int64_t *out_nu, double *out_w);
int tc_residuos_ventana(tc_workspace *ws, double n_espaciados,
                        double **out_r, double **out_xr, int64_t *out_nr);

/* --- Fluctuaciones (tcatch_fluct.c) --- */
double tc_feature_fluct_dfa(tc_workspace *ws, int *err);
double tc_feature_fluct_rsrange(tc_workspace *ws, int *err);

/* --- Lomb-Scargle (tcatch_lombscargle.c) --- */
double tc_feature_sp_area_5_1(tc_workspace *ws, int *err);
double tc_feature_sp_centroid(tc_workspace *ws, int *err);

/* --- Despachador de los 22 features (tcatch_features.c) --- */
double tc_calcular_feature(tc_workspace *ws, int feature_id, int *err_code);

#endif /* TCATCH_INTERNO_H */
