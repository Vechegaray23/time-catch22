#ifndef TCATCH_CONSTANTES_H
#define TCATCH_CONSTANTES_H

#include <math.h>
#include <stdint.h>

/* Única fuente de verdad de la versión del paquete */
#define TCATCH_VERSION "0.2.0"

/* Cantidad fija de features implementados */
#define TCATCH_NUM_FEATURES 22

/* Parámetros de preprocesamiento */
#ifndef MIN_OBSERVACIONES
#define MIN_OBSERVACIONES 2
#endif

#ifndef TOL_DUPLICADOS
#define TOL_DUPLICADOS 1e-3
#endif

#ifndef JN_AVISO
#define JN_AVISO 10
#endif

#ifndef JN_MAXIMO
#define JN_MAXIMO 1000
#endif

/* Parámetros del análisis de fluctuaciones en tiempo */
#ifndef FLUCT_N_ESCALAS
#define FLUCT_N_ESCALAS 50
#endif

#ifndef FLUCT_ESCALA_MIN
#define FLUCT_ESCALA_MIN 5
#endif

#ifndef FLUCT_TOPE_HUECOS
#define FLUCT_TOPE_HUECOS 3
#endif

#ifndef FLUCT_MIN_PUNTOS_VENTANA
#define FLUCT_MIN_PUNTOS_VENTANA 5
#endif

#ifndef FLUCT_COBERTURA_MIN
#define FLUCT_COBERTURA_MIN 0.5
#endif

#ifndef FLUCT_MIN_PUNTOS_RECTA
#define FLUCT_MIN_PUNTOS_RECTA 6
#endif

#ifndef FLUCT_MIN_ESCALAS
#define FLUCT_MIN_ESCALAS 12
#endif

#ifndef FLUCT_VALOR_CORTO
#define FLUCT_VALOR_CORTO NAN
#endif

#ifndef FLUCT_PERFIL_PONDERADO
#define FLUCT_PERFIL_PONDERADO 0
#endif

/* Extremos de la S-ACF (FirstMin, fmmi y PeriodicityWang): un mínimo o un pico
 * cuenta solo si su prominencia es al menos SACF_PROMINENCIA * I, con I la
 * irregularidad de la serie (mediana de 1 - w̄_j en los lags
 * 1 .. SACF_LAGS_IRREGULARIDAD). Con muestreo regular I = 0. */
#ifndef SACF_PROMINENCIA
#define SACF_PROMINENCIA 0.25
#endif

#ifndef SACF_LAGS_IRREGULARIDAD
#define SACF_LAGS_IRREGULARIDAD 40
#endif

/* Umbral de costo N * nfft para elegir Lomb-Scargle exacto frente a rápido */
#ifndef LS_MAX_EXACTO
#define LS_MAX_EXACTO INT64_C(20000000)
#endif

#endif /* TCATCH_CONSTANTES_H */
