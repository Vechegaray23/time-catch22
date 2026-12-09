/*
 * Adaptado de astropy.timeseries.periodograms.lombscargle (astropy 7.2.0)
 * bajo licencia BSD-3-Clause. Ver archivo THIRD_PARTY_LICENSES para el aviso
 * completo de copyright de Astropy Developers.
 *
 * Copyright (c) 2011-2024, Astropy Developers
 */

#include "tcatch_interno.h"

static int64_t bitceil_i64(int64_t n) {
    if (n <= 1) {
        return 1;
    }
    uint64_t v = (uint64_t)(n - 1);
    uint64_t r = 1;
    while (v > 0) {
        r <<= 1;
        v >>= 1;
    }
    return (int64_t)r;
}

static double lombscargle_exacto_freq(const double *x, const double *y, int64_t n,
                                      double YY_sum, double YY_mean, double freq) {
    double omega = 2.0 * M_PI * freq;

    /* Primera pasada: determinación del desplazamiento temporal tau */
    double S2 = 0.0;
    double C2 = 0.0;
    for (int64_t j = 0; j < n; ++j) {
        double wt = omega * x[j];
        double s = sin(wt);
        double c = cos(wt);
        S2 += 2.0 * s * c;
        C2 += 1.0 - 2.0 * s * s;
    }
    double tau = 0.5 * atan2(S2, C2) / omega;

    /* Segunda pasada: potencia estándar y escalamiento a "psd" */
    double YCtau = 0.0;
    double YStau = 0.0;
    double CCtau = 0.0;
    double SStau = 0.0;
    for (int64_t j = 0; j < n; ++j) {
        double wt = omega * (x[j] - tau);
        double s = sin(wt);
        double c = cos(wt);
        YCtau += y[j] * c;
        YStau += y[j] * s;
        CCtau += c * c;
        SStau += s * s;
    }

    double inv_n = 1.0 / (double)n;
    YCtau *= inv_n;
    YStau *= inv_n;
    CCtau *= inv_n;
    SStau *= inv_n;

    double pls = (YCtau * YCtau / CCtau + YStau * YStau / SStau) / YY_mean;
    return pls * (0.5 * YY_sum);
}

/* Sumas trigonométricas rápidas O(N log N) de Press y Rybicki (oversampling=5, Mfft=4) */
static int trig_sum_fast(const double *x, const double *h_arr, int64_t n,
                         double f0, double df, int64_t Nf, double freq_factor,
                         tc_complex *grid, int64_t Nfft_grid,
                         double *out_S, double *out_C) {
    double df_eff = df * freq_factor;
    double f0_eff = f0 * freq_factor;
    double t0 = x[0];

    memset(grid, 0, (size_t)Nfft_grid * sizeof(tc_complex));

    double escala_t = (double)Nfft_grid * df_eff;
    double grid_d = (double)Nfft_grid;

    for (int64_t j = 0; j < n; ++j) {
        double hv = h_arr[j];
        double h_re, h_im;
        if (f0_eff > 0.0) {
            double ang = 2.0 * M_PI * f0_eff * (x[j] - t0);
            h_re = hv * cos(ang);
            h_im = hv * sin(ang);
        } else {
            h_re = hv;
            h_im = 0.0;
        }

        double tnorm = fmod((x[j] - t0) * escala_t, grid_d);
        if (tnorm < 0.0) tnorm += grid_d;
        if (tnorm >= grid_d) tnorm -= grid_d;

        if (fmod(tnorm, 1.0) == 0.0) {
            int64_t idx = (int64_t)tnorm;
            if (idx >= Nfft_grid) idx %= Nfft_grid;
            grid[idx].re += h_re;
            grid[idx].im += h_im;
        } else {
            int64_t ilo = (int64_t)(tnorm - 2.0);
            if (ilo < 0) ilo = 0;
            if (ilo > Nfft_grid - 4) ilo = Nfft_grid - 4;

            double p0 = tnorm - (double)ilo;
            double p1 = tnorm - (double)(ilo + 1);
            double p2 = tnorm - (double)(ilo + 2);
            double p3 = tnorm - (double)(ilo + 3);
            double prod = p0 * p1 * p2 * p3;
            double num_re = h_re * prod;
            double num_im = h_im * prod;

            double d3 = 6.0 * p3;
            double d2 = -2.0 * p2;
            double d1 = 2.0 * p1;
            double d0 = -6.0 * p0;

            grid[ilo + 3].re += num_re / d3;
            grid[ilo + 3].im += num_im / d3;
            grid[ilo + 2].re += num_re / d2;
            grid[ilo + 2].im += num_im / d2;
            grid[ilo + 1].re += num_re / d1;
            grid[ilo + 1].im += num_im / d1;
            grid[ilo + 0].re += num_re / d0;
            grid[ilo + 0].im += num_im / d0;
        }
    }

    tc_ifft_pow2(grid, Nfft_grid);

    for (int64_t k = 0; k < Nf; ++k) {
        double g_re = grid[k].re;
        double g_im = grid[k].im;
        if (t0 != 0.0) {
            double fk = f0_eff + (double)k * df_eff;
            double ang = 2.0 * M_PI * t0 * fk;
            double c = cos(ang);
            double s = sin(ang);
            double r_re = g_re * c - g_im * s;
            double r_im = g_re * s + g_im * c;
            g_re = r_re;
            g_im = r_im;
        }
        out_C[k] = grid_d * g_re;
        out_S[k] = grid_d * g_im;
    }

    return TC_ERR_OK;
}

static int asegurar_espectro_ls(tc_workspace *ws) {
    if (ws->ls_calculado) {
        return TC_ERR_OK;
    }

    int64_t n = ws->n;
    const double *x = (const double *)ws->x_buf.ptr;
    const double *y = (const double *)ws->y_buf.ptr;
    double dt_ref = ws->dt_ref;
    int64_t J = ws->J;

    int64_t nfft = bitceil_i64(J);
    int64_t Nf = nfft / 2;
    if (Nf <= 0) {
        return TC_ERR_RANGO_INVALIDO;
    }
    int64_t len_S = Nf + 1;

    double *Sw = (double *)tc_asegurar_buf(&ws->ls_Sw, len_S, sizeof(double));
    double *psd = (double *)tc_asegurar_buf(&ws->tmp_d1, Nf, sizeof(double));
    if (Sw == NULL || psd == NULL) {
        return TC_ERR_MEMORIA;
    }

    double YY_sum = ws->sum_y2;
    double YY_mean = YY_sum / (double)n;
    double f0 = 1.0 / ((double)nfft * dt_ref);
    double df = f0;

    int usar_exacto = (n <= LS_MAX_EXACTO / nfft);
    if (usar_exacto) {
        for (int64_t i = 0; i < Nf; ++i) {
            if (ws->cancel_flag != NULL && (i & 255) == 0 && *ws->cancel_flag) {
                return TC_ERR_CANCELADO;
            }
            double freq = (double)(i + 1) * df;
            psd[i] = lombscargle_exacto_freq(x, y, n, YY_sum, YY_mean, freq);
        }
    } else {
        /* Método rápido de Press y Rybicki + reparación exacta en Nyquist y fallos */
        if (Nf > INT64_MAX / 5) {
            return TC_ERR_MEMORIA;
        }
        int64_t Nfft_grid = bitceil_i64(Nf * 5);

        double *wy = (double *)tc_asegurar_buf(&ws->tmp_d2, n, sizeof(double));
        double *w_only = (double *)tc_asegurar_buf(&ws->tmp_d3, n, sizeof(double));
        double *Sh = (double *)tc_asegurar_buf(&ws->tmp_d4, Nf, sizeof(double));
        double *Ch = (double *)tc_asegurar_buf(&ws->tmp_d5, Nf, sizeof(double));
        tc_complex *grid = (tc_complex *)tc_asegurar_buf(&ws->tmp_c1, Nfft_grid, sizeof(tc_complex));
        double *S2 = (double *)tc_asegurar_buf(&ws->sacf2_rho, Nf, sizeof(double));
        double *C2 = (double *)tc_asegurar_buf(&ws->tmp_c2, Nf, sizeof(double)); /* Nf doubles caben en Nf tc_complex */
        if (wy == NULL || w_only == NULL || Sh == NULL || Ch == NULL ||
            grid == NULL || S2 == NULL || C2 == NULL) {
            return TC_ERR_MEMORIA;
        }

        double w_norm = 1.0 / (double)n;
        for (int64_t j = 0; j < n; ++j) {
            w_only[j] = w_norm;
            wy[j] = w_norm * y[j];
        }

        trig_sum_fast(x, wy, n, f0, df, Nf, 1.0, grid, Nfft_grid, Sh, Ch);
        if (ws->cancel_flag != NULL && *ws->cancel_flag) {
            return TC_ERR_CANCELADO;
        }
        trig_sum_fast(x, w_only, n, f0, df, Nf, 2.0, grid, Nfft_grid, S2, C2);
        if (ws->cancel_flag != NULL && *ws->cancel_flag) {
            return TC_ERR_CANCELADO;
        }

        double escala_psd = 0.5 * (double)n;
        for (int64_t k = 0; k < Nf; ++k) {
            double tan2 = S2[k] / C2[k];
            double denom = sqrt(1.0 + tan2 * tan2);
            double S2w = tan2 / denom;
            double C2w = 1.0 / denom;
            double Cw = sqrt(0.5) * sqrt(1.0 + C2w);
            double sgn = (S2w > 0.0) ? 1.0 : ((S2w < 0.0) ? -1.0 : S2w);
            double Sw_t = sqrt(0.5) * sgn * sqrt(1.0 - C2w);

            double YC = Ch[k] * Cw + Sh[k] * Sw_t;
            double YS = Sh[k] * Cw - Ch[k] * Sw_t;
            double CC = 0.5 * (1.0 + C2[k] * C2w + S2[k] * S2w);
            double SS = 0.5 * (1.0 - C2[k] * C2w - S2[k] * S2w);

            double pwr = YC * YC / CC + YS * YS / SS;
            psd[k] = pwr * escala_psd;
        }

        /* Reparación exacta en Nyquist y en toda frecuencia no finita o negativa */
        for (int64_t k = 0; k < Nf; ++k) {
            if (k == Nf - 1 || !isfinite(psd[k]) || psd[k] < 0.0) {
                if (ws->cancel_flag != NULL && *ws->cancel_flag) {
                    return TC_ERR_CANCELADO;
                }
                double freq = (double)(k + 1) * df;
                psd[k] = lombscargle_exacto_freq(x, y, n, YY_sum, YY_mean, freq);
            }
        }
    }

    int tiene_inf = 0;
    double inv_twopi = 1.0 / (2.0 * M_PI);
    Sw[0] = 0.0;
    for (int64_t m = 1; m < Nf; ++m) {
        double p = psd[m - 1];
        if (p < 0.0) {
            p = 0.0;
        }
        double v = (2.0 * p) * inv_twopi;
        if (isinf(v)) {
            tiene_inf = 1;
        }
        Sw[m] = v;
    }
    {
        double p = psd[Nf - 1];
        if (p < 0.0) {
            p = 0.0;
        }
        double v = p * inv_twopi;
        if (isinf(v)) {
            tiene_inf = 1;
        }
        Sw[Nf] = v;
    }

    ws->ls_calculado = 1;
    ws->ls_tiene_inf = tiene_inf;
    ws->ls_len_S = len_S;
    ws->ls_nfft = nfft;
    return TC_ERR_OK;
}

double tc_feature_sp_area_5_1(tc_workspace *ws, int *err) {
    int rc = asegurar_espectro_ls(ws);
    if (rc != TC_ERR_OK) {
        *err = rc;
        return NAN;
    }
    if (ws->ls_tiene_inf) {
        return 0.0;
    }
    const double *Sw = (const double *)ws->ls_Sw.ptr;
    double dw = (2.0 * M_PI) / (double)ws->ls_nfft;
    int64_t lim = ws->ls_len_S / 5;
    double suma = 0.0;
    for (int64_t i = 0; i < lim; ++i) {
        suma += Sw[i];
    }
    return suma * dw;
}

double tc_feature_sp_centroid(tc_workspace *ws, int *err) {
    int rc = asegurar_espectro_ls(ws);
    if (rc != TC_ERR_OK) {
        *err = rc;
        return NAN;
    }
    if (ws->ls_tiene_inf) {
        return 0.0;
    }
    const double *Sw = (const double *)ws->ls_Sw.ptr;
    int64_t len_S = ws->ls_len_S;
    double total = 0.0;
    for (int64_t i = 0; i < len_S; ++i) {
        total += Sw[i];
    }
    double mitad = total * 0.5;
    double acum = 0.0;
    int64_t idx = 0;
    for (int64_t i = 0; i < len_S; ++i) {
        acum += Sw[i];
        if (acum > mitad) {
            idx = i;
            break;
        }
    }
    return (2.0 * M_PI * (double)idx) / (double)ws->ls_nfft;
}
