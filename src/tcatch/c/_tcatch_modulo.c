#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <pythread.h>

#include "tcatch_interno.h"

/* ---------- Gestión de errores por hilo dentro de un lote ---------- */

typedef struct {
    tc_registro_error *items;
    int64_t count;
    int64_t cap;
} tc_err_vec;

static int err_vec_push(tc_err_vec *v, int64_t serie, int32_t feat_pos, int32_t codigo) {
    if (v->count >= v->cap) {
        int64_t new_cap = (v->cap == 0) ? 16 : (v->cap * 2);
        tc_registro_error *np = (tc_registro_error *)realloc(
            v->items, (size_t)new_cap * sizeof(tc_registro_error));
        if (np == NULL) {
            return 0;
        }
        v->items = np;
        v->cap = new_cap;
    }
    v->items[v->count].serie = serie;
    v->items[v->count].feature_idx = feat_pos;
    v->items[v->count].codigo = codigo;
    v->count++;
    return 1;
}

typedef struct {
    int64_t serie;
    double costo;
} tc_orden_item;

static int cmp_orden_desc(const void *a, const void *b) {
    const tc_orden_item *oa = (const tc_orden_item *)a;
    const tc_orden_item *ob = (const tc_orden_item *)b;
    if (oa->costo > ob->costo) return -1;
    if (oa->costo < ob->costo) return 1;
    if (oa->serie < ob->serie) return -1;
    if (oa->serie > ob->serie) return 1;
    return 0;
}

static int cmp_err_registro(const void *a, const void *b) {
    const tc_registro_error *ea = (const tc_registro_error *)a;
    const tc_registro_error *eb = (const tc_registro_error *)b;
    if (ea->serie < eb->serie) return -1;
    if (ea->serie > eb->serie) return 1;
    if (ea->feature_idx < eb->feature_idx) return -1;
    if (ea->feature_idx > eb->feature_idx) return 1;
    return 0;
}

/* ---------- Contexto completo de ejecución de un lote ---------- */

typedef struct {
    int64_t n_series;
    int64_t n_req;
    int32_t *req_feat_ids;   /* longitud n_req: id canónico 0..21 */
    double **out_ptrs;       /* longitud n_req: puntero al buffer float64[n_series] */
    PyObject **out_objs;     /* referencias a los arrays NumPy de salida */

    /* Entradas de lista (buffers PEP 3118) o planas */
    int es_plano;
    tc_serie_entrada *entradas;
    Py_buffer *y_views;
    Py_buffer *x_views;
    int64_t n_views;
    Py_buffer y_plano_view;
    Py_buffer x_plano_view;
    Py_buffer largos_view;
    int tiene_plano_views;

    /* Planificación dinámica de mayor a menor costo */
    tc_orden_item *orden;
    int64_t cursor;
    PyThread_type_lock lock;
    volatile int cancelado;

    /* Parámetros */
    double tol_duplicados;
    int con_reporte;
    int usa_grilla;

    /* Reporte y conteos agregados */
    tc_reporte_serie *reportes;
    int n_workers_max;
    tc_err_vec *err_vecs;
    int64_t next_worker_id;
    int64_t total_aviso;
    int64_t total_motivo;
    int64_t total_errores;
} tc_lote_ctx;

static void liberar_lote_ctx(tc_lote_ctx *ctx) {
    if (ctx == NULL) return;

    if (ctx->y_views != NULL) {
        for (int64_t i = 0; i < ctx->n_views; ++i) {
            if (ctx->y_views[i].obj != NULL) {
                PyBuffer_Release(&ctx->y_views[i]);
            }
        }
        free(ctx->y_views);
    }
    if (ctx->x_views != NULL) {
        for (int64_t i = 0; i < ctx->n_views; ++i) {
            if (ctx->x_views[i].obj != NULL) {
                PyBuffer_Release(&ctx->x_views[i]);
            }
        }
        free(ctx->x_views);
    }
    if (ctx->tiene_plano_views) {
        if (ctx->y_plano_view.obj != NULL) PyBuffer_Release(&ctx->y_plano_view);
        if (ctx->x_plano_view.obj != NULL) PyBuffer_Release(&ctx->x_plano_view);
        if (ctx->largos_view.obj != NULL) PyBuffer_Release(&ctx->largos_view);
    }
    if (ctx->out_objs != NULL) {
        for (int64_t k = 0; k < ctx->n_req; ++k) {
            Py_XDECREF(ctx->out_objs[k]);
        }
        free(ctx->out_objs);
    }
    free(ctx->req_feat_ids);
    free(ctx->out_ptrs);
    free(ctx->entradas);
    free(ctx->orden);
    free(ctx->reportes);
    if (ctx->err_vecs != NULL) {
        for (int w = 0; w < ctx->n_workers_max; ++w) {
            free(ctx->err_vecs[w].items);
        }
        free(ctx->err_vecs);
    }
    if (ctx->lock != NULL) {
        PyThread_free_lock(ctx->lock);
    }
    free(ctx);
}

static void destructor_capsula(PyObject *cap) {
    tc_lote_ctx *ctx = (tc_lote_ctx *)PyCapsule_GetPointer(cap, "tcatch.lote_ctx");
    liberar_lote_ctx(ctx);
}

/* Procesa una sola serie dentro del espacio de trabajo dado (sin GIL) */
static void procesar_una_serie(tc_lote_ctx *ctx, tc_workspace *ws, int worker_id,
                               int64_t s_idx, int64_t *loc_aviso, int64_t *loc_motivo,
                               int64_t *loc_errores) {
    const tc_serie_entrada *ent = &ctx->entradas[s_idx];
    if (ent->pre_invalida) {
        /* Ya contabilizada y marcada en Python antes de lanzar el lote */
        return;
    }

    tc_reporte_serie rep_local;
    tc_reporte_serie *rep = ctx->con_reporte ? &ctx->reportes[s_idx] : &rep_local;
    int err_code = TC_ERR_OK;

    int ok = tc_preprocesar_serie(ws, ent, ctx->tol_duplicados, rep, &err_code);
    if (!ok) {
        if (err_code != TC_ERR_OK) {
            /* Error interno en preprocesamiento (ej. RAM o rango inválido tras normalizar) */
            for (int64_t k = 0; k < ctx->n_req; ++k) {
                (*loc_errores)++;
                if (ctx->con_reporte) {
                    err_vec_push(&ctx->err_vecs[worker_id], s_idx, (int32_t)k, err_code);
                }
            }
            if (rep->estado == TC_SERIE_OMITIR_GRILLA) {
                (*loc_motivo)++;
            }
            return;
        }
        /* Serie inválida normal (menos de MIN_OBSERVACIONES o constante) */
        (*loc_motivo)++;
        return;
    }

    int omitir_grilla = (rep->estado == TC_SERIE_OMITIR_GRILLA);
    if (omitir_grilla) {
        (*loc_motivo)++;
    } else if (rep->estado == TC_SERIE_AVISO_JN) {
        (*loc_aviso)++;
    }

    for (int64_t k = 0; k < ctx->n_req; ++k) {
        if (ctx->cancelado) {
            break;
        }
        int fid = ctx->req_feat_ids[k];
        if (omitir_grilla && tc_es_feature_grilla(fid)) {
            continue;
        }
        int ferr = TC_ERR_OK;
        double val = tc_calcular_feature(ws, fid, &ferr);
        if (ferr == TC_ERR_CANCELADO) {
            break;
        }
        if (ferr != TC_ERR_OK) {
            ctx->out_ptrs[k][s_idx] = NAN;
            (*loc_errores)++;
            if (ctx->con_reporte) {
                err_vec_push(&ctx->err_vecs[worker_id], s_idx, (int32_t)k, ferr);
            }
        } else {
            ctx->out_ptrs[k][s_idx] = val;
        }
    }

    /* Compacta buffers si esta serie requirió un pico muy grande de memoria */
    if (ent->n > TC_POOL_MAX_ELEMENTOS || ws->J > TC_POOL_MAX_ELEMENTOS) {
        tc_ws_compactar(ws);
    }
}

/* Ejecuta el bucle de un trabajador sin GIL hasta vaciar la cola o cancelar */
static void ejecutar_bucle_trabajador(tc_lote_ctx *ctx, int check_signals_en_unico) {
    tc_workspace ws;
    tc_ws_init(&ws);
    ws.cancel_flag = &ctx->cancelado;

    int worker_id = 0;
    if (ctx->lock != NULL) {
        PyThread_acquire_lock(ctx->lock, WAIT_LOCK);
        worker_id = (int)(ctx->next_worker_id++);
        PyThread_release_lock(ctx->lock);
    }
    if (worker_id >= ctx->n_workers_max) {
        worker_id = ctx->n_workers_max - 1;
    }

    int64_t loc_aviso = 0;
    int64_t loc_motivo = 0;
    int64_t loc_errores = 0;
    int64_t ops_desde_signal = 0;

    for (;;) {
        if (ctx->cancelado) {
            break;
        }

        int64_t ini = 0;
        int64_t fin = 0;

        if (ctx->lock != NULL) {
            PyThread_acquire_lock(ctx->lock, WAIT_LOCK);
            if (!ctx->cancelado && ctx->cursor < ctx->n_series) {
                ini = ctx->cursor;
                double c0 = ctx->orden[ini].costo;
                int64_t chunk = (c0 >= 50000.0) ? 1 : 64;
                fin = ini + chunk;
                if (fin > ctx->n_series) fin = ctx->n_series;
                ctx->cursor = fin;
            }
            PyThread_release_lock(ctx->lock);
        } else {
            if (ctx->cursor < ctx->n_series) {
                ini = ctx->cursor;
                double c0 = ctx->orden[ini].costo;
                int64_t chunk = (c0 >= 50000.0) ? 1 : 256;
                fin = ini + chunk;
                if (fin > ctx->n_series) fin = ctx->n_series;
                ctx->cursor = fin;
            }
        }

        if (ini >= fin) {
            break;
        }

        for (int64_t pos = ini; pos < fin; ++pos) {
            if (ctx->cancelado) {
                break;
            }
            int64_t s_idx = ctx->orden[pos].serie;
            procesar_una_serie(ctx, &ws, worker_id, s_idx,
                               &loc_aviso, &loc_motivo, &loc_errores);

            if (check_signals_en_unico) {
                ops_desde_signal += (ctx->entradas[s_idx].n > 0 ? ctx->entradas[s_idx].n : 1);
                if (ops_desde_signal >= 20000 || ctx->orden[pos].costo >= 50000.0) {
                    ops_desde_signal = 0;
                    PyGILState_STATE gstate = PyGILState_Ensure();
                    int sig = PyErr_CheckSignals();
                    PyGILState_Release(gstate);
                    if (sig != 0) {
                        ctx->cancelado = 1;
                        break;
                    }
                }
            }
        }
    }

    tc_ws_liberar(&ws);

    if (ctx->lock != NULL) {
        PyThread_acquire_lock(ctx->lock, WAIT_LOCK);
        ctx->total_aviso += loc_aviso;
        ctx->total_motivo += loc_motivo;
        ctx->total_errores += loc_errores;
        PyThread_release_lock(ctx->lock);
    } else {
        ctx->total_aviso += loc_aviso;
        ctx->total_motivo += loc_motivo;
        ctx->total_errores += loc_errores;
    }
}

/* ---------- Constructores de contexto desde Python ---------- */

static int inicializar_plan_y_salidas(tc_lote_ctx *ctx, PyObject *feat_ids_seq,
                                        PyObject *out_arrays_seq, int n_hilos) {
    Py_ssize_t n_req_py = PySequence_Size(feat_ids_seq);
    Py_ssize_t n_out_py = PySequence_Size(out_arrays_seq);
    if (n_req_py < 0 || n_out_py < 0 || n_req_py != n_out_py) {
        PyErr_SetString(PyExc_ValueError, "feat_ids y out_arrays deben tener el mismo largo");
        return -1;
    }

    ctx->n_req = (int64_t)n_req_py;
    if (ctx->n_req > 0) {
        ctx->req_feat_ids = (int32_t *)malloc((size_t)ctx->n_req * sizeof(int32_t));
        ctx->out_ptrs = (double **)malloc((size_t)ctx->n_req * sizeof(double *));
        ctx->out_objs = (PyObject **)calloc((size_t)ctx->n_req, sizeof(PyObject *));
        if (!ctx->req_feat_ids || !ctx->out_ptrs || !ctx->out_objs) {
            PyErr_NoMemory();
            return -1;
        }
    }

    ctx->usa_grilla = 0;
    for (Py_ssize_t k = 0; k < n_req_py; ++k) {
        PyObject *fid_obj = PySequence_GetItem(feat_ids_seq, k);
        PyObject *arr_obj = PySequence_GetItem(out_arrays_seq, k);
        if (!fid_obj || !arr_obj) {
            Py_XDECREF(fid_obj);
            Py_XDECREF(arr_obj);
            return -1;
        }
        long fid = PyLong_AsLong(fid_obj);
        Py_DECREF(fid_obj);
        if (PyErr_Occurred() || fid < 0 || fid >= TCATCH_NUM_FEATURES) {
            Py_DECREF(arr_obj);
            PyErr_SetString(PyExc_ValueError, "identificador de feature inválido");
            return -1;
        }
        ctx->req_feat_ids[k] = (int32_t)fid;
        if (tc_es_feature_grilla((int)fid)) {
            ctx->usa_grilla = 1;
        }

        Py_buffer view;
        if (PyObject_GetBuffer(arr_obj, &view, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS) != 0) {
            Py_DECREF(arr_obj);
            return -1;
        }
        if (view.ndim != 1 || view.itemsize != (Py_ssize_t)sizeof(double) ||
            view.shape[0] != (Py_ssize_t)ctx->n_series) {
            PyBuffer_Release(&view);
            Py_DECREF(arr_obj);
            PyErr_SetString(PyExc_ValueError, "array de salida con forma o tipo inválido");
            return -1;
        }
        ctx->out_ptrs[k] = (double *)view.buf;
        PyBuffer_Release(&view);
        /* Conservamos referencia fuerte al array mientras viva la cápsula */
        ctx->out_objs[k] = arr_obj;
    }

    if (ctx->con_reporte && ctx->n_series > 0) {
        ctx->reportes = (tc_reporte_serie *)calloc((size_t)ctx->n_series, sizeof(tc_reporte_serie));
        if (!ctx->reportes) {
            PyErr_NoMemory();
            return -1;
        }
    }

    ctx->n_workers_max = (n_hilos > 1) ? n_hilos : 1;
    ctx->err_vecs = (tc_err_vec *)calloc((size_t)ctx->n_workers_max, sizeof(tc_err_vec));
    if (!ctx->err_vecs) {
        PyErr_NoMemory();
        return -1;
    }

    if (n_hilos > 1) {
        ctx->lock = PyThread_allocate_lock();
        if (ctx->lock == NULL) {
            PyErr_SetString(PyExc_RuntimeError, "no se pudo crear el cerrojo de hilos");
            return -1;
        }
    }

    if (ctx->n_series > 0) {
        ctx->orden = (tc_orden_item *)malloc((size_t)ctx->n_series * sizeof(tc_orden_item));
        if (!ctx->orden) {
            PyErr_NoMemory();
            return -1;
        }
        for (int64_t i = 0; i < ctx->n_series; ++i) {
            ctx->orden[i].serie = i;
            ctx->orden[i].costo = tc_estimar_costo_serie(&ctx->entradas[i], ctx->usa_grilla);
        }
        qsort(ctx->orden, (size_t)ctx->n_series, sizeof(tc_orden_item), cmp_orden_desc);
    }

    return 0;
}

/* crear_lote_lista(y_arrs, x_arrs, pre_invalidas, feat_ids, out_arrays, tol_dup, con_reporte, n_hilos) */
static PyObject *py_crear_lote_lista(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *y_list, *x_list, *pre_inv_list, *feat_ids, *out_arrays;
    double tol_dup;
    int con_reporte, n_hilos;

    if (!PyArg_ParseTuple(args, "OOOOOdpi",
                          &y_list, &x_list, &pre_inv_list, &feat_ids, &out_arrays,
                          &tol_dup, &con_reporte, &n_hilos)) {
        return NULL;
    }

    Py_ssize_t n_series_py = PyList_Size(y_list);
    if (n_series_py < 0) return NULL;

    tc_lote_ctx *ctx = (tc_lote_ctx *)calloc(1, sizeof(tc_lote_ctx));
    if (!ctx) return PyErr_NoMemory();

    ctx->n_series = (int64_t)n_series_py;
    ctx->tol_duplicados = tol_dup;
    ctx->con_reporte = con_reporte ? 1 : 0;
    ctx->es_plano = 0;

    if (n_series_py > 0) {
        ctx->entradas = (tc_serie_entrada *)calloc((size_t)n_series_py, sizeof(tc_serie_entrada));
        ctx->y_views = (Py_buffer *)calloc((size_t)n_series_py, sizeof(Py_buffer));
        ctx->x_views = (Py_buffer *)calloc((size_t)n_series_py, sizeof(Py_buffer));
        if (!ctx->entradas || !ctx->y_views || !ctx->x_views) {
            liberar_lote_ctx(ctx);
            return PyErr_NoMemory();
        }
        ctx->n_views = (int64_t)n_series_py;

        for (Py_ssize_t i = 0; i < n_series_py; ++i) {
            int pre_inv = PyObject_IsTrue(PyList_GET_ITEM(pre_inv_list, i));
            if (pre_inv < 0) {
                liberar_lote_ctx(ctx);
                return NULL;
            }
            if (pre_inv) {
                ctx->entradas[i].pre_invalida = 1;
                continue;
            }

            PyObject *yo = PyList_GET_ITEM(y_list, i);
            PyObject *xo = PyList_GET_ITEM(x_list, i);
            if (PyObject_GetBuffer(yo, &ctx->y_views[i], PyBUF_SIMPLE | PyBUF_FORMAT) != 0) {
                liberar_lote_ctx(ctx);
                return NULL;
            }
            if (PyObject_GetBuffer(xo, &ctx->x_views[i], PyBUF_SIMPLE | PyBUF_FORMAT) != 0) {
                liberar_lote_ctx(ctx);
                return NULL;
            }

            Py_ssize_t ny = ctx->y_views[i].len / (Py_ssize_t)sizeof(double);
            Py_ssize_t nx_bytes = ctx->x_views[i].len;
            const char *xfmt = ctx->x_views[i].format;
            int es_i64 = (xfmt != NULL && (xfmt[0] == 'q' || xfmt[0] == 'l' || xfmt[0] == 'L'))
                         && (ctx->x_views[i].itemsize == (Py_ssize_t)sizeof(int64_t));
            /* Verificación estricta de tamaño de ítem: float64 vs int64 */
            if (ctx->x_views[i].itemsize == (Py_ssize_t)sizeof(int64_t) &&
                xfmt != NULL && (strcmp(xfmt, "q") == 0 || strcmp(xfmt, "l") == 0)) {
                es_i64 = 1;
            } else {
                es_i64 = 0;
            }

            ctx->entradas[i].y = (const double *)ctx->y_views[i].buf;
            ctx->entradas[i].n = (int64_t)ny;
            ctx->entradas[i].es_i64 = es_i64;
            if (es_i64) {
                ctx->entradas[i].x_i64 = (const int64_t *)ctx->x_views[i].buf;
                if (nx_bytes != ny * (Py_ssize_t)sizeof(int64_t)) {
                    liberar_lote_ctx(ctx);
                    PyErr_SetString(PyExc_ValueError, "tamaño incompatible en buffer x_i64");
                    return NULL;
                }
            } else {
                ctx->entradas[i].x_f64 = (const double *)ctx->x_views[i].buf;
                if (nx_bytes != ny * (Py_ssize_t)sizeof(double)) {
                    liberar_lote_ctx(ctx);
                    PyErr_SetString(PyExc_ValueError, "tamaño incompatible en buffer x_f64");
                    return NULL;
                }
            }
        }
    }

    if (inicializar_plan_y_salidas(ctx, feat_ids, out_arrays, n_hilos) != 0) {
        liberar_lote_ctx(ctx);
        return NULL;
    }

    PyObject *cap = PyCapsule_New(ctx, "tcatch.lote_ctx", destructor_capsula);
    if (!cap) {
        liberar_lote_ctx(ctx);
        return NULL;
    }
    return cap;
}

/* crear_lote_plano(y_plano, x_plano, largos, x_es_i64, feat_ids, out_arrays, tol_dup, con_reporte, n_hilos) */
static PyObject *py_crear_lote_plano(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *y_obj, *x_obj, *largos_obj, *feat_ids, *out_arrays;
    int x_es_i64, con_reporte, n_hilos;
    double tol_dup;

    if (!PyArg_ParseTuple(args, "OOOpOOdpi",
                          &y_obj, &x_obj, &largos_obj, &x_es_i64,
                          &feat_ids, &out_arrays, &tol_dup, &con_reporte, &n_hilos)) {
        return NULL;
    }

    tc_lote_ctx *ctx = (tc_lote_ctx *)calloc(1, sizeof(tc_lote_ctx));
    if (!ctx) return PyErr_NoMemory();

    ctx->es_plano = 1;
    ctx->tol_duplicados = tol_dup;
    ctx->con_reporte = con_reporte ? 1 : 0;

    if (PyObject_GetBuffer(y_obj, &ctx->y_plano_view, PyBUF_C_CONTIGUOUS) != 0 ||
        PyObject_GetBuffer(x_obj, &ctx->x_plano_view, PyBUF_C_CONTIGUOUS) != 0 ||
        PyObject_GetBuffer(largos_obj, &ctx->largos_view, PyBUF_C_CONTIGUOUS) != 0) {
        ctx->tiene_plano_views = 1;
        liberar_lote_ctx(ctx);
        return NULL;
    }
    ctx->tiene_plano_views = 1;

    if (ctx->y_plano_view.ndim != 1 || ctx->x_plano_view.ndim != 1 || ctx->largos_view.ndim != 1) {
        liberar_lote_ctx(ctx);
        PyErr_SetString(PyExc_ValueError, "y_plano, x_plano y largos deben ser arreglos 1-D");
        return NULL;
    }
    Py_ssize_t nx_elem_sz = x_es_i64 ? (Py_ssize_t)sizeof(int64_t) : (Py_ssize_t)sizeof(double);
    if (ctx->y_plano_view.itemsize != (Py_ssize_t)sizeof(double) ||
        ctx->x_plano_view.itemsize != nx_elem_sz ||
        ctx->largos_view.itemsize != (Py_ssize_t)sizeof(int64_t)) {
        liberar_lote_ctx(ctx);
        PyErr_SetString(PyExc_ValueError, "tipo o tamaño de elemento inesperado en entrada plana");
        return NULL;
    }

    Py_ssize_t ny_tot = ctx->y_plano_view.len / (Py_ssize_t)sizeof(double);
    Py_ssize_t nx_tot = ctx->x_plano_view.len / nx_elem_sz;
    if (ny_tot != nx_tot) {
        liberar_lote_ctx(ctx);
        PyErr_Format(PyExc_ValueError,
                     "y_plano y x_plano tienen distinto largo (%zd y %zd)", ny_tot, nx_tot);
        return NULL;
    }

    Py_ssize_t n_series_py = ctx->largos_view.len / (Py_ssize_t)sizeof(int64_t);
    ctx->n_series = (int64_t)n_series_py;

    const double *yp = (const double *)ctx->y_plano_view.buf;
    const double *xp_f64 = x_es_i64 ? NULL : (const double *)ctx->x_plano_view.buf;
    const int64_t *xp_i64 = x_es_i64 ? (const int64_t *)ctx->x_plano_view.buf : NULL;
    const int64_t *largos = (const int64_t *)ctx->largos_view.buf;

    if (n_series_py > 0) {
        ctx->entradas = (tc_serie_entrada *)calloc((size_t)n_series_py, sizeof(tc_serie_entrada));
        if (!ctx->entradas) {
            liberar_lote_ctx(ctx);
            return PyErr_NoMemory();
        }
        int64_t offset = 0;
        for (Py_ssize_t i = 0; i < n_series_py; ++i) {
            int64_t li = largos[i];
            if (li < 0 || offset + li > (int64_t)ny_tot) {
                liberar_lote_ctx(ctx);
                PyErr_SetString(PyExc_ValueError,
                                "largos contiene valores negativos o excede el largo de y_plano");
                return NULL;
            }
            ctx->entradas[i].y = yp + offset;
            ctx->entradas[i].n = li;
            ctx->entradas[i].es_i64 = x_es_i64 ? 1 : 0;
            if (x_es_i64) {
                ctx->entradas[i].x_i64 = xp_i64 + offset;
            } else {
                ctx->entradas[i].x_f64 = xp_f64 + offset;
            }
            offset += li;
        }
        if (offset != (int64_t)ny_tot) {
            liberar_lote_ctx(ctx);
            PyErr_Format(PyExc_ValueError,
                         "la suma de largos (%lld) no coincide con el largo de y_plano (%zd)",
                         (long long)offset, ny_tot);
            return NULL;
        }
    } else if (ny_tot != 0) {
        liberar_lote_ctx(ctx);
        PyErr_SetString(PyExc_ValueError,
                        "largos vacío pero y_plano no está vacío");
        return NULL;
    }

    if (inicializar_plan_y_salidas(ctx, feat_ids, out_arrays, n_hilos) != 0) {
        liberar_lote_ctx(ctx);
        return NULL;
    }

    PyObject *cap = PyCapsule_New(ctx, "tcatch.lote_ctx", destructor_capsula);
    if (!cap) {
        liberar_lote_ctx(ctx);
        return NULL;
    }
    return cap;
}

static PyObject *py_trabajar_lote(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *cap;
    int es_unico = 0;
    if (!PyArg_ParseTuple(args, "O|p", &cap, &es_unico)) {
        return NULL;
    }
    tc_lote_ctx *ctx = (tc_lote_ctx *)PyCapsule_GetPointer(cap, "tcatch.lote_ctx");
    if (ctx == NULL) {
        return NULL;
    }

    Py_BEGIN_ALLOW_THREADS
    ejecutar_bucle_trabajador(ctx, es_unico ? 1 : 0);
    Py_END_ALLOW_THREADS

    if (es_unico && ctx->cancelado) {
        /* Si PyErr_CheckSignals ya dejó KeyboardInterrupt, se propaga; si no, lo aseguramos */
        if (!PyErr_Occurred()) {
            PyErr_SetNone(PyExc_KeyboardInterrupt);
        }
        return NULL;
    }
    Py_RETURN_NONE;
}

static PyObject *py_cancelar_lote(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *cap;
    if (!PyArg_ParseTuple(args, "O", &cap)) {
        return NULL;
    }
    tc_lote_ctx *ctx = (tc_lote_ctx *)PyCapsule_GetPointer(cap, "tcatch.lote_ctx");
    if (ctx == NULL) {
        return NULL;
    }
    ctx->cancelado = 1;
    Py_RETURN_NONE;
}

static PyObject *py_obtener_resumen(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *cap;
    if (!PyArg_ParseTuple(args, "O", &cap)) {
        return NULL;
    }
    tc_lote_ctx *ctx = (tc_lote_ctx *)PyCapsule_GetPointer(cap, "tcatch.lote_ctx");
    if (ctx == NULL) {
        return NULL;
    }
    return Py_BuildValue("(LLL)",
                         (long long)ctx->total_aviso,
                         (long long)ctx->total_motivo,
                         (long long)ctx->total_errores);
}

static PyObject *py_obtener_reporte(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *cap;
    if (!PyArg_ParseTuple(args, "O", &cap)) {
        return NULL;
    }
    tc_lote_ctx *ctx = (tc_lote_ctx *)PyCapsule_GetPointer(cap, "tcatch.lote_ctx");
    if (ctx == NULL) {
        return NULL;
    }
    if (!ctx->con_reporte) {
        PyErr_SetString(PyExc_RuntimeError, "el lote no fue creado con con_reporte=True");
        return NULL;
    }

    PyObject *lista_series = PyList_New((Py_ssize_t)ctx->n_series);
    if (!lista_series) return NULL;

    for (int64_t i = 0; i < ctx->n_series; ++i) {
        const tc_reporte_serie *r = &ctx->reportes[i];
        PyObject *tup = Py_BuildValue(
            "(LLLLLdi)",
            (long long)r->n_entrada,
            (long long)r->n_no_finitos,
            (long long)r->n_duplicados_exactos,
            (long long)r->n_casi_duplicados,
            (long long)r->n_final,
            r->J_N,
            (int)r->estado);
        if (!tup) {
            Py_DECREF(lista_series);
            return NULL;
        }
        PyList_SET_ITEM(lista_series, (Py_ssize_t)i, tup);
    }

    /* Reunir errores de todos los trabajadores y ordenarlos de forma determinista */
    int64_t n_err = 0;
    for (int w = 0; w < ctx->n_workers_max; ++w) {
        n_err += ctx->err_vecs[w].count;
    }

    PyObject *lista_errores = PyList_New((Py_ssize_t)n_err);
    if (!lista_errores) {
        Py_DECREF(lista_series);
        return NULL;
    }

    if (n_err > 0) {
        tc_registro_error *todos = (tc_registro_error *)malloc(
            (size_t)n_err * sizeof(tc_registro_error));
        if (!todos) {
            Py_DECREF(lista_series);
            Py_DECREF(lista_errores);
            return PyErr_NoMemory();
        }
        int64_t pos = 0;
        for (int w = 0; w < ctx->n_workers_max; ++w) {
            if (ctx->err_vecs[w].count > 0) {
                memcpy(todos + pos, ctx->err_vecs[w].items,
                       (size_t)ctx->err_vecs[w].count * sizeof(tc_registro_error));
                pos += ctx->err_vecs[w].count;
            }
        }
        qsort(todos, (size_t)n_err, sizeof(tc_registro_error), cmp_err_registro);

        for (int64_t idx = 0; idx < n_err; ++idx) {
            const tc_registro_error *e = &todos[idx];
            int fid = ctx->req_feat_ids[e->feature_idx];
            PyObject *d = Py_BuildValue(
                "{s:L, s:s, s:s, s:s}",
                "serie", (long long)e->serie,
                "feature", tc_nombre_feature(fid),
                "tipo", tc_codigo_error_tipo(e->codigo),
                "mensaje", tc_codigo_error_mensaje(e->codigo));
            if (!d) {
                free(todos);
                Py_DECREF(lista_series);
                Py_DECREF(lista_errores);
                return NULL;
            }
            PyList_SET_ITEM(lista_errores, (Py_ssize_t)idx, d);
        }
        free(todos);
    }

    PyObject *res = PyTuple_Pack(2, lista_series, lista_errores);
    Py_DECREF(lista_series);
    Py_DECREF(lista_errores);
    return res;
}

static PyObject *py_obtener_constantes(PyObject *self, PyObject *args) {
    (void)self;
    (void)args;

    PyObject *nombres = PyTuple_New(TCATCH_NUM_FEATURES);
    PyObject *grilla = PySet_New(NULL);
    if (!nombres || !grilla) {
        Py_XDECREF(nombres);
        Py_XDECREF(grilla);
        return NULL;
    }

    for (int i = 0; i < TCATCH_NUM_FEATURES; ++i) {
        PyObject *s = PyUnicode_FromString(tc_nombre_feature(i));
        if (!s) {
            Py_DECREF(nombres);
            Py_DECREF(grilla);
            return NULL;
        }
        PyTuple_SET_ITEM(nombres, i, s);
        if (tc_es_feature_grilla(i)) {
            if (PySet_Add(grilla, s) != 0) {
                Py_DECREF(nombres);
                Py_DECREF(grilla);
                return NULL;
            }
        }
    }

    PyObject *grilla_frozen = PyFrozenSet_New(grilla);
    Py_DECREF(grilla);
    if (!grilla_frozen) {
        Py_DECREF(nombres);
        return NULL;
    }

    PyObject *d = Py_BuildValue(
        "{s:s, s:O, s:O, "
        "s:i, s:d, s:i, s:i, "
        "s:i, s:i, s:i, s:i, s:d, s:i, s:i, s:d, s:O, s:L, s:d, s:i}",
        "__version__", TCATCH_VERSION,
        "FEATURES", nombres,
        "FEATURES_GRILLA", grilla_frozen,
        "MIN_OBSERVACIONES", (int)MIN_OBSERVACIONES,
        "TOL_DUPLICADOS", (double)TOL_DUPLICADOS,
        "JN_AVISO", (int)JN_AVISO,
        "JN_MAXIMO", (int)JN_MAXIMO,
        "FLUCT_N_ESCALAS", (int)FLUCT_N_ESCALAS,
        "FLUCT_ESCALA_MIN", (int)FLUCT_ESCALA_MIN,
        "FLUCT_TOPE_HUECOS", (int)FLUCT_TOPE_HUECOS,
        "FLUCT_MIN_PUNTOS_VENTANA", (int)FLUCT_MIN_PUNTOS_VENTANA,
        "FLUCT_COBERTURA_MIN", (double)FLUCT_COBERTURA_MIN,
        "FLUCT_MIN_PUNTOS_RECTA", (int)FLUCT_MIN_PUNTOS_RECTA,
        "FLUCT_MIN_ESCALAS", (int)FLUCT_MIN_ESCALAS,
        "FLUCT_VALOR_CORTO", (double)FLUCT_VALOR_CORTO,
        "FLUCT_PERFIL_PONDERADO", FLUCT_PERFIL_PONDERADO ? Py_True : Py_False,
        "LS_MAX_EXACTO", (long long)LS_MAX_EXACTO,
        "SACF_PROMINENCIA", (double)SACF_PROMINENCIA,
        "SACF_LAGS_IRREGULARIDAD", (int)SACF_LAGS_IRREGULARIDAD);

    Py_DECREF(nombres);
    Py_DECREF(grilla_frozen);
    return d;
}

static PyMethodDef MetodosTCatch[] = {
    {"obtener_constantes", py_obtener_constantes, METH_NOARGS,
     "Devuelve el diccionario de constantes compiladas en C."},
    {"crear_lote_lista", py_crear_lote_lista, METH_VARARGS,
     "Prepara un lote a partir de listas de arreglos contiguos."},
    {"crear_lote_plano", py_crear_lote_plano, METH_VARARGS,
     "Prepara un lote a partir de arreglos planos concatenados y largos."},
    {"trabajar_lote", py_trabajar_lote, METH_VARARGS,
     "Ejecuta el procesamiento del lote en el hilo actual liberando el GIL."},
    {"cancelar_lote", py_cancelar_lote, METH_VARARGS,
     "Señala la cancelación inmediata del lote."},
    {"obtener_resumen", py_obtener_resumen, METH_VARARGS,
     "Devuelve (n_aviso, n_motivo, n_errores) acumulados por C."},
    {"obtener_reporte", py_obtener_reporte, METH_VARARGS,
     "Devuelve los datos detallados de series y errores del lote."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef modulo_tcatch = {
    PyModuleDef_HEAD_INIT,
    "_tcatch",
    "Núcleo en C para cálculo paralelo de features sobre series temporales irregulares.",
    -1,
    MetodosTCatch,
    NULL,
    NULL,
    NULL,
    NULL
};

PyMODINIT_FUNC PyInit__tcatch(void) {
    return PyModule_Create(&modulo_tcatch);
}
