/*
 * Optional compiled kernel for the pairwise taxonomic distances of taxodist.
 *
 * It mirrors src/pairwise.c of the R package: the lineages are sorted
 * lexicographically by the identifiers of their nodes (see _mrca_index() in
 * taxodist/distance.py). In that order the MRCA depth of two lineages is the
 * minimum of the common-prefix lengths of all adjacent pairs between them,
 * so the depths from one lineage to all others follow from two running
 * minima. The distance of every pair is then computed from the MRCA depth
 * and the depths of the two lineages with the formulas of _metric_values()
 * in taxodist/distance.py, which this code must reproduce exactly.
 *
 * Plain C and the buffer protocol only: no NumPy headers are needed.
 */

#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <limits.h>
#include <math.h>

/* Metric codes: the position of the metric in the tuple of metric names. */
#define METRIC_RECIPROCAL 0
#define METRIC_PATH 1
#define METRIC_WU_PALMER 2
#define METRIC_RANKED 3

static double metric_value(int metric, long long h, long long da, long long db)
{
    if (h > 0 && h == da && h == db) return 0.0;
    switch (metric) {
    case METRIC_RECIPROCAL:
        return h == 0 ? HUGE_VAL : 1.0 / (double) h;
    case METRIC_PATH:
        return h == 0 ? HUGE_VAL : (double) (da + db) - 2.0 * (double) h;
    case METRIC_WU_PALMER:
        return da + db == 0 ? NAN
                            : 1.0 - 2.0 * (double) h / (double) (da + db);
    default: /* METRIC_RANKED */
        return h == 0 ? HUGE_VAL
                      : ((double) (da + db) - 2.0 * (double) h) / 2.0;
    }
}

static int get_buffer(PyObject *obj, Py_buffer *view, Py_ssize_t itemsize,
                      Py_ssize_t count, int writable, const char *name)
{
    int flags = PyBUF_C_CONTIGUOUS | (writable ? PyBUF_WRITABLE : 0);
    if (PyObject_GetBuffer(obj, view, flags) < 0) return -1;
    if (view->len != itemsize * count) {
        PyBuffer_Release(view);
        PyErr_Format(PyExc_ValueError, "%s has the wrong size", name);
        return -1;
    }
    return 0;
}

/*
 * pairwise(adj, pos, lens, missing, metric, row_start, row_stop,
 *          col_start, col_stop, out)
 *
 * adj:     common prefix of sorted neighbours (int64, length n - 1)
 * pos:     sorted position of each lineage, from 0 (int64, length n)
 * lens:    number of nodes of each lineage (int64, length n)
 * missing: lineages that could not be resolved (bool/uint8, length n)
 * metric:  metric code (int)
 * out:     float64 buffer of (row_stop - row_start) * (col_stop - col_start)
 *          cells, filled row by row; NaN for pairs with a missing lineage.
 */
static PyObject *pairwise(PyObject *self, PyObject *args)
{
    PyObject *adj_o, *pos_o, *len_o, *miss_o, *out_o;
    int code;
    Py_ssize_t r0, r1, c0, c1;
    if (!PyArg_ParseTuple(args, "OOOOinnnnO", &adj_o, &pos_o, &len_o, &miss_o,
                          &code, &r0, &r1, &c0, &c1, &out_o))
        return NULL;

    Py_buffer vadj, vpos, vlen, vmiss, vout;
    if (PyObject_GetBuffer(pos_o, &vpos, PyBUF_C_CONTIGUOUS) < 0) return NULL;
    const Py_ssize_t n = vpos.len / (Py_ssize_t) sizeof(long long);
    PyBuffer_Release(&vpos);
    if (n < 0 || r0 < 0 || r1 < r0 || r1 > n || c0 < 0 || c1 < c0 || c1 > n) {
        PyErr_SetString(PyExc_ValueError, "invalid row or column range");
        return NULL;
    }
    if (get_buffer(adj_o, &vadj, sizeof(long long), n > 0 ? n - 1 : 0, 0, "adj") < 0)
        return NULL;
    if (get_buffer(pos_o, &vpos, sizeof(long long), n, 0, "pos") < 0) goto fail_adj;
    if (get_buffer(len_o, &vlen, sizeof(long long), n, 0, "lens") < 0) goto fail_pos;
    if (get_buffer(miss_o, &vmiss, 1, n, 0, "missing") < 0) goto fail_len;
    if (get_buffer(out_o, &vout, sizeof(double), (r1 - r0) * (c1 - c0), 1, "out") < 0)
        goto fail_miss;

    {
        const long long *a = (const long long *) vadj.buf;
        const long long *p = (const long long *) vpos.buf;
        const long long *len = (const long long *) vlen.buf;
        const unsigned char *miss = (const unsigned char *) vmiss.buf;
        double *values = (double *) vout.buf;
        long long *depth = (long long *) PyMem_Malloc((size_t) (n > 0 ? n : 1) * sizeof(long long));
        if (depth == NULL) {
            PyErr_NoMemory();
            goto fail_out;
        }
        for (Py_ssize_t pp = 0; pp < n; pp++) {
            if (p[pp] < 0 || p[pp] >= n) {
                PyMem_Free(depth);
                PyErr_SetString(PyExc_ValueError, "pos out of range");
                goto fail_out;
            }
        }
        Py_BEGIN_ALLOW_THREADS
        for (Py_ssize_t j = r0; j < r1; j++) {
            const Py_ssize_t pj = (Py_ssize_t) p[j];
            long long run = LLONG_MAX;
            depth[pj] = len[j];
            for (Py_ssize_t q = pj + 1; q < n; q++) {
                if (a[q - 1] < run) run = a[q - 1];
                depth[q] = run;
            }
            run = LLONG_MAX;
            for (Py_ssize_t q = pj - 1; q >= 0; q--) {
                if (a[q] < run) run = a[q];
                depth[q] = run;
            }
            double *row = values + (j - r0) * (c1 - c0);
            for (Py_ssize_t i = c0; i < c1; i++) {
                row[i - c0] = (miss[i] || miss[j])
                    ? NAN
                    : metric_value(code, depth[p[i]], len[i], len[j]);
            }
        }
        Py_END_ALLOW_THREADS
        PyMem_Free(depth);
    }
    PyBuffer_Release(&vout);
    PyBuffer_Release(&vmiss);
    PyBuffer_Release(&vlen);
    PyBuffer_Release(&vpos);
    PyBuffer_Release(&vadj);
    Py_RETURN_NONE;

fail_out:
    PyBuffer_Release(&vout);
fail_miss:
    PyBuffer_Release(&vmiss);
fail_len:
    PyBuffer_Release(&vlen);
fail_pos:
    PyBuffer_Release(&vpos);
fail_adj:
    PyBuffer_Release(&vadj);
    return NULL;
}

static PyMethodDef methods[] = {
    {"pairwise", pairwise, METH_VARARGS,
     "Distances between lineages of an MRCA index (see taxodist.distance)."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef module = {
    PyModuleDef_HEAD_INIT, "_pairwise", NULL, -1, methods
};

PyMODINIT_FUNC PyInit__pairwise(void)
{
    return PyModule_Create(&module);
}
