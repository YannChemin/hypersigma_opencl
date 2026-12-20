/****************************************************************************
 *
 * MODULE:       hscl
 * AUTHOR(S):    Yann Chemin <dr.yann.chemin gmail.com>
 * PURPOSE:      P7 unit-test binary: exercises the host heads
 *               (src/heads.c) and the label inputs (src/labels.c) on
 *               raw .bin files and dumps every product for the numpy
 *               cross-check driver (tests/test_heads.py). One mode per
 *               head; "e2e" chains the whole story (raw cube ->
 *               feature products -> polygon labels -> probe /
 *               k-means). Usage:
 *
 *                 test_heads kmeans   IN N DIM OUT [--k K] [--euclidean]
 *                                  [--seed S] [--max-iter M] [--valid V]
 *                 test_heads ridge    IN N DIM Y LAMBDA OUT [--valid V]
 *                 test_heads logistic IN N DIM Y OUT [--lambda L]
 *                                  [--max-iter M] [--tol T] [--valid V]
 *                 test_heads lgrad    IN N DIM Y W OUT [--lambda L]
 *                                  [--valid V]
 *                 test_heads knn      TRAIN NTRAIN DIM YTRAIN QUERY NQ OUT
 *                                  [--valid V] [--validq VQ] [--k K]
 *                                  [--weighted]
 *                 test_heads change   A B N DIM OUT [--valida VA]
 *                                  [--validb VB]
 *                 test_heads search   Q DIM DB N OUT [--valid V]
 *                                  [--topk K]
 *                 test_heads mean     IN N DIM MASK OUT [--valid V]
 *                 test_heads lraster  PATH W H OUT
 *                 test_heads mklabels PATH W H IN   (GDAL helper: the
 *                                  venv has no GDAL bindings)
 *                 test_heads lpoly    PATH W H OUT --gt GT0 GT1 GT3 GT5
 *                                  [--field NAME] [--class K]
 *                 test_heads ltiles   CLS W H NTILE X0 Y0 NT OUT
 *                 test_heads e2e      SPAT SPEC CUBE H W OUT [--poly F]
 *                                  [--field NAME] [--class K]
 *
 *               Every mode prints "code 0" plus a "meta" line on
 *               success and dumps its products as dump_*.bin in OUT.
 *
 * SPDX-License-Identifier: Unlicense
 *
 *****************************************************************************/

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "err.h"
#include "feat.h"
#include "heads.h"
#include "labels.h"
#include "ocl.h"
#include "pth.h"
#include "spat.h"
#include "spec.h"

#include "gdal.h"

/* ------------------------------------------------------------------ */
/* File helpers. */

static void *read_file(const char *path, size_t esize, size_t *n)
{
    FILE *fp;
    void *buf;
    size_t got;
    long bytes;

    *n = 0;
    fp = fopen(path, "rb");
    if (!fp) {
        fprintf(stderr, "cannot open %s\n", path);
        return NULL;
    }
    if (fseek(fp, 0, SEEK_END) != 0 || (bytes = ftell(fp)) < 0 ||
        bytes % (long)esize != 0) {
        fclose(fp);
        fprintf(stderr, "%s: unreadable or not a multiple of %zu bytes\n", path,
                esize);
        return NULL;
    }
    fclose(fp);
    *n = (size_t)bytes / esize;
    buf = malloc(*n > 0 ? *n * esize : 1);
    if (!buf) {
        fprintf(stderr, "out of memory (%s)\n", path);
        return NULL;
    }
    fp = fopen(path, "rb");
    if (!fp) {
        free(buf);
        return NULL;
    }
    got = fread(buf, esize, *n, fp);
    fclose(fp);
    if (got != *n) {
        fprintf(stderr, "%s: short read\n", path);
        free(buf);
        return NULL;
    }
    return buf;
}

static float *read_file_f(const char *path, size_t *n)
{
    return read_file(path, sizeof(float), n);
}

static int *read_file_i32(const char *path, size_t *n)
{
    return read_file(path, sizeof(int), n);
}

static unsigned char *read_file_u8(const char *path, size_t *n)
{
    return read_file(path, 1, n);
}

static int write_file(const char *path, const void *data, size_t esize,
                      size_t n)
{
    FILE *f = fopen(path, "wb");

    if (!f) {
        fprintf(stderr, "cannot write %s\n", path);
        return 1;
    }
    if (n > 0 && fwrite(data, esize, n, f) != n) {
        fprintf(stderr, "short write on %s\n", path);
        fclose(f);
        return 1;
    }
    fclose(f);
    return 0;
}

static int write_file_f(const char *path, const float *data, size_t n)
{
    return write_file(path, data, sizeof(float), n);
}

static int write_file_f64(const char *path, const double *data, size_t n)
{
    return write_file(path, data, sizeof(double), n);
}

static int write_file_i32(const char *path, const int *data, size_t n)
{
    return write_file(path, data, sizeof(int), n);
}

/* Build OUT/name; returns 1 on overflow. */
static int outpath(char *buf, size_t cap, const char *outdir, const char *name)
{
    const int r = snprintf(buf, cap, "%s/%s", outdir, name);

    return (r < 0 || (size_t)r >= cap) ? 1 : 0;
}

/* ------------------------------------------------------------------ */
/* The shared option parser: the flags every mode may use plus the
 * positional args (checked against the mode's count). */

typedef struct mode_args {
    const char *pos[8];
    int npos;
    const char *valid, *validq, *valida, *validb, *field, *poly;
    int k, topk, seed, max_iter, class_arg, weighted, euclidean;
    int have_lambda, have_tol, have_max_iter, have_gt;
    double lambda, tol, gt[6];
} mode_args_t;

static int mode_parse(mode_args_t *a, int argc, char **argv, int npos_want)
{
    int i;

    memset(a, 0, sizeof(*a));
    a->class_arg = -1;
    for (i = 1; i < argc; i++) {
        const char *s = argv[i];

        if (strcmp(s, "--k") == 0 && i + 1 < argc)
            a->k = atoi(argv[++i]);
        else if (strcmp(s, "--topk") == 0 && i + 1 < argc)
            a->topk = atoi(argv[++i]);
        else if (strcmp(s, "--seed") == 0 && i + 1 < argc)
            a->seed = (int)strtol(argv[++i], NULL, 10);
        else if (strcmp(s, "--max-iter") == 0 && i + 1 < argc) {
            a->max_iter = atoi(argv[++i]);
            a->have_max_iter = 1;
        }
        else if (strcmp(s, "--class") == 0 && i + 1 < argc)
            a->class_arg = atoi(argv[++i]);
        else if (strcmp(s, "--lambda") == 0 && i + 1 < argc) {
            a->lambda = strtod(argv[++i], NULL);
            a->have_lambda = 1;
        }
        else if (strcmp(s, "--tol") == 0 && i + 1 < argc) {
            a->tol = strtod(argv[++i], NULL);
            a->have_tol = 1;
        }
        else if (strcmp(s, "--valid") == 0 && i + 1 < argc)
            a->valid = argv[++i];
        else if (strcmp(s, "--validq") == 0 && i + 1 < argc)
            a->validq = argv[++i];
        else if (strcmp(s, "--valida") == 0 && i + 1 < argc)
            a->valida = argv[++i];
        else if (strcmp(s, "--validb") == 0 && i + 1 < argc)
            a->validb = argv[++i];
        else if (strcmp(s, "--field") == 0 && i + 1 < argc)
            a->field = argv[++i];
        else if (strcmp(s, "--poly") == 0 && i + 1 < argc)
            a->poly = argv[++i];
        else if (strcmp(s, "--gt") == 0 && i + 4 < argc) {
            a->gt[0] = strtod(argv[i + 1], NULL);
            a->gt[1] = strtod(argv[i + 2], NULL);
            a->gt[2] = 0.0;
            a->gt[3] = strtod(argv[i + 3], NULL);
            a->gt[4] = 0.0;
            a->gt[5] = strtod(argv[i + 4], NULL);
            a->have_gt = 1;
            i += 4;
        }
        else if (strcmp(s, "--euclidean") == 0)
            a->euclidean = 1;
        else if (strcmp(s, "--weighted") == 0)
            a->weighted = 1;
        else if (strncmp(s, "--", 2) == 0) {
            fprintf(stderr, "bad option %s\n", s);
            return -1;
        }
        else {
            if (a->npos >= (int)(sizeof(a->pos) / sizeof(a->pos[0]))) {
                fprintf(stderr, "too many positionals\n");
                return -1;
            }
            a->pos[a->npos++] = s;
        }
    }
    if (a->npos != npos_want) {
        fprintf(stderr, "expected %d positionals, got %d\n", npos_want,
                a->npos);
        return -1;
    }
    return 0;
}

static unsigned char *load_mask(const char *path, int n)
{
    size_t nn;
    unsigned char *m;

    if (!path)
        return NULL;
    m = read_file_u8(path, &nn);
    if (!m || (int)nn != n) {
        fprintf(stderr, "%s: expected %d bytes\n", path, n);
        free(m);
        return NULL;
    }
    return m;
}

/* ------------------------------------------------------------------ */
/* kmeans IN N DIM OUT -> dump_centroids.bin, dump_labels.bin;
 * meta k iters inertia. */

static int mode_kmeans(int argc, char **argv)
{
    mode_args_t a;
    const char *in, *outdir;
    int N, DIM, rc = 1;
    float *data = NULL;
    unsigned char *vmask = NULL;
    size_t nn;
    hscl_mat_t X;
    hscl_kmeans_opts_t opts;
    hscl_kmeans_t *km = NULL;
    char path[1024];

    if (mode_parse(&a, argc, argv, 4))
        return 2;
    in = a.pos[0];
    N = atoi(a.pos[1]);
    DIM = atoi(a.pos[2]);
    outdir = a.pos[3];
    if (N <= 0 || DIM <= 0) {
        fprintf(stderr, "bad N / DIM\n");
        return 2;
    }
    data = read_file_f(in, &nn);
    if (!data || nn != (size_t)N * DIM) {
        fprintf(stderr, "%s: expected %d floats\n", in, N * DIM);
        free(data);
        return 1;
    }
    vmask = load_mask(a.valid, N);
    if (a.valid && !vmask)
        return 1;

    X.n = N;
    X.dim = DIM;
    X.data = data;
    X.valid = vmask;
    hscl_kmeans_opts_default(&opts);
    opts.k = a.k;
    opts.seed = (unsigned)a.seed;
    opts.euclidean = a.euclidean;
    opts.max_iter = a.max_iter;

    if (hscl_kmeans_fit(&X, &opts, &km) != HSCL_OK) {
        printf("code %d\n", hscl_errcode());
        fprintf(stderr, "%s\n", hscl_errmsg());
        goto done;
    }
    rc = 0;
    if (outpath(path, sizeof(path), outdir, "dump_centroids.bin"))
        rc = 1;
    else
        rc = write_file_f(path, km->centroids, (size_t)km->k * DIM);
    if (!rc && outpath(path, sizeof(path), outdir, "dump_labels.bin"))
        rc = 1;
    if (!rc)
        rc = write_file_i32(path, km->labels, (size_t)N);
    if (rc) {
        printf("code %d\n", HSCL_E_IO);
        goto done;
    }
    printf("code 0\n");
    printf("meta %d %d %.17g\n", km->k, km->iters, km->inertia);

done:
    hscl_kmeans_free(km);
    free(data);
    free(vmask);
    return rc;
}

/* ------------------------------------------------------------------ */
/* ridge IN N DIM Y LAMBDA OUT -> dump_w.bin, dump_pred.bin;
 * meta nclass. */

static int mode_ridge(int argc, char **argv)
{
    mode_args_t a;
    const char *in, *yfile, *outdir;
    int N, DIM, rc = 1;
    float *data = NULL;
    int *y = NULL, *pred = NULL;
    unsigned char *vmask = NULL;
    double lambda;
    size_t nn;
    hscl_mat_t X;
    hscl_probe_ridge_t *p = NULL;
    char path[1024];

    if (mode_parse(&a, argc, argv, 6))
        return 2;
    in = a.pos[0];
    N = atoi(a.pos[1]);
    DIM = atoi(a.pos[2]);
    yfile = a.pos[3];
    lambda = strtod(a.pos[4], NULL);
    outdir = a.pos[5];
    if (N <= 0 || DIM <= 0) {
        fprintf(stderr, "bad N / DIM\n");
        return 2;
    }
    data = read_file_f(in, &nn);
    if (!data || nn != (size_t)N * DIM) {
        fprintf(stderr, "%s: expected %d floats\n", in, N * DIM);
        rc = 1;
        goto done;
    }
    y = read_file_i32(yfile, &nn);
    if (!y || nn != (size_t)N) {
        fprintf(stderr, "%s: expected %d ints\n", yfile, N);
        rc = 1;
        goto done;
    }
    vmask = load_mask(a.valid, N);
    if (a.valid && !vmask) {
        rc = 1;
        goto done;
    }

    X.n = N;
    X.dim = DIM;
    X.data = data;
    X.valid = vmask;
    if (hscl_probe_ridge_fit(&X, y, N, lambda, &p) != HSCL_OK) {
        printf("code %d\n", hscl_errcode());
        fprintf(stderr, "%s\n", hscl_errmsg());
        goto done;
    }
    pred = calloc((size_t)N, sizeof(int));
    if (!pred || hscl_probe_ridge_predict(p, &X, pred) != HSCL_OK) {
        printf("code %d\n", hscl_errcode());
        rc = 1;
        goto done;
    }
    rc = 0;
    if (outpath(path, sizeof(path), outdir, "dump_w.bin"))
        rc = 1;
    else
        rc = write_file_f(path, p->w, (size_t)p->nclass * (DIM + 1));
    if (!rc && outpath(path, sizeof(path), outdir, "dump_pred.bin"))
        rc = 1;
    if (!rc)
        rc = write_file_i32(path, pred, (size_t)N);
    if (rc) {
        printf("code %d\n", HSCL_E_IO);
        goto done;
    }
    printf("code 0\n");
    printf("meta %d\n", p->nclass);

done:
    hscl_probe_ridge_free(p);
    free(pred);
    free(data);
    free(y);
    free(vmask);
    return rc;
}

/* ------------------------------------------------------------------ */
/* logistic IN N DIM Y OUT -> dump_w.bin, dump_pred.bin;
 * meta nclass iters loss. */

static int mode_logistic(int argc, char **argv)
{
    mode_args_t a;
    const char *in, *yfile, *outdir;
    int N, DIM, rc = 1;
    float *data = NULL;
    int *y = NULL, *pred = NULL;
    unsigned char *vmask = NULL;
    size_t nn;
    hscl_mat_t X;
    hscl_probe_logistic_opts_t lopts;
    const hscl_probe_logistic_opts_t *lo = NULL;
    hscl_probe_logistic_t *p = NULL;
    char path[1024];

    if (mode_parse(&a, argc, argv, 5))
        return 2;
    in = a.pos[0];
    N = atoi(a.pos[1]);
    DIM = atoi(a.pos[2]);
    yfile = a.pos[3];
    outdir = a.pos[4];
    if (N <= 0 || DIM <= 0) {
        fprintf(stderr, "bad N / DIM\n");
        return 2;
    }
    data = read_file_f(in, &nn);
    if (!data || nn != (size_t)N * DIM) {
        fprintf(stderr, "%s: expected %d floats\n", in, N * DIM);
        rc = 1;
        goto done;
    }
    y = read_file_i32(yfile, &nn);
    if (!y || nn != (size_t)N) {
        fprintf(stderr, "%s: expected %d ints\n", yfile, N);
        rc = 1;
        goto done;
    }
    vmask = load_mask(a.valid, N);
    if (a.valid && !vmask) {
        rc = 1;
        goto done;
    }

    X.n = N;
    X.dim = DIM;
    X.data = data;
    X.valid = vmask;
    if (a.have_lambda || a.have_tol || a.have_max_iter) {
        hscl_probe_logistic_opts_default(&lopts);
        if (a.have_lambda)
            lopts.lambda = a.lambda;
        if (a.have_tol)
            lopts.tol = a.tol;
        if (a.have_max_iter)
            lopts.max_iter = a.max_iter;
        lo = &lopts;
    }
    if (hscl_probe_logistic_fit(&X, y, N, lo, &p) != HSCL_OK) {
        printf("code %d\n", hscl_errcode());
        fprintf(stderr, "%s\n", hscl_errmsg());
        goto done;
    }
    pred = calloc((size_t)N, sizeof(int));
    if (!pred || hscl_probe_logistic_predict(p, &X, pred) != HSCL_OK) {
        printf("code %d\n", hscl_errcode());
        rc = 1;
        goto done;
    }
    rc = 0;
    if (outpath(path, sizeof(path), outdir, "dump_w.bin"))
        rc = 1;
    else
        rc = write_file_f(path, p->w, (size_t)p->nclass * (DIM + 1));
    if (!rc && outpath(path, sizeof(path), outdir, "dump_pred.bin"))
        rc = 1;
    if (!rc)
        rc = write_file_i32(path, pred, (size_t)N);
    if (rc) {
        printf("code %d\n", HSCL_E_IO);
        goto done;
    }
    printf("code 0\n");
    printf("meta %d %d %.12g\n", p->nclass, p->iters, p->loss);

done:
    hscl_probe_logistic_free(p);
    free(pred);
    free(data);
    free(y);
    free(vmask);
    return rc;
}

/* ------------------------------------------------------------------ */
/* lgrad IN N DIM Y W OUT -> dump_grad.bin (float64); meta nclass.
 * W is the float32 weight vector the gradient is taken at. */

static int mode_lgrad(int argc, char **argv)
{
    mode_args_t a;
    const char *in, *yfile, *wfile, *outdir;
    int N, DIM, rc = 1, i, nclass = 0;
    float *data = NULL, *w = NULL;
    double *wd = NULL, *grad = NULL;
    int *y = NULL;
    unsigned char *vmask = NULL;
    size_t nn;
    char path[1024];

    if (mode_parse(&a, argc, argv, 6))
        return 2;
    in = a.pos[0];
    N = atoi(a.pos[1]);
    DIM = atoi(a.pos[2]);
    yfile = a.pos[3];
    wfile = a.pos[4];
    outdir = a.pos[5];
    if (N <= 0 || DIM <= 0) {
        fprintf(stderr, "bad N / DIM\n");
        return 2;
    }
    data = read_file_f(in, &nn);
    y = read_file_i32(yfile, &nn);
    w = read_file_f(wfile, &nn);
    if (!data || !y || !w) {
        rc = 1;
        goto done;
    }
    for (i = 0; i < N; i++)
        if (y[i] >= nclass)
            nclass = y[i] + 1;
    if (nclass == 0 || nn != (size_t)nclass * (DIM + 1)) {
        fprintf(stderr, "%s: expected %d floats (nclass %d)\n", wfile,
                nclass * (DIM + 1), nclass);
        rc = 1;
        goto done;
    }
    vmask = load_mask(a.valid, N);
    if (a.valid && !vmask) {
        rc = 1;
        goto done;
    }
    wd = malloc((size_t)nclass * (DIM + 1) * sizeof(double));
    grad = calloc((size_t)nclass * (DIM + 1), sizeof(double));
    if (!wd || !grad) {
        rc = 1;
        goto done;
    }
    for (i = 0; i < nclass * (DIM + 1); i++)
        wd[i] = w[i];
    hscl_probe_logistic_grad(data, N, DIM, vmask, y, nclass, wd,
                             a.have_lambda ? a.lambda : 1e-4, grad);
    if (hscl_errcode() != HSCL_OK) {
        printf("code %d\n", hscl_errcode());
        fprintf(stderr, "%s\n", hscl_errmsg());
        rc = 1;
        goto done;
    }
    if (outpath(path, sizeof(path), outdir, "dump_grad.bin"))
        rc = 1;
    else
        rc = write_file_f64(path, grad, (size_t)nclass * (DIM + 1));
    if (rc) {
        printf("code %d\n", HSCL_E_IO);
        goto done;
    }
    printf("code 0\n");
    printf("meta %d\n", nclass);

done:
    free(grad);
    free(wd);
    free(data);
    free(y);
    free(w);
    free(vmask);
    return rc;
}

/* ------------------------------------------------------------------ */
/* knn TRAIN NTRAIN DIM YTRAIN QUERY NQ OUT -> dump_pred.bin;
 * meta ntrain k nclass. */

static int mode_knn(int argc, char **argv)
{
    mode_args_t a;
    const char *train, *yfile, *query, *outdir;
    int NTR, NQ, DIM, rc = 1;
    float *xtr = NULL, *xq = NULL;
    int *ytr = NULL, *pred = NULL;
    unsigned char *vmask = NULL, *vmaskq = NULL;
    size_t nn;
    hscl_mat_t Mtr, Mq;
    hscl_knn_opts_t kopts;
    hscl_knn_t *m = NULL;
    char path[1024];

    if (mode_parse(&a, argc, argv, 7))
        return 2;
    train = a.pos[0];
    NTR = atoi(a.pos[1]);
    DIM = atoi(a.pos[2]);
    yfile = a.pos[3];
    query = a.pos[4];
    NQ = atoi(a.pos[5]);
    outdir = a.pos[6];
    if (NTR <= 0 || NQ <= 0 || DIM <= 0) {
        fprintf(stderr, "bad sizes\n");
        return 2;
    }
    xtr = read_file_f(train, &nn);
    ytr = read_file_i32(yfile, &nn);
    xq = read_file_f(query, &nn);
    if (!xtr || !ytr || !xq) {
        rc = 1;
        goto done;
    }
    vmask = load_mask(a.valid, NTR);
    vmaskq = load_mask(a.validq, NQ);
    if ((a.valid && !vmask) || (a.validq && !vmaskq)) {
        rc = 1;
        goto done;
    }

    Mtr.n = NTR;
    Mtr.dim = DIM;
    Mtr.data = xtr;
    Mtr.valid = vmask;
    Mq.n = NQ;
    Mq.dim = DIM;
    Mq.data = xq;
    Mq.valid = vmaskq;
    hscl_knn_opts_default(&kopts);
    kopts.k = a.k;
    kopts.weighted = a.weighted;

    if (hscl_knn_fit(&Mtr, ytr, NTR, &kopts, &m) != HSCL_OK) {
        printf("code %d\n", hscl_errcode());
        fprintf(stderr, "%s\n", hscl_errmsg());
        goto done;
    }
    pred = calloc((size_t)NQ, sizeof(int));
    if (!pred || hscl_knn_predict(m, &Mq, pred) != HSCL_OK) {
        printf("code %d\n", hscl_errcode());
        rc = 1;
        goto done;
    }
    if (outpath(path, sizeof(path), outdir, "dump_pred.bin"))
        rc = 1;
    else
        rc = write_file_i32(path, pred, (size_t)NQ);
    if (rc) {
        printf("code %d\n", HSCL_E_IO);
        goto done;
    }
    printf("code 0\n");
    printf("meta %d %d %d\n", m->ntrain, m->k, m->nclass);

done:
    hscl_knn_free(m);
    free(pred);
    free(xtr);
    free(xq);
    free(ytr);
    free(vmask);
    free(vmaskq);
    return rc;
}

/* ------------------------------------------------------------------ */
/* change A B N DIM OUT -> dump_dist.bin; no meta line beyond code. */

static int mode_change(int argc, char **argv)
{
    mode_args_t a;
    const char *fa, *fb, *outdir;
    int N, DIM, rc = 1, i;
    float *A = NULL, *B = NULL, *out = NULL;
    unsigned char *va = NULL, *vb = NULL, *comb = NULL;
    size_t nn;
    char path[1024];

    if (mode_parse(&a, argc, argv, 5))
        return 2;
    fa = a.pos[0];
    fb = a.pos[1];
    N = atoi(a.pos[2]);
    DIM = atoi(a.pos[3]);
    outdir = a.pos[4];
    if (N <= 0 || DIM <= 0) {
        fprintf(stderr, "bad N / DIM\n");
        return 2;
    }
    A = read_file_f(fa, &nn);
    if (!A || nn != (size_t)N * DIM) {
        fprintf(stderr, "%s: expected %d floats\n", fa, N * DIM);
        rc = 1;
        goto done;
    }
    B = read_file_f(fb, &nn);
    if (!B || nn != (size_t)N * DIM) {
        fprintf(stderr, "%s: expected %d floats\n", fb, N * DIM);
        rc = 1;
        goto done;
    }
    va = load_mask(a.valida, N);
    vb = load_mask(a.validb, N);
    if ((a.valida && !va) || (a.validb && !vb)) {
        rc = 1;
        goto done;
    }
    if (va || vb) {
        comb = malloc((size_t)N);
        if (!comb) {
            rc = 1;
            goto done;
        }
        for (i = 0; i < N; i++)
            comb[i] = (va ? va[i] : 1) && (vb ? vb[i] : 1);
    }
    out = malloc((size_t)N * sizeof(float));
    if (!out) {
        rc = 1;
        goto done;
    }
    hscl_change_cosine(A, B, N, DIM, comb, out);
    if (outpath(path, sizeof(path), outdir, "dump_dist.bin"))
        rc = 1;
    else
        rc = write_file_f(path, out, (size_t)N);
    if (rc) {
        printf("code %d\n", HSCL_E_IO);
        goto done;
    }
    printf("code 0\n");

done:
    free(A);
    free(B);
    free(out);
    free(va);
    free(vb);
    free(comb);
    return rc;
}

/* ------------------------------------------------------------------ */
/* search Q DIM DB N OUT -> dump_sims.bin, dump_top_idx.bin,
 * dump_top_val.bin; meta topk_count. */

static int mode_search(int argc, char **argv)
{
    mode_args_t a;
    const char *fq, *fdb, *outdir;
    int N, DIM, rc = 1, k, cnt;
    float *q = NULL, *db = NULL, *sims = NULL;
    unsigned char *vmask = NULL;
    int *tidx = NULL;
    float *tval = NULL;
    size_t nn;
    char path[1024];

    if (mode_parse(&a, argc, argv, 5))
        return 2;
    fq = a.pos[0];
    DIM = atoi(a.pos[1]);
    fdb = a.pos[2];
    N = atoi(a.pos[3]);
    outdir = a.pos[4];
    k = a.topk > 0 ? a.topk : 5;
    if (N <= 0 || DIM <= 0 || k <= 0) {
        fprintf(stderr, "bad sizes\n");
        return 2;
    }
    q = read_file_f(fq, &nn);
    if (!q || nn != (size_t)DIM) {
        fprintf(stderr, "%s: expected %d floats\n", fq, DIM);
        rc = 1;
        goto done;
    }
    db = read_file_f(fdb, &nn);
    if (!db || nn != (size_t)N * DIM) {
        fprintf(stderr, "%s: expected %d floats\n", fdb, N * DIM);
        rc = 1;
        goto done;
    }
    vmask = load_mask(a.valid, N);
    if (a.valid && !vmask) {
        rc = 1;
        goto done;
    }
    sims = malloc((size_t)N * sizeof(float));
    tidx = malloc((size_t)k * sizeof(int));
    tval = malloc((size_t)k * sizeof(float));
    if (!sims || !tidx || !tval) {
        rc = 1;
        goto done;
    }
    hscl_search_cosine(q, DIM, db, N, vmask, sims);
    cnt = hscl_topk(sims, N, k, tidx, tval);
    if (cnt < 0) {
        printf("code %d\n", hscl_errcode());
        rc = 1;
        goto done;
    }
    rc = 0;
    if (outpath(path, sizeof(path), outdir, "dump_sims.bin"))
        rc = 1;
    else
        rc = write_file_f(path, sims, (size_t)N);
    if (!rc && outpath(path, sizeof(path), outdir, "dump_top_idx.bin"))
        rc = 1;
    if (!rc)
        rc = write_file_i32(path, tidx, (size_t)(cnt > 0 ? cnt : 0));
    if (!rc && outpath(path, sizeof(path), outdir, "dump_top_val.bin"))
        rc = 1;
    if (!rc)
        rc = write_file_f(path, tval, (size_t)(cnt > 0 ? cnt : 0));
    if (rc) {
        printf("code %d\n", HSCL_E_IO);
        goto done;
    }
    printf("code 0\n");
    printf("meta %d\n", cnt);

done:
    free(q);
    free(db);
    free(sims);
    free(tidx);
    free(tval);
    free(vmask);
    return rc;
}

/* ------------------------------------------------------------------ */
/* mean IN N DIM MASK OUT -> dump_mean.bin. */

static int mode_mean(int argc, char **argv)
{
    mode_args_t a;
    const char *in, *maskf, *outdir;
    int N, DIM, rc = 1;
    float *data = NULL, *mean = NULL;
    unsigned char *vmask = NULL, *mask = NULL;
    size_t nn;
    hscl_mat_t X;
    char path[1024];

    if (mode_parse(&a, argc, argv, 5))
        return 2;
    in = a.pos[0];
    N = atoi(a.pos[1]);
    DIM = atoi(a.pos[2]);
    maskf = a.pos[3];
    outdir = a.pos[4];
    if (N <= 0 || DIM <= 0) {
        fprintf(stderr, "bad N / DIM\n");
        return 2;
    }
    data = read_file_f(in, &nn);
    mask = read_file_u8(maskf, &nn);
    if (!data || !mask) {
        rc = 1;
        goto done;
    }
    vmask = load_mask(a.valid, N);
    if (a.valid && !vmask) {
        rc = 1;
        goto done;
    }
    X.n = N;
    X.dim = DIM;
    X.data = data;
    X.valid = vmask;
    mean = malloc((size_t)DIM * sizeof(float));
    if (!mean) {
        rc = 1;
        goto done;
    }
    if (hscl_mat_mean(&X, mask, mean) != HSCL_OK) {
        printf("code %d\n", hscl_errcode());
        fprintf(stderr, "%s\n", hscl_errmsg());
        rc = 1;
        goto done;
    }
    if (outpath(path, sizeof(path), outdir, "dump_mean.bin"))
        rc = 1;
    else
        rc = write_file_f(path, mean, (size_t)DIM);
    if (rc) {
        printf("code %d\n", HSCL_E_IO);
        goto done;
    }
    printf("code 0\n");

done:
    free(data);
    free(mask);
    free(mean);
    free(vmask);
    return rc;
}

/* ------------------------------------------------------------------ */
/* Labels: lraster / mklabels / lpoly / ltiles. */

static int mode_lraster(int argc, char **argv)
{
    mode_args_t a;
    const char *path_in, *outdir;
    int W, H, rc = 1;
    hscl_labels_t *lab = NULL;
    char path[1024];

    if (mode_parse(&a, argc, argv, 4))
        return 2;
    path_in = a.pos[0];
    W = atoi(a.pos[1]);
    H = atoi(a.pos[2]);
    outdir = a.pos[3];
    if (hscl_labels_read_raster(path_in, W, H, &lab) != HSCL_OK) {
        printf("code %d\n", hscl_errcode());
        fprintf(stderr, "%s\n", hscl_errmsg());
        return 1;
    }
    if (outpath(path, sizeof(path), outdir, "dump_cls.bin"))
        rc = 1;
    else
        rc = write_file_i32(path, lab->cls,
                            (size_t)lab->width * (size_t)lab->height);
    if (rc) {
        printf("code %d\n", HSCL_E_IO);
    }
    else {
        printf("code 0\n");
        printf("meta %d %d %d\n", lab->width, lab->height, lab->nclass);
    }
    hscl_labels_free(lab);
    return rc;
}

/* mklabels PATH W H IN: the test-side GDAL helper - write an int32
 * label array as a single-band Float32 GeoTIFF (no WKT CRS; the venv
 * has no GDAL bindings, so the round-trip test goes through here). */
static int mode_mklabels(int argc, char **argv)
{
    mode_args_t a;
    const char *path_out, *path_in;
    int W, H, rc = 1, i;
    int *cls = NULL;
    float *buf = NULL;
    GDALDatasetH ds;
    GDALRasterBandH band;
    size_t nn;

    if (mode_parse(&a, argc, argv, 4))
        return 2;
    path_out = a.pos[0];
    W = atoi(a.pos[1]);
    H = atoi(a.pos[2]);
    path_in = a.pos[3];
    if (W <= 0 || H <= 0) {
        fprintf(stderr, "bad W / H\n");
        return 2;
    }
    cls = read_file_i32(path_in, &nn);
    if (!cls || nn != (size_t)W * H) {
        fprintf(stderr, "%s: expected %d ints\n", path_in, W * H);
        free(cls);
        return 1;
    }
    buf = malloc((size_t)W * H * sizeof(float));
    if (!buf) {
        free(cls);
        return 1;
    }
    for (i = 0; i < W * H; i++)
        buf[i] = (float)cls[i];
    GDALAllRegister();
    ds = GDALCreate(GDALGetDriverByName("GTiff"), path_out, W, H, 1,
                    GDT_Float32, NULL);
    if (!ds) {
        fprintf(stderr, "GDALCreate failed\n");
        rc = 1;
        goto done;
    }
    band = GDALGetRasterBand(ds, 1);
    if (GDALRasterIO(band, GF_Write, 0, 0, W, H, buf, W, H, GDT_Float32, 0,
                     0) != CE_None) {
        fprintf(stderr, "GDALRasterIO write failed\n");
        rc = 1;
    }
    else {
        rc = 0;
    }
    GDALClose(ds);
    printf("code %d\n", rc ? HSCL_E_IO : HSCL_OK);

done:
    free(cls);
    free(buf);
    return rc;
}

static int mode_lpoly(int argc, char **argv)
{
    mode_args_t a;
    const char *path_in, *outdir;
    int W, H, rc = 1;
    hscl_labels_t *lab = NULL;
    char path[1024];

    if (mode_parse(&a, argc, argv, 4))
        return 2;
    if (!a.have_gt) {
        fprintf(stderr, "lpoly needs --gt GT0 GT1 GT3 GT5\n");
        return 2;
    }
    path_in = a.pos[0];
    W = atoi(a.pos[1]);
    H = atoi(a.pos[2]);
    outdir = a.pos[3];
    if (hscl_labels_read_polygons(path_in, W, H, a.gt, a.field, a.class_arg,
                                  &lab) != HSCL_OK) {
        printf("code %d\n", hscl_errcode());
        fprintf(stderr, "%s\n", hscl_errmsg());
        return 1;
    }
    if (outpath(path, sizeof(path), outdir, "dump_cls.bin"))
        rc = 1;
    else
        rc = write_file_i32(path, lab->cls,
                            (size_t)lab->width * (size_t)lab->height);
    if (rc) {
        printf("code %d\n", HSCL_E_IO);
    }
    else {
        printf("code 0\n");
        printf("meta %d %d %d\n", lab->width, lab->height, lab->nclass);
    }
    hscl_labels_free(lab);
    return rc;
}

static int mode_ltiles(int argc, char **argv)
{
    mode_args_t a;
    const char *cls_f, *x0_f, *y0_f, *outdir;
    int W, H, NT, tile, rc = 1;
    int *cls = NULL, *x0 = NULL, *y0 = NULL, *tcls = NULL;
    hscl_labels_t lab;
    size_t nn;
    char path[1024];

    if (mode_parse(&a, argc, argv, 8))
        return 2;
    cls_f = a.pos[0];
    W = atoi(a.pos[1]);
    H = atoi(a.pos[2]);
    tile = atoi(a.pos[3]);
    x0_f = a.pos[4];
    y0_f = a.pos[5];
    NT = atoi(a.pos[6]);
    outdir = a.pos[7];
    if (W <= 0 || H <= 0 || tile <= 0 || NT <= 0) {
        fprintf(stderr, "bad sizes\n");
        return 2;
    }
    cls = read_file_i32(cls_f, &nn);
    if (!cls || nn != (size_t)W * H) {
        fprintf(stderr, "%s: expected %d ints\n", cls_f, W * H);
        rc = 1;
        goto done;
    }
    x0 = read_file_i32(x0_f, &nn);
    y0 = read_file_i32(y0_f, &nn);
    if (!x0 || !y0) {
        rc = 1;
        goto done;
    }
    tcls = malloc((size_t)NT * sizeof(int));
    if (!tcls) {
        rc = 1;
        goto done;
    }
    lab.width = W;
    lab.height = H;
    lab.cls = cls;
    lab.nclass = 0;
    for (nn = 0; nn < (size_t)W * H; nn++)
        if (cls[nn] >= lab.nclass)
            lab.nclass = cls[nn] + 1;
    if (hscl_labels_tile_majority(&lab, NT, tile, x0, y0, tcls) != HSCL_OK) {
        printf("code %d\n", hscl_errcode());
        rc = 1;
        goto done;
    }
    if (outpath(path, sizeof(path), outdir, "dump_tilecls.bin"))
        rc = 1;
    else
        rc = write_file_i32(path, tcls, (size_t)NT);
    if (rc) {
        printf("code %d\n", HSCL_E_IO);
        goto done;
    }
    printf("code 0\n");

done:
    free(cls);
    free(x0);
    free(y0);
    free(tcls);
    return rc;
}

/* ------------------------------------------------------------------ */
/* e2e SPAT SPEC CUBE H W OUT [--poly F] [--field NAME] [--class K]:
 * the whole P6+P7 story on a synthetic cube - raw cube -> feature
 * products (in memory) -> the dense pixels as a matrix -> polygon
 * labels on the fixed synthetic georeferencing -> ridge / logistic /
 * k-NN probes on a deterministic split (the eligible labelled pixels
 * in row-major order, every 5th one with j % 5 == 2 held out) ->
 * k-means (k = 2, seed 7) on the dense pixels.
 * Dumps: dump_pred_ridge.bin, dump_pred_logistic.bin, dump_pred_knn.bin
 * (int32 [ntest]), dump_testy.bin (int32 [ntest]), dump_km_labels.bin
 * (int32 [nv]). meta: nv H W nclass nelig ntrain ntest. */

static int mode_e2e(int argc, char **argv)
{
    mode_args_t a;
    const char *spat_ckpt, *spec_ckpt, *cube_path, *outdir;
    hscl_cube_t cube;
    struct hscl_ocl ocl;
    struct pth_file *pf_spat = NULL, *pf_spec = NULL;
    struct hscl_spat *spat = NULL;
    struct hscl_spec *spec = NULL;
    hscl_feat_opts_t fopts;
    hscl_feat_result_t *f = NULL;
    hscl_labels_t *lab = NULL;
    float *X = NULL, *Xtr = NULL, *Xte = NULL;
    int *y_all = NULL, *ytr = NULL, *yte = NULL;
    int *pred = NULL;
    int H, W, p, w, rc = 1;
    int nv = 0, nelig = 0, ntrain = 0, ntest = 0, i, dim;
    size_t nn;
    hscl_mat_t M;
    char path[1024];

    if (mode_parse(&a, argc, argv, 6))
        return 2;
    spat_ckpt = a.pos[0];
    spec_ckpt = a.pos[1];
    cube_path = a.pos[2];
    H = atoi(a.pos[3]);
    W = atoi(a.pos[4]);
    outdir = a.pos[5];
    if (H < 1 || W < 1) {
        fprintf(stderr, "bad H / W\n");
        return 2;
    }

    memset(&cube, 0, sizeof(cube));
    cube.width = W;
    cube.height = H;
    cube.bands = HSCL_SPAT_IN_CHANS;
    cube.data = read_file_f(cube_path, &nn);
    if (!cube.data || nn != (size_t)H * W * HSCL_SPAT_IN_CHANS) {
        fprintf(stderr, "%s: expected %d floats\n", cube_path,
                H * W * HSCL_SPAT_IN_CHANS);
        free(cube.data);
        return 1;
    }
    /* The fixed synthetic georeferencing of the P6 tests; the polygon
     * labels are rasterised against it. */
    cube.has_georef = 1;
    cube.north = 1000.0;
    cube.west = 2000.0;
    cube.ew_res = 2.0;
    cube.ns_res = 3.0;
    cube.south = cube.north - H * cube.ns_res;
    cube.east = cube.west + W * cube.ew_res;
    cube.proj = 32631;
    cube.zone = 31;
    snprintf(cube.source, sizeof(cube.source), "test:synthetic");

    if (hscl_ocl_init(&ocl, NULL, NULL) != HSCL_OK) {
        printf("code %d\n", hscl_errcode());
        fprintf(stderr, "%s\n", hscl_errmsg());
        free(cube.data);
        return 1;
    }
    if (pth_open(&pf_spat, spat_ckpt) != HSCL_OK ||
        pth_open(&pf_spec, spec_ckpt) != HSCL_OK) {
        printf("code %d\n", hscl_errcode());
        fprintf(stderr, "%s\n", hscl_errmsg());
        rc = 1;
        goto ocl_done;
    }
    if (hscl_spat_load(&spat, pf_spat, &ocl) != HSCL_OK ||
        hscl_spec_load(&spec, pf_spec, &ocl) != HSCL_OK) {
        printf("code %d\n", hscl_errcode());
        fprintf(stderr, "%s\n", hscl_errmsg());
        rc = 1;
        goto ocl_done;
    }

    hscl_feat_opts_default(&fopts); /* every output path NULL: the
                                       products stay in memory */
    if (hscl_feat_run(&cube, &fopts, &ocl, spat, spec, NULL, &f) != HSCL_OK) {
        printf("code %d\n", hscl_errcode());
        fprintf(stderr, "%s\n", hscl_errmsg());
        rc = 1;
        goto ocl_done;
    }

    /* The dense pixels as one matrix, row-major over the valid
     * pixels (the order tests/test_heads.py replicates). */
    dim = f->dense_dim;
    for (p = 0; p < H * W; p++)
        nv += f->dense_valid[p] ? 1 : 0;
    X = malloc((size_t)nv * dim * sizeof(float));
    if (!X) {
        rc = 1;
        goto ocl_done;
    }
    for (p = 0, w = 0; p < H * W; p++) {
        if (!f->dense_valid[p])
            continue;
        memcpy(X + (size_t)w * dim, f->dense + (size_t)p * dim,
               (size_t)dim * sizeof(float));
        w++;
    }

    /* k-means on the dense pixels (k = 2, fixed seed). */
    {
        hscl_kmeans_opts_t kopts;
        hscl_kmeans_t *km = NULL;

        M.n = nv;
        M.dim = dim;
        M.data = X;
        M.valid = NULL;
        hscl_kmeans_opts_default(&kopts);
        kopts.k = 2;
        kopts.seed = 7;
        if (hscl_kmeans_fit(&M, &kopts, &km) != HSCL_OK) {
            printf("code %d\n", hscl_errcode());
            fprintf(stderr, "%s\n", hscl_errmsg());
            rc = 1;
            goto ocl_done;
        }
        if (outpath(path, sizeof(path), outdir, "dump_km_labels.bin"))
            rc = 1;
        else
            rc = write_file_i32(path, km->labels, (size_t)nv);
        hscl_kmeans_free(km);
        if (rc)
            goto ocl_done;
    }

    /* Polygon labels + the probes (optional). */
    if (a.poly) {
        const double gt[6] = {2000.0, 2.0, 0.0, 1000.0, 0.0, -3.0};
        hscl_probe_ridge_t *pr = NULL;
        hscl_probe_logistic_t *pl = NULL;
        hscl_knn_t *kn = NULL;
        int *elig;

        if (hscl_labels_read_polygons(a.poly, W, H, gt, a.field, a.class_arg,
                                      &lab) != HSCL_OK) {
            printf("code %d\n", hscl_errcode());
            fprintf(stderr, "%s\n", hscl_errmsg());
            rc = 1;
            goto ocl_done;
        }
        y_all = malloc((size_t)nv * sizeof(int));
        elig = malloc((size_t)nv * sizeof(int));
        if (!y_all || !elig) {
            rc = 1;
            goto ocl_done;
        }
        for (p = 0, w = 0; p < H * W; p++) {
            if (!f->dense_valid[p])
                continue;
            y_all[w] = lab->cls[p];
            if (y_all[w] >= 0)
                elig[nelig++] = w;
            w++;
        }
        for (i = 0; i < nelig; i++)
            if (i % 5 == 2)
                ntest++;
        ntrain = nelig - ntest;
        Xtr = malloc((size_t)ntrain * dim * sizeof(float));
        Xte = malloc((size_t)ntest * dim * sizeof(float));
        ytr = malloc((size_t)ntrain * sizeof(int));
        yte = malloc((size_t)ntest * sizeof(int));
        if (!Xtr || !Xte || !ytr || !yte) {
            rc = 1;
            goto ocl_done;
        }
        for (i = 0, w = 0, p = 0; i < nelig; i++) {
            const int row = elig[i];
            const int hold = (i % 5 == 2);

            memcpy(hold ? Xte + (size_t)p * dim : Xtr + (size_t)w * dim,
                   X + (size_t)row * dim, (size_t)dim * sizeof(float));
            *(hold ? &yte[p] : &ytr[w]) = y_all[row];
            if (hold)
                p++;
            else
                w++;
        }

        M.n = ntrain;
        M.dim = dim;
        M.data = Xtr;
        M.valid = NULL;
        if (hscl_probe_ridge_fit(&M, ytr, ntrain, 1.0, &pr) != HSCL_OK ||
            hscl_probe_logistic_fit(&M, ytr, ntrain, NULL, &pl) != HSCL_OK) {
            printf("code %d\n", hscl_errcode());
            fprintf(stderr, "%s\n", hscl_errmsg());
            rc = 1;
            goto ocl_done;
        }
        hscl_knn_opts_t kopts;

        hscl_knn_opts_default(&kopts);
        kopts.k = 5;
        if (hscl_knn_fit(&M, ytr, ntrain, &kopts, &kn) != HSCL_OK) {
            printf("code %d\n", hscl_errcode());
            fprintf(stderr, "%s\n", hscl_errmsg());
            rc = 1;
            goto ocl_done;
        }

        M.n = ntest;
        M.data = Xte;
        pred = malloc((size_t)ntest * sizeof(int));
        if (!pred) {
            rc = 1;
            goto ocl_done;
        }
        rc = 0;
        if (hscl_probe_ridge_predict(pr, &M, pred) != HSCL_OK ||
            hscl_probe_logistic_predict(pl, &M, pred) != HSCL_OK) {
            printf("code %d\n", hscl_errcode());
            rc = 1;
            goto ocl_done;
        }
        /* The three dumps are written one after the other: predict
         * into pred, dump, predict again. */
        if (outpath(path, sizeof(path), outdir, "dump_pred_ridge.bin"))
            rc = 1;
        else
            rc = write_file_i32(path, pred, (size_t)ntest);
        if (hscl_probe_logistic_predict(pl, &M, pred) != HSCL_OK)
            rc = 1;
        if (!rc &&
            outpath(path, sizeof(path), outdir, "dump_pred_logistic.bin"))
            rc = 1;
        if (!rc)
            rc = write_file_i32(path, pred, (size_t)ntest);
        if (hscl_knn_predict(kn, &M, pred) != HSCL_OK)
            rc = 1;
        if (!rc && outpath(path, sizeof(path), outdir, "dump_pred_knn.bin"))
            rc = 1;
        if (!rc)
            rc = write_file_i32(path, pred, (size_t)ntest);
        if (!rc && outpath(path, sizeof(path), outdir, "dump_testy.bin"))
            rc = 1;
        if (!rc)
            rc = write_file_i32(path, yte, (size_t)ntest);
        hscl_probe_ridge_free(pr);
        hscl_probe_logistic_free(pl);
        hscl_knn_free(kn);
        free(pred);
        pred = NULL;
        if (rc) {
            printf("code %d\n", HSCL_E_IO);
            goto ocl_done;
        }
        free(elig);
        elig = NULL;
    }

    printf("code 0\n");
    printf("meta %d %d %d %d %d %d %d\n", nv, H, W, lab ? lab->nclass : 0,
           nelig, ntrain, ntest);
    rc = 0;

ocl_done:
    hscl_labels_free(lab);
    hscl_feat_result_free(f);
    hscl_spec_free(spec);
    hscl_spat_free(spat);
    pth_close(pf_spec);
    pth_close(pf_spat);
    hscl_ocl_free(&ocl);
    free(X);
    free(Xtr);
    free(Xte);
    free(y_all);
    free(ytr);
    free(yte);
    free(pred);
    free(cube.data);
    return rc;
}

/* ------------------------------------------------------------------ */

static void usage(void)
{
    fprintf(stderr,
            "usage: test_heads <mode> ...\n"
            "  kmeans   IN N DIM OUT [--k K] [--euclidean] [--seed S]\n"
            "           [--max-iter M] [--valid V]\n"
            "  ridge    IN N DIM Y LAMBDA OUT [--valid V]\n"
            "  logistic IN N DIM Y OUT [--lambda L] [--max-iter M]\n"
            "           [--tol T] [--valid V]\n"
            "  lgrad    IN N DIM Y W OUT [--lambda L] [--valid V]\n"
            "  knn      TRAIN NTRAIN DIM YTRAIN QUERY NQ OUT [--valid V]\n"
            "           [--validq VQ] [--k K] [--weighted]\n"
            "  change   A B N DIM OUT [--valida VA] [--validb VB]\n"
            "  search   Q DIM DB N OUT [--valid V] [--topk K]\n"
            "  mean     IN N DIM MASK OUT [--valid V]\n"
            "  lraster  PATH W H OUT\n"
            "  mklabels PATH W H IN\n"
            "  lpoly    PATH W H OUT --gt GT0 GT1 GT3 GT5 [--field N]\n"
            "           [--class K]\n"
            "  ltiles   CLS W H NTILE X0 Y0 NT OUT\n"
            "  e2e      SPAT SPEC CUBE H W OUT [--poly F] [--field N]\n"
            "           [--class K]\n");
}

int main(int argc, char **argv)
{
    if (argc < 2) {
        usage();
        return 2;
    }
    if (strcmp(argv[1], "kmeans") == 0)
        return mode_kmeans(argc - 1, argv + 1);
    if (strcmp(argv[1], "ridge") == 0)
        return mode_ridge(argc - 1, argv + 1);
    if (strcmp(argv[1], "logistic") == 0)
        return mode_logistic(argc - 1, argv + 1);
    if (strcmp(argv[1], "lgrad") == 0)
        return mode_lgrad(argc - 1, argv + 1);
    if (strcmp(argv[1], "knn") == 0)
        return mode_knn(argc - 1, argv + 1);
    if (strcmp(argv[1], "change") == 0)
        return mode_change(argc - 1, argv + 1);
    if (strcmp(argv[1], "search") == 0)
        return mode_search(argc - 1, argv + 1);
    if (strcmp(argv[1], "mean") == 0)
        return mode_mean(argc - 1, argv + 1);
    if (strcmp(argv[1], "lraster") == 0)
        return mode_lraster(argc - 1, argv + 1);
    if (strcmp(argv[1], "mklabels") == 0)
        return mode_mklabels(argc - 1, argv + 1);
    if (strcmp(argv[1], "lpoly") == 0)
        return mode_lpoly(argc - 1, argv + 1);
    if (strcmp(argv[1], "ltiles") == 0)
        return mode_ltiles(argc - 1, argv + 1);
    if (strcmp(argv[1], "e2e") == 0)
        return mode_e2e(argc - 1, argv + 1);
    usage();
    return 2;
}