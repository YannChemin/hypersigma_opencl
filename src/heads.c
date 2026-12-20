/****************************************************************************
 *
 * MODULE:       hscl
 * AUTHOR(S):    Yann Chemin <dr.yann.chemin gmail.com>
 * PURPOSE:      P7 host-side heads: k-means (k-means++ / Lloyd), the
 *               ridge / multinomial-logistic / k-NN probe, the cosine
 *               change map and the cosine search, plus their helpers.
 *               Pure host computation on the feature matrices (no
 *               OpenCL, no file IO): see src/heads.h for the API and
 *               src/labels.c for the label inputs of the probe.
 *
 * SPDX-License-Identifier: Unlicense
 *
 *****************************************************************************/

#include "heads.h"

#include "err.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* ------------------------------------------------------------------ */
/* Small helpers. */

/* splitmix64: the fixed-seed RNG of the k-means++ init (the same seed
 * gives the same run, as the TODO requires). */
typedef struct hscl_rng {
    unsigned long long s;
} hscl_rng_t;

static unsigned long long rng_u64(hscl_rng_t *r)
{
    unsigned long long z = (r->s += 0x9E3779B97F4A7C15ULL);

    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static double rng_u01(hscl_rng_t *r)
{
    return (double)(rng_u64(r) >> 11) * (1.0 / 9007199254740992.0);
}

/* Number of usable rows of X (valid NULL = all). */
static int mat_nvalid(const hscl_mat_t *X)
{
    int i, n = 0;

    if (!X->valid)
        return X->n;
    for (i = 0; i < X->n; i++)
        n += X->valid[i] ? 1 : 0;
    return n;
}

/* nclass = max(y) + 1 over the valid rows; HSCL_E_RANGE when a valid
 * label is negative or no row is valid. */
static int y_nclass(const int *y, int n, const unsigned char *valid)
{
    int i, C = 0;

    for (i = 0; i < n; i++) {
        if (valid && !valid[i])
            continue;
        if (y[i] < 0)
            return HSCL_E_RANGE;
        if (y[i] >= C)
            C = y[i] + 1;
    }
    if (C == 0)
        return HSCL_E_RANGE; /* nothing to fit on */
    return C;
}

static int mat_check(const hscl_mat_t *X)
{
    if (!X || !X->data || X->n <= 0 || X->dim <= 0) {
        hscl_set_error(HSCL_E_RANGE,
                       "hscl: bad feature matrix "
                       "(n %d, dim %d)",
                       X ? X->n : -1, X ? X->dim : -1);
        return 0;
    }
    return 1;
}

/* ------------------------------------------------------------------ */
/* Top-k of a float vector: descending, ties by smaller index, non-
 * finite values never selected. Bounded insertion, O(n k). */

static int topk_bounded(const float *vals, int n, int k, int *idx, float *val)
{
    int i, j, count = 0;

    for (i = 0; i < n; i++) {
        const float v = vals[i];
        int pos;

        if (!isfinite(v))
            continue;
        if (count == k) {
            if (!(v > val[k - 1]))
                continue; /* an earlier (smaller-index) equal is in */
            pos = k - 1;
        }
        else {
            pos = count;
        }
        while (pos > 0 && val[pos - 1] < v)
            pos--;
        /* shift [pos, end) one slot up; end is count when the list
         * is not full yet (slot count is free), k - 1 otherwise */
        for (j = (count < k ? count : k - 1); j > pos; j--) {
            val[j] = val[j - 1];
            idx[j] = idx[j - 1];
        }
        val[pos] = v;
        idx[pos] = i;
        if (count < k)
            count++;
    }
    return count;
}

int hscl_topk(const float *sims, int n, int k, int *idx, float *val)
{
    if (!sims || n < 0 || k <= 0 || !idx || !val) {
        hscl_set_error(HSCL_E_RANGE, "hscl_topk: bad args (n %d, k %d)", n, k);
        return HSCL_E_RANGE;
    }
    if (k > n)
        k = n;
    return topk_bounded(sims, n, k, idx, val);
}

/* ------------------------------------------------------------------ */
/* k-means. */

void hscl_kmeans_opts_default(hscl_kmeans_opts_t *opts)
{
    if (!opts)
        return;
    memset(opts, 0, sizeof(*opts));
}

void hscl_kmeans_free(hscl_kmeans_t *c)
{
    if (!c)
        return;
    free(c->centroids);
    free(c->labels);
    free(c);
}

int hscl_kmeans_fit(const hscl_mat_t *X, const hscl_kmeans_opts_t *opts,
                    hscl_kmeans_t **out)
{
    hscl_kmeans_t *res = NULL;
    hscl_rng_t rng;
    float *W = NULL;  /* working space [n, dim] (normalised or not) */
    float *d2 = NULL; /* [nv] squared distances for the ++ sampling */
    int *vidx = NULL; /* valid row indices */
    int *cent_idx = NULL;
    int *counts = NULL;
    double *sums = NULL;
    int i, c, d, j, iter, nv, max_iter;

    *out = NULL;
    if (!mat_check(X) || !opts)
        return HSCL_E_RANGE;
    nv = mat_nvalid(X);
    if (nv == 0) {
        hscl_set_error(HSCL_E_RANGE, "hscl_kmeans_fit: no valid rows");
        return HSCL_E_RANGE;
    }
    if (opts->k <= 0 || opts->k > nv) {
        hscl_set_error(HSCL_E_RANGE,
                       "hscl_kmeans_fit: k %d not in "
                       "[1, %d]",
                       opts->k, nv);
        return HSCL_E_RANGE;
    }
    max_iter = opts->max_iter > 0 ? opts->max_iter : 300;

    res = calloc(1, sizeof(*res));
    W = malloc((size_t)X->n * X->dim * sizeof(float));
    d2 = malloc((size_t)nv * sizeof(double));
    vidx = malloc((size_t)nv * sizeof(int));
    cent_idx = malloc((size_t)opts->k * sizeof(int));
    counts = calloc((size_t)opts->k, sizeof(int));
    sums = calloc((size_t)opts->k * X->dim, sizeof(double));
    res->centroids = malloc((size_t)opts->k * X->dim * sizeof(float));
    res->labels = calloc((size_t)X->n, sizeof(int));
    if (!res || !W || !d2 || !vidx || !cent_idx || !counts || !sums ||
        !res->centroids || !res->labels) {
        hscl_set_error(HSCL_E_MEM, "hscl_kmeans_fit: out of memory");
        goto mem;
    }

    /* Working space: the rows as the fit sees them. Cosine mode
     * (default): unit-norm rows, so Euclidean assignment == cosine
     * assignment (spherical k-means); zero-norm rows stay zero. The
     * centroids come out in this space. */
    {
        int w = 0;

        for (i = 0; i < X->n; i++) {
            const float *src = X->data + (size_t)i * X->dim;
            float *dst = W + (size_t)i * X->dim;
            double nrm = 0.0;

            if (X->valid && !X->valid[i]) {
                res->labels[i] = -1;
                continue;
            }
            vidx[w++] = i;
            if (opts->euclidean) {
                memcpy(dst, src, (size_t)X->dim * sizeof(float));
                continue;
            }
            for (d = 0; d < X->dim; d++)
                nrm += (double)src[d] * src[d];
            nrm = sqrt(nrm);
            if (nrm > 0.0) {
                for (d = 0; d < X->dim; d++)
                    dst[d] = (float)(src[d] / nrm);
            }
            else {
                memset(dst, 0, (size_t)X->dim * sizeof(float));
            }
        }
    }

    /* k-means++ init: the first centre uniform among the valid rows,
     * each next one with probability proportional to its squared
     * distance to the nearest chosen centre. */
    rng.s = opts->seed;
    cent_idx[0] = vidx[(int)(rng_u01(&rng) * (double)nv) % nv];
    for (c = 1; c < opts->k; c++) {
        double total = 0.0;
        int pick = -1;

        for (i = 0; i < nv; i++) {
            const float *w = W + (size_t)vidx[i] * X->dim;
            double best = INFINITY;

            for (j = 0; j < c; j++) {
                const float *ct = W + (size_t)cent_idx[j] * X->dim;
                double acc = 0.0;

                for (d = 0; d < X->dim; d++) {
                    const double t = (double)w[d] - ct[d];

                    acc += t * t;
                }
                if (acc < best)
                    best = acc;
            }
            d2[i] = best;
            total += best;
        }
        if (!(total > 0.0)) {
            pick = (int)(rng_u01(&rng) * (double)nv) % nv;
        }
        else {
            const double u = rng_u01(&rng) * total;
            double acc = 0.0;

            for (i = 0; i < nv; i++) {
                acc += d2[i];
                if (u <= acc) {
                    pick = i;
                    break;
                }
            }
            if (pick < 0)
                pick = nv - 1;
        }
        cent_idx[c] = vidx[pick];
    }
    for (c = 0; c < opts->k; c++)
        memcpy(res->centroids + (size_t)c * X->dim,
               W + (size_t)cent_idx[c] * X->dim,
               (size_t)X->dim * sizeof(float));

    /* Lloyd: assign to the nearest centre, re-centre on the members
     * (an empty cluster keeps its centre). */
    for (iter = 0; iter < max_iter; iter++) {
        int changed = 0;

        memset(counts, 0, (size_t)opts->k * sizeof(int));
        for (i = 0; i < nv; i++) {
            const float *w = W + (size_t)vidx[i] * X->dim;
            double best = INFINITY;
            int bestc = 0;

            for (j = 0; j < opts->k; j++) {
                const float *ct = res->centroids + (size_t)j * X->dim;
                double acc = 0.0;

                for (d = 0; d < X->dim; d++) {
                    const double t = (double)w[d] - ct[d];

                    acc += t * t;
                }
                if (acc < best) {
                    best = acc;
                    bestc = j;
                }
            }
            if (res->labels[vidx[i]] != bestc) {
                res->labels[vidx[i]] = bestc;
                changed = 1;
            }
            counts[bestc]++;
        }
        if (!changed && iter > 0)
            break;

        memset(sums, 0, (size_t)opts->k * X->dim * sizeof(double));
        for (i = 0; i < nv; i++) {
            const float *w = W + (size_t)vidx[i] * X->dim;
            double *s = sums + (size_t)res->labels[vidx[i]] * X->dim;

            for (d = 0; d < X->dim; d++)
                s[d] += w[d];
        }
        for (c = 0; c < opts->k; c++) {
            if (counts[c] == 0)
                continue; /* keep the previous centre */
            for (d = 0; d < X->dim; d++)
                res->centroids[(size_t)c * X->dim + d] =
                    (float)(sums[(size_t)c * X->dim + d] / counts[c]);
        }
        res->iters = iter + 1; /* centroid updates completed */
    }

    /* Inertia in the working space. */
    res->inertia = 0.0;
    for (i = 0; i < nv; i++) {
        const float *w = W + (size_t)vidx[i] * X->dim;
        const float *ct =
            res->centroids + (size_t)res->labels[vidx[i]] * X->dim;
        double acc = 0.0;

        for (d = 0; d < X->dim; d++) {
            const double t = (double)w[d] - ct[d];

            acc += t * t;
        }
        res->inertia += acc;
    }

    res->k = opts->k;
    res->dim = X->dim;
    free(W);
    free(d2);
    free(vidx);
    free(cent_idx);
    free(counts);
    free(sums);
    *out = res;
    return HSCL_OK;

mem:
    free(W);
    free(d2);
    free(vidx);
    free(cent_idx);
    free(counts);
    free(sums);
    hscl_kmeans_free(res);
    return HSCL_E_MEM;
}

/* ------------------------------------------------------------------ */
/* Probe: ridge, closed form. */

/* Cholesky-factor A (p x p, symmetric positive definite, overwritten
 * by its factor) and solve A Z = B: column c of B lives at
 * B[d * pcol + c]. Returns 0 on success, 1 when A is not positive
 * definite. */
static int chol_solve(double *A, int p, double *B, int pcol, int ncol)
{
    int i, j, k, c;

    for (i = 0; i < p; i++) {
        for (j = 0; j <= i; j++) {
            double s = A[(size_t)i * p + j];

            for (k = 0; k < j; k++)
                s -= A[(size_t)i * p + k] * A[(size_t)j * p + k];
            if (i == j) {
                if (!(s > 0.0) || !isfinite(s))
                    return 1;
                A[(size_t)i * p + i] = sqrt(s);
            }
            else {
                A[(size_t)i * p + j] = s / A[(size_t)j * p + j];
            }
        }
    }
    for (i = 0; i < p; i++) /* U = L^T, once the factor is complete */
        for (j = i + 1; j < p; j++)
            A[(size_t)i * p + j] = A[(size_t)j * p + i];
    for (c = 0; c < ncol; c++) {
        double *b = B + c;

        for (i = 0; i < p; i++) { /* L Z = b */
            double s = b[(size_t)i * pcol];

            for (j = 0; j < i; j++)
                s -= A[(size_t)i * p + j] * b[(size_t)j * pcol];
            b[(size_t)i * pcol] = s / A[(size_t)i * p + i];
        }
        for (i = p - 1; i >= 0; i--) { /* U Z = b */
            double s = b[(size_t)i * pcol];

            for (j = i + 1; j < p; j++)
                s -= A[(size_t)i * p + j] * b[(size_t)j * pcol];
            b[(size_t)i * pcol] = s / A[(size_t)i * p + i];
        }
    }
    return 0;
}

void hscl_probe_ridge_free(hscl_probe_ridge_t *p)
{
    if (!p)
        return;
    free(p->w);
    free(p);
}

int hscl_probe_ridge_fit(const hscl_mat_t *X, const int *y, int n,
                         double lambda, hscl_probe_ridge_t **out)
{
    hscl_probe_ridge_t *res = NULL;
    double *A = NULL, *B = NULL;
    int i, c, d, p, C;

    *out = NULL;
    if (!mat_check(X) || !y)
        return HSCL_E_RANGE;
    if (!(lambda > 0.0)) {
        hscl_set_error(HSCL_E_RANGE,
                       "hscl_probe_ridge_fit: lambda %g "
                       "must be > 0",
                       lambda);
        return HSCL_E_RANGE;
    }
    C = y_nclass(y, n, X->valid);
    if (C < 0) {
        hscl_set_error(HSCL_E_RANGE, "hscl_probe_ridge_fit: bad labels");
        return HSCL_E_RANGE;
    }
    p = X->dim + 1; /* the intercept column is last, unpenalised */

    res = calloc(1, sizeof(*res));
    A = calloc((size_t)p * p, sizeof(double));
    B = calloc((size_t)p * C, sizeof(double));
    res->w = calloc((size_t)C * p, sizeof(float));
    if (!res || !A || !B || !res->w) {
        hscl_set_error(HSCL_E_MEM, "hscl_probe_ridge_fit: out of memory");
        goto mem;
    }

    /* A = Xaug^T Xaug + lambda diag(0, 1, ..., 1) (lower triangle,
     * the augmented row is [x, 1]); B = Xaug^T Y, Y the one-hot
     * labels. */
    for (i = 0; i < n; i++) {
        const float *x;

        if (X->valid && !X->valid[i])
            continue;
        x = X->data + (size_t)i * X->dim;
        for (d = 0; d < p; d++) {
            const double xd = d < X->dim ? x[d] : 1.0;
            double *ar = A + (size_t)d * p;

            for (c = 0; c <= d; c++) {
                const double xc = c < X->dim ? x[c] : 1.0;

                ar[c] += xd * xc;
            }
        }
        for (d = 0; d < p; d++) {
            const double xd = d < X->dim ? x[d] : 1.0;

            B[(size_t)d * C + y[i]] += xd;
        }
    }
    for (d = 0; d < X->dim; d++)
        A[(size_t)d * p + d] += lambda;

    if (chol_solve(A, p, B, C, C) != 0) {
        hscl_set_error(HSCL_E_INTERNAL,
                       "hscl_probe_ridge_fit: normal equations not "
                       "positive definite");
        goto mem;
    }

    /* B held the solution column-major ([p, C]); w is [C, p]. */
    res->nclass = C;
    for (c = 0; c < C; c++)
        for (d = 0; d < p; d++)
            res->w[(size_t)c * p + d] = (float)B[(size_t)d * C + c];

    free(A);
    free(B);
    *out = res;
    return HSCL_OK;

mem:
    free(A);
    free(B);
    hscl_probe_ridge_free(res);
    return HSCL_E_MEM;
}

int hscl_probe_ridge_predict(const hscl_probe_ridge_t *p, const hscl_mat_t *X,
                             int *out)
{
    int i, c, d;

    if (!p || !X || !out || !mat_check(X))
        return HSCL_E_RANGE;
    for (i = 0; i < X->n; i++) {
        const float *x = X->data + (size_t)i * X->dim;
        double best = -INFINITY;
        int bestc = -1;

        if (X->valid && !X->valid[i]) {
            out[i] = -1;
            continue;
        }
        for (c = 0; c < p->nclass; c++) {
            const float *w = p->w + (size_t)c * (X->dim + 1);
            double s = w[X->dim]; /* intercept */

            for (d = 0; d < X->dim; d++)
                s += (double)w[d] * x[d];
            if (s > best) { /* ties: smallest class */
                best = s;
                bestc = c;
            }
        }
        out[i] = bestc;
    }
    return HSCL_OK;
}

/* ------------------------------------------------------------------ */
/* Probe: multinomial logistic, L-BFGS. */

void hscl_probe_logistic_opts_default(hscl_probe_logistic_opts_t *opts)
{
    if (!opts)
        return;
    memset(opts, 0, sizeof(*opts));
    opts->lambda = 1e-4;
    opts->max_iter = 500;
    opts->tol = 1e-7;
}

void hscl_probe_logistic_free(hscl_probe_logistic_t *p)
{
    if (!p)
        return;
    free(p->w);
    free(p);
}

/* The objective and its gradient: mean negative log-likelihood +
 * lambda / 2 times the squared feature weights (the intercept is
 * unpenalised). w [C, dim + 1] row-major; grad filled when not NULL;
 * scratch [C] caller-owned. nv > 0 is the caller's duty. */
static double logi_fg(const double *w, int C, int dim, const float *X, int n,
                      const unsigned char *valid, const int *y, double lambda,
                      double *grad, double *scratch)
{
    const int p = C * (dim + 1);
    double loss = 0.0;
    int i, c, d, nv = 0;

    if (grad)
        memset(grad, 0, (size_t)p * sizeof(double));
    for (i = 0; i < n; i++)
        nv += (valid && !valid[i]) ? 0 : 1;

    for (i = 0; i < n; i++) {
        const float *x;
        double mx = -INFINITY, lse = 0.0;
        int yi;

        if (valid && !valid[i])
            continue;
        x = X + (size_t)i * dim;
        yi = y[i];
        for (c = 0; c < C; c++) {
            const double *wc = w + (size_t)c * (dim + 1);
            double z = wc[dim];

            for (d = 0; d < dim; d++)
                z += wc[d] * x[d];
            scratch[c] = z;
            if (z > mx)
                mx = z;
        }
        for (c = 0; c < C; c++)
            lse += exp(scratch[c] - mx);
        lse = log(lse) + mx;
        loss -= scratch[yi] - lse;
        if (grad) {
            for (c = 0; c < C; c++) {
                double gc = exp(scratch[c] - lse);
                double *gp = grad + (size_t)c * (dim + 1);

                if (c == yi)
                    gc -= 1.0;
                gc /= (double)nv;
                for (d = 0; d < dim; d++)
                    gp[d] += gc * x[d];
                gp[dim] += gc;
            }
        }
    }
    loss /= (double)nv;
    for (c = 0; c < C; c++) {
        const double *wc = w + (size_t)c * (dim + 1);
        double *gp = grad ? grad + (size_t)c * (dim + 1) : NULL;

        for (d = 0; d < dim; d++) {
            loss += 0.5 * lambda * wc[d] * wc[d];
            if (gp)
                gp[d] += lambda * wc[d];
        }
    }
    return loss;
}

/* L-BFGS history: circular buffer of m (s, y) pairs. */
typedef struct hscl_lbfgs {
    int m, p, count, head;
    double *s, *y, *rho, *alpha;
} hscl_lbfgs_t;

static void lbfgs_free(hscl_lbfgs_t *h)
{
    if (!h)
        return;
    free(h->s);
    free(h->y);
    free(h->rho);
    free(h->alpha);
    free(h);
}

static hscl_lbfgs_t *lbfgs_new(int m, int p)
{
    hscl_lbfgs_t *h = calloc(1, sizeof(*h));

    if (!h)
        return NULL;
    h->m = m;
    h->p = p;
    h->s = calloc((size_t)m * p, sizeof(double));
    h->y = calloc((size_t)m * p, sizeof(double));
    h->rho = calloc((size_t)m, sizeof(double));
    h->alpha = calloc((size_t)m, sizeof(double));
    if (!h->s || !h->y || !h->rho || !h->alpha) {
        lbfgs_free(h);
        return NULL;
    }
    return h;
}

static void lbfgs_reset(hscl_lbfgs_t *h)
{
    h->count = 0;
    h->head = 0;
}

static void lbfgs_push(hscl_lbfgs_t *h, const double *s, const double *y,
                       double sy)
{
    double *hs = h->s + (size_t)h->head * h->p;
    double *hy = h->y + (size_t)h->head * h->p;

    memcpy(hs, s, (size_t)h->p * sizeof(double));
    memcpy(hy, y, (size_t)h->p * sizeof(double));
    h->rho[h->head] = 1.0 / sy;
    h->head = (h->head + 1) % h->m;
    if (h->count < h->m)
        h->count++;
}

/* dir = -H g by the two-loop recursion; alpha[] is the h->alpha slot. */
static void lbfgs_direction(hscl_lbfgs_t *h, const double *g, double *dir)
{
    const int p = h->p, m = h->m;
    int t, j;

    memcpy(dir, g, (size_t)p * sizeof(double));
    for (t = 0; t < h->count; t++) { /* newest -> oldest */
        const int i = (h->head - 1 - t + 2 * m) % m;
        const double *si = h->s + (size_t)i * p;
        const double *yi = h->y + (size_t)i * p;
        double dot = 0.0, alpha;

        for (j = 0; j < p; j++)
            dot += si[j] * dir[j];
        alpha = h->rho[i] * dot;
        h->alpha[i] = alpha;
        for (j = 0; j < p; j++)
            dir[j] -= alpha * yi[j];
    }
    if (h->count > 0) { /* H0 = (s.y) / (y.y) from the last pair */
        const int i = (h->head - 1 + m) % m;
        const double *yi = h->y + (size_t)i * p;
        double yy = 0.0;

        for (j = 0; j < p; j++)
            yy += yi[j] * yi[j];
        if (yy > 0.0) {
            const double gamma = 1.0 / (h->rho[i] * yy);

            for (j = 0; j < p; j++)
                dir[j] *= gamma;
        }
    }
    for (t = h->count - 1; t >= 0; t--) { /* oldest -> newest */
        const int i = (h->head - h->count + t + 2 * m) % m;
        const double *si = h->s + (size_t)i * p;
        const double *yi = h->y + (size_t)i * p;
        double dot = 0.0, beta, th;

        for (j = 0; j < p; j++)
            dot += yi[j] * dir[j];
        beta = h->rho[i] * dot;
        th = h->alpha[i] - beta;
        for (j = 0; j < p; j++)
            dir[j] += si[j] * th;
    }
    for (j = 0; j < p; j++)
        dir[j] = -dir[j];
}

int hscl_probe_logistic_fit(const hscl_mat_t *X, const int *y, int n,
                            const hscl_probe_logistic_opts_t *opts,
                            hscl_probe_logistic_t **out)
{
    hscl_probe_logistic_t *res = NULL;
    hscl_probe_logistic_opts_t o;
    hscl_lbfgs_t *h = NULL;
    double *w = NULL, *g = NULL, *gn = NULL, *dir = NULL, *wt = NULL;
    double *sbuf = NULL, *ybuf = NULL, *scratch = NULL;
    int i, iter, p, C, max_iter;
    double lambda, tol, f, f_new, gd, t, sy;

    *out = NULL;
    if (!mat_check(X) || !y)
        return HSCL_E_RANGE;
    hscl_probe_logistic_opts_default(&o);
    if (opts) {
        if (opts->lambda > 0.0)
            o.lambda = opts->lambda;
        else if (opts->lambda < 0.0) {
            hscl_set_error(HSCL_E_RANGE,
                           "hscl_probe_logistic_fit: lambda %g < 0",
                           opts->lambda);
            return HSCL_E_RANGE;
        }
        if (opts->max_iter > 0)
            o.max_iter = opts->max_iter;
        else if (opts->max_iter < 0) {
            hscl_set_error(HSCL_E_RANGE,
                           "hscl_probe_logistic_fit: max_iter %d < 0",
                           opts->max_iter);
            return HSCL_E_RANGE;
        }
        if (opts->tol > 0.0)
            o.tol = opts->tol;
        else if (opts->tol < 0.0) {
            hscl_set_error(HSCL_E_RANGE, "hscl_probe_logistic_fit: tol %g < 0",
                           opts->tol);
            return HSCL_E_RANGE;
        }
    }
    lambda = o.lambda;
    tol = o.tol;
    max_iter = o.max_iter;
    C = y_nclass(y, n, X->valid);
    if (C < 0) {
        hscl_set_error(HSCL_E_RANGE, "hscl_probe_logistic_fit: bad labels");
        return HSCL_E_RANGE;
    }
    if (mat_nvalid(X) == 0) {
        hscl_set_error(HSCL_E_RANGE, "hscl_probe_logistic_fit: no valid rows");
        return HSCL_E_RANGE;
    }
    p = C * (X->dim + 1);

    res = calloc(1, sizeof(*res));
    w = calloc((size_t)p, sizeof(double));
    g = malloc((size_t)p * sizeof(double));
    gn = malloc((size_t)p * sizeof(double));
    dir = malloc((size_t)p * sizeof(double));
    wt = malloc((size_t)p * sizeof(double));
    sbuf = malloc((size_t)p * sizeof(double));
    ybuf = malloc((size_t)p * sizeof(double));
    scratch = malloc((size_t)C * sizeof(double));
    h = lbfgs_new(10, p);
    res->w = calloc((size_t)p, sizeof(float));
    if (!res || !w || !g || !gn || !dir || !wt || !sbuf || !ybuf || !scratch ||
        !h || !res->w) {
        hscl_set_error(HSCL_E_MEM, "hscl_probe_logistic_fit: out of memory");
        goto mem;
    }

    f = logi_fg(w, C, X->dim, X->data, n, X->valid, y, lambda, g, scratch);
    for (iter = 0; iter < max_iter; iter++) {
        double ginf = 0.0;
        int ls, ok = 0;

        for (i = 0; i < p; i++)
            ginf = fmax(ginf, fabs(g[i]));
        if (ginf < tol)
            break;

        lbfgs_direction(h, g, dir);
        gd = 0.0;
        for (i = 0; i < p; i++)
            gd += g[i] * dir[i];
        if (!(gd < 0.0) || !isfinite(gd)) {
            lbfgs_reset(h); /* not a descent direction: steepest */
            for (i = 0; i < p; i++)
                dir[i] = -g[i];
            gd = 0.0;
            for (i = 0; i < p; i++)
                gd += g[i] * dir[i];
        }

        t = 1.0; /* Armijo backtracking */
        for (ls = 0; ls < 40; ls++) {
            for (i = 0; i < p; i++)
                wt[i] = w[i] + t * dir[i];
            f_new = logi_fg(wt, C, X->dim, X->data, n, X->valid, y, lambda, gn,
                            scratch);
            if (isfinite(f_new) && f_new <= f + 1e-4 * t * gd) {
                ok = 1;
                break;
            }
            t *= 0.5;
        }
        if (!ok)
            break; /* line search stuck */

        sy = 0.0;
        for (i = 0; i < p; i++) {
            sbuf[i] = t * dir[i];
            ybuf[i] = gn[i] - g[i];
            sy += sbuf[i] * ybuf[i];
        }
        if (isfinite(sy) && sy > 1e-14)
            lbfgs_push(h, sbuf, ybuf, sy);
        memcpy(w, wt, (size_t)p * sizeof(double));
        memcpy(g, gn, (size_t)p * sizeof(double));
        f = f_new;
        res->iters = iter + 1;
    }

    res->nclass = C;
    res->loss = f;
    for (i = 0; i < p; i++)
        res->w[i] = (float)w[i];

    lbfgs_free(h);
    free(w);
    free(g);
    free(gn);
    free(dir);
    free(wt);
    free(sbuf);
    free(ybuf);
    free(scratch);
    *out = res;
    return HSCL_OK;

mem:
    lbfgs_free(h);
    free(w);
    free(g);
    free(gn);
    free(dir);
    free(wt);
    free(sbuf);
    free(ybuf);
    free(scratch);
    hscl_probe_logistic_free(res);
    return HSCL_E_MEM;
}

int hscl_probe_logistic_predict(const hscl_probe_logistic_t *p,
                                const hscl_mat_t *X, int *out)
{
    int i, c, d;

    if (!p || !X || !out || !mat_check(X))
        return HSCL_E_RANGE;
    for (i = 0; i < X->n; i++) {
        const float *x = X->data + (size_t)i * X->dim;
        double best = -INFINITY;
        int bestc = -1;

        if (X->valid && !X->valid[i]) {
            out[i] = -1;
            continue;
        }
        for (c = 0; c < p->nclass; c++) {
            const float *w = p->w + (size_t)c * (X->dim + 1);
            double s = w[X->dim];

            for (d = 0; d < X->dim; d++)
                s += (double)w[d] * x[d];
            if (s > best) { /* ties: smallest class */
                best = s;
                bestc = c;
            }
        }
        out[i] = bestc;
    }
    return HSCL_OK;
}

void hscl_probe_logistic_grad(const float *X, int n, int dim,
                              const unsigned char *valid, const int *y,
                              int nclass, const double *w, double lambda,
                              double *grad)
{
    hscl_mat_t M;
    double *scratch;
    int nv = 0, i;

    M.n = n;
    M.dim = dim;
    M.data = X;
    M.valid = valid;
    if (!mat_check(&M) || !y || nclass <= 0 || !w || !grad || lambda < 0.0) {
        hscl_set_error(HSCL_E_RANGE, "hscl_probe_logistic_grad: bad args");
        return;
    }
    for (i = 0; i < n; i++)
        nv += (valid && !valid[i]) ? 0 : 1;
    if (nv == 0) {
        hscl_set_error(HSCL_E_RANGE, "hscl_probe_logistic_grad: no valid rows");
        return;
    }
    scratch = malloc((size_t)nclass * sizeof(double));
    if (!scratch) {
        hscl_set_error(HSCL_E_MEM, "hscl_probe_logistic_grad: out of memory");
        return;
    }
    logi_fg(w, nclass, dim, X, n, valid, y, lambda, grad, scratch);
    free(scratch);
}

/* ------------------------------------------------------------------ */
/* Probe: k-NN by cosine similarity. */

void hscl_knn_opts_default(hscl_knn_opts_t *opts)
{
    if (!opts)
        return;
    memset(opts, 0, sizeof(*opts));
}

void hscl_knn_free(hscl_knn_t *m)
{
    if (!m)
        return;
    free(m->X);
    free(m->y);
    free(m);
}

int hscl_knn_fit(const hscl_mat_t *X, const int *y, int n,
                 const hscl_knn_opts_t *opts, hscl_knn_t **out)
{
    hscl_knn_t *res = NULL;
    int i, d, w = 0, C, nv, k;

    *out = NULL;
    if (!mat_check(X) || !y)
        return HSCL_E_RANGE;
    if (opts && opts->k < 0) {
        hscl_set_error(HSCL_E_RANGE, "hscl_knn_fit: k %d < 0", opts->k);
        return HSCL_E_RANGE;
    }
    C = y_nclass(y, n, X->valid);
    if (C < 0) {
        hscl_set_error(HSCL_E_RANGE, "hscl_knn_fit: bad labels");
        return HSCL_E_RANGE;
    }
    nv = mat_nvalid(X);
    if (nv == 0) {
        hscl_set_error(HSCL_E_RANGE, "hscl_knn_fit: no valid rows");
        return HSCL_E_RANGE;
    }
    k = (opts && opts->k > 0) ? opts->k : 5;
    if (k > nv)
        k = nv;

    res = calloc(1, sizeof(*res));
    res->X = malloc((size_t)nv * X->dim * sizeof(float));
    res->y = malloc((size_t)nv * sizeof(int));
    if (!res || !res->X || !res->y) {
        hscl_set_error(HSCL_E_MEM, "hscl_knn_fit: out of memory");
        hscl_knn_free(res);
        return HSCL_E_MEM;
    }
    for (i = 0; i < n; i++) {
        const float *src = X->data + (size_t)i * X->dim;
        float *dst = res->X + (size_t)w * X->dim;
        double s = 0.0;

        if (X->valid && !X->valid[i])
            continue;
        for (d = 0; d < X->dim; d++)
            s += (double)src[d] * src[d];
        s = sqrt(s);
        if (s > 0.0) {
            for (d = 0; d < X->dim; d++)
                dst[d] = (float)(src[d] / s);
        }
        else {
            memset(dst, 0, (size_t)X->dim * sizeof(float));
        }
        res->y[w] = y[i];
        w++;
    }
    res->ntrain = nv;
    res->dim = X->dim;
    res->nclass = C;
    res->k = k;
    res->weighted = (opts && opts->weighted) ? 1 : 0;
    *out = res;
    return HSCL_OK;
}

int hscl_knn_predict(const hscl_knn_t *m, const hscl_mat_t *X, int *out)
{
    float *sims = NULL;
    double *votes = NULL;
    int *idx = NULL;
    float *val = NULL;
    int i, c, d, j;

    if (!m || !X || !out || !mat_check(X) || X->dim != m->dim) {
        hscl_set_error(HSCL_E_RANGE, "hscl_knn_predict: bad args");
        return HSCL_E_RANGE;
    }
    sims = malloc((size_t)m->ntrain * sizeof(float));
    idx = malloc((size_t)m->k * sizeof(int));
    val = malloc((size_t)m->k * sizeof(float));
    votes = calloc((size_t)m->nclass, sizeof(double));
    if (!sims || !idx || !val || !votes) {
        free(sims);
        free(idx);
        free(val);
        free(votes);
        hscl_set_error(HSCL_E_MEM, "hscl_knn_predict: out of memory");
        return HSCL_E_MEM;
    }

    for (i = 0; i < X->n; i++) {
        const float *q = X->data + (size_t)i * X->dim;
        double qn = 0.0;
        int cnt;

        if (X->valid && !X->valid[i]) {
            out[i] = -1;
            continue;
        }
        for (d = 0; d < X->dim; d++)
            qn += (double)q[d] * q[d];
        qn = sqrt(qn);
        for (j = 0; j < m->ntrain; j++) {
            const float *xj = m->X + (size_t)j * X->dim;
            double dot = 0.0;

            for (d = 0; d < X->dim; d++)
                dot += (double)q[d] * xj[d];
            /* the training rows are unit-norm (zero-norm rows give a
             * zero dot product, i.e. similarity 0) */
            sims[j] = qn > 0.0 ? (float)(dot / qn) : 0.0f;
        }
        cnt = topk_bounded(sims, m->ntrain, m->k, idx, val);
        memset(votes, 0, (size_t)m->nclass * sizeof(double));
        for (j = 0; j < cnt; j++) {
            const double wgt = m->weighted ? 1.0 / (1.0 - val[j] + 1e-3) : 1.0;

            votes[m->y[idx[j]]] += wgt;
        }
        {
            double best = votes[0];
            int bestc = 0;

            for (c = 1; c < m->nclass; c++) {
                if (votes[c] > best) { /* ties: smallest class */
                    best = votes[c];
                    bestc = c;
                }
            }
            out[i] = bestc;
        }
    }
    free(sims);
    free(idx);
    free(val);
    free(votes);
    return HSCL_OK;
}

/* ------------------------------------------------------------------ */
/* Change and search: cosine on rows. */

void hscl_change_cosine(const float *A, const float *B, int n, int dim,
                        const unsigned char *valid, float *out)
{
    int i, d;

    for (i = 0; i < n; i++) {
        double da = 0.0, db = 0.0, dab = 0.0;

        if (valid && !valid[i]) {
            out[i] = (float)NAN;
            continue;
        }
        for (d = 0; d < dim; d++) {
            const double x = A[(size_t)i * dim + d];
            const double y = B[(size_t)i * dim + d];

            da += x * x;
            db += y * y;
            dab += x * y;
        }
        out[i] = (da > 0.0 && db > 0.0 && isfinite(da) && isfinite(db))
                     ? (float)(1.0 - dab / (sqrt(da) * sqrt(db)))
                     : (float)NAN;
    }
}

void hscl_search_cosine(const float *query, int dim, const float *db, int n,
                        const unsigned char *valid, float *sims)
{
    int i, d;
    double qn = 0.0;

    for (d = 0; d < dim; d++)
        qn += (double)query[d] * query[d];
    qn = sqrt(qn);

    for (i = 0; i < n; i++) {
        double dn = 0.0, dot = 0.0;

        if (valid && !valid[i]) {
            sims[i] = (float)NAN;
            continue;
        }
        for (d = 0; d < dim; d++) {
            const double x = query[d];
            const double y = db[(size_t)i * dim + d];

            dn += y * y;
            dot += x * y;
        }
        sims[i] = (qn > 0.0 && dn > 0.0 && isfinite(qn) && isfinite(dn))
                      ? (float)(dot / (qn * sqrt(dn)))
                      : (float)NAN;
    }
}

/* ------------------------------------------------------------------ */
/* Row mean. */

int hscl_mat_mean(const hscl_mat_t *X, const unsigned char *mask, float *mean)
{
    double *sum = NULL;
    int i, d, count = 0;

    if (!mat_check(X) || !mean)
        return HSCL_E_RANGE;
    sum = calloc((size_t)X->dim, sizeof(double));
    if (!sum) {
        hscl_set_error(HSCL_E_MEM, "hscl_mat_mean: out of memory");
        return HSCL_E_MEM;
    }
    for (i = 0; i < X->n; i++) {
        const float *x = X->data + (size_t)i * X->dim;

        if (mask && !mask[i])
            continue;
        if (X->valid && !X->valid[i])
            continue;
        count++;
        for (d = 0; d < X->dim; d++)
            sum[d] += x[d];
    }
    if (count == 0) {
        free(sum);
        hscl_set_error(HSCL_E_RANGE, "hscl_mat_mean: no selected rows");
        return HSCL_E_RANGE;
    }
    for (d = 0; d < X->dim; d++)
        mean[d] = (float)(sum[d] / count);
    free(sum);
    return HSCL_OK;
}