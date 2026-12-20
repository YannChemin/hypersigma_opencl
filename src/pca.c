/****************************************************************************
 *
 * MODULE:       hscl
 * AUTHOR(S):    Yann Chemin <dr.yann.chemin gmail.com>
 * PURPOSE:      P6 PCA: cyclic Jacobi eigen-decomposition of a
 *               symmetric covariance (double precision) + the host
 *               projection. See pca.h.
 *
 * SPDX-License-Identifier: Unlicense
 *
 *****************************************************************************/

#include "pca.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "err.h"

/* One Jacobi rotation zeroing A[a][b] of the symmetric matrix A [p, p]
 * (row-major): the similarity transform A <- R^T A R with the plane
 * rotation R = [[c, -s], [s, c]] on (a, b), and the eigenvector
 * accumulator V <- V R. The angle comes from atan2 (no sign branch to
 * get wrong); the 2x2 block then lands on the diagonal. */
static void jacobi_rotate(double *A, double *V, int p, int a, int b)
{
    const double app = A[(size_t)a * p + a];
    const double aqq = A[(size_t)b * p + b];
    const double apq = A[(size_t)a * p + b];
    const double theta = 0.5 * atan2(2.0 * apq, app - aqq);
    const double c = cos(theta), s = sin(theta);
    int m;

    if (apq == 0.0)
        return;

    /* Column mix B = A R: B[:, a] = c A[:, a] + s A[:, b],
     * B[:, b] = -s A[:, a] + c A[:, b] (temporaries: in-place safe). */
    for (m = 0; m < p; m++) {
        const double ma = A[(size_t)m * p + a];
        const double mb = A[(size_t)m * p + b];

        A[(size_t)m * p + a] = c * ma + s * mb;
        A[(size_t)m * p + b] = -s * ma + c * mb;
    }
    /* Row mix A' = J^T B: A'[a, :] = c B[a, :] + s B[b, :],
     * A'[b, :] = -s B[a, :] + c B[b, :] (J = [[c, -s], [s, c]], the
     * similarity transform whose theta above zeroes A'[a][b]). */
    for (m = 0; m < p; m++) {
        const double ma = A[(size_t)a * p + m];
        const double mb = A[(size_t)b * p + m];

        A[(size_t)a * p + m] = c * ma + s * mb;
        A[(size_t)b * p + m] = -s * ma + c * mb;
    }
    /* Eigenvectors V <- V R (same column mix). */
    for (m = 0; m < p; m++) {
        const double va = V[(size_t)m * p + a];
        const double vb = V[(size_t)m * p + b];

        V[(size_t)m * p + a] = c * va + s * vb;
        V[(size_t)m * p + b] = -s * va + c * vb;
    }
}

/* (eigenvalue, source column) pair, sorted by decreasing eigenvalue. */
struct ev_idx {
    double ev;
    int idx;
};

static int cmp_ev_desc(const void *pa, const void *pb)
{
    const struct ev_idx *a = pa, *b = pb;

    if (a->ev < b->ev)
        return 1;
    if (a->ev > b->ev)
        return -1;
    return 0;
}

int hscl_pca_fit(const float *X, int n, int p, int k, float **out_comp,
                 float **out_mean, float **out_ev)
{
    double *mean = NULL, *A = NULL, *V = NULL;
    struct ev_idx *perm = NULL;
    float *comp = NULL, *meanf = NULL, *evf = NULL;
    int i, a, b, sweep, rc = HSCL_OK;

    *out_comp = NULL;
    *out_mean = NULL;
    *out_ev = NULL;
    if (!X || !out_comp || !out_mean || !out_ev || n < 2 || p < 1) {
        hscl_set_error(HSCL_E_RANGE, "hscl_pca_fit: invalid arguments");
        return HSCL_E_RANGE;
    }
    if (k > p)
        k = p;
    if (k > n - 1)
        k = n - 1;
    if (k < 1) {
        hscl_set_error(HSCL_E_RANGE, "hscl_pca_fit: n >= 2 needed");
        return HSCL_E_RANGE;
    }

    mean = calloc((size_t)p, sizeof(double));
    A = malloc((size_t)p * p * sizeof(double));
    V = malloc((size_t)p * p * sizeof(double));
    perm = malloc((size_t)p * sizeof(*perm));
    if (!mean || !A || !V || !perm) {
        hscl_set_error(HSCL_E_MEM,
                       "hscl_pca_fit: out of memory "
                       "(%d x %d covariance)",
                       p, p);
        rc = HSCL_E_MEM;
        goto done;
    }

    /* Column means. */
    for (i = 0; i < n; i++)
        for (a = 0; a < p; a++)
            mean[a] += (double)X[(size_t)i * p + a];
    for (a = 0; a < p; a++)
        mean[a] /= (double)n;

    /* Covariance Xc^T Xc / (n - 1), symmetric (upper triangle filled). */
    for (a = 0; a < p; a++) {
        for (b = a; b < p; b++) {
            double s = 0.0;

            for (i = 0; i < n; i++) {
                const double xa = (double)X[(size_t)i * p + a] - mean[a];
                const double xb = (double)X[(size_t)i * p + b] - mean[b];

                s += xa * xb;
            }
            s /= (double)(n - 1);
            A[(size_t)a * p + b] = s;
            A[(size_t)b * p + a] = s;
        }
    }

    /* V = identity, then cyclic Jacobi sweeps until the off-diagonal
     * Frobenius norm is negligible (quadratic convergence; a few dozen
     * sweeps at p = 768). */
    for (a = 0; a < p; a++)
        V[(size_t)a * p + a] = 1.0;
    for (sweep = 0; sweep < 100; sweep++) {
        double off = 0.0, diag = 0.0;

        for (a = 0; a < p; a++)
            for (b = 0; b < p; b++) {
                const double v = A[(size_t)a * p + b];

                if (a == b)
                    diag += v * v;
                else
                    off += v * v;
            }
        if (off <= 1e-24 * (diag + 1.0))
            break; /* converged */
        for (a = 0; a + 1 < p; a++)
            for (b = a + 1; b < p; b++)
                if (A[(size_t)a * p + b] != 0.0)
                    jacobi_rotate(A, V, p, a, b);
    }

    /* Eigenvalues = diagonal of A; sort descending, take the top k. */
    for (a = 0; a < p; a++) {
        perm[a].ev = A[(size_t)a * p + a];
        perm[a].idx = a;
    }
    qsort(perm, (size_t)p, sizeof(*perm), cmp_ev_desc);

    comp = malloc((size_t)k * p * sizeof(float));
    meanf = malloc((size_t)p * sizeof(float));
    evf = malloc((size_t)k * sizeof(float));
    if (!comp || !meanf || !evf) {
        hscl_set_error(HSCL_E_MEM, "hscl_pca_fit: out of memory");
        rc = HSCL_E_MEM;
        goto done;
    }
    for (i = 0; i < k; i++) {
        const int src = perm[i].idx; /* eigenvector = column src of V */

        evf[i] = (float)perm[i].ev;
        for (a = 0; a < p; a++)
            comp[(size_t)i * p + a] = (float)V[(size_t)a * p + src];
    }
    for (a = 0; a < p; a++)
        meanf[a] = (float)mean[a];

    *out_comp = comp;
    *out_mean = meanf;
    *out_ev = evf;
    comp = NULL;
    meanf = NULL;
    evf = NULL;

done:
    free(mean);
    free(A);
    free(V);
    free(perm);
    free(comp);
    free(meanf);
    free(evf);
    return rc;
}

void hscl_pca_project(const float *X, int n, int p, const float *components,
                      const float *mean, int k, float *out)
{
    int i, j, d;

    for (i = 0; i < n; i++) {
        for (j = 0; j < k; j++) {
            float s = 0.0f;

            for (d = 0; d < p; d++)
                s += (X[(size_t)i * p + d] - mean[d]) *
                     components[(size_t)j * p + d];
            out[(size_t)i * k + j] = s;
        }
    }
}
