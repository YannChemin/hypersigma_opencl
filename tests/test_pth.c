/****************************************************************************
 *
 * MODULE:       hscl tests
 * AUTHOR(S):    Yann Chemin <dr.yann.chemin gmail.com>
 * PURPOSE:      P1.2 unit-test binary for src/pth.c.
 *                 test_pth <ckpt> --list          one "name shape" line
 *                         per state_dict tensor, formatted exactly like
 *                         tools/pthshapes.py (root-key prefix, Python
 *                         tuple shapes), so tests/test_pth.py can diff
 *                         the two outputs line by line.
 *                 test_pth <ckpt> --tensor NAME   dump the tensor's
 *                         values as raw little-endian float32 to stdout,
 *                         for the byte comparison against PyTorch.
 *
 * SPDX-License-Identifier: Unlicense
 *
 *****************************************************************************/

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "hscl.h"
#include "pth.h"

/* Python tuple repr of a shape: "()", "(768,)", "(1, 64, 768)". */
static void shape_str(char *buf, size_t sz, const struct pth_tensor *t)
{
    size_t o = 0;
    int d;

    if (t->ndim == 0) {
        snprintf(buf, sz, "()");
        return;
    }
    o += (size_t)snprintf(buf + o, sz - o, "(");
    for (d = 0; d < t->ndim; d++) {
        if (d)
            o += (size_t)snprintf(buf + o, sz - o, ", ");
        o += (size_t)snprintf(buf + o, sz - o, "%ld", t->shape[d]);
    }
    if (t->ndim == 1)
        o += (size_t)snprintf(buf + o, sz - o, ",");
    snprintf(buf + o, sz - o, ")");
}

int main(int argc, char **argv)
{
    struct pth_file *pf = NULL;
    const char *mode;
    int i;

    if (argc != 3 && argc != 4) {
        fprintf(stderr,
                "usage: test_pth <checkpoint.pth> --list | --tensor NAME\n");
        return 2;
    }
    mode = argv[2];
    if (strcmp(mode, "--tensor") == 0 && argc != 4) {
        fprintf(stderr, "test_pth: --tensor needs a NAME\n");
        return 2;
    }
    if (pth_open(&pf, argv[1]) != HSCL_OK) {
        fprintf(stderr, "test_pth: %s\n", hscl_errmsg());
        return 1;
    }

    if (strcmp(mode, "--list") == 0) {
        for (i = 0; i < pf->ntensors; i++) {
            const struct pth_tensor *t = &pf->tensors[i];
            char shape[256], name[1024];

            if (pf->root && pf->root[0])
                snprintf(name, sizeof(name), "%s.%s", pf->root, t->name);
            else
                snprintf(name, sizeof(name), "%s", t->name);
            shape_str(shape, sizeof(shape), t);
            printf("%-60s %s\n", name, shape);
        }
    }
    else if (strcmp(mode, "--tensor") == 0) {
        const struct pth_tensor *t = pth_find(pf, argv[3]);
        float *v = NULL;

        if (!t) {
            fprintf(stderr, "test_pth: no tensor <%s> in <%s>\n", argv[3],
                    argv[1]);
            pth_close(pf);
            return 1;
        }
        if (pth_read_f32(pf, t, &v) != HSCL_OK) {
            fprintf(stderr, "test_pth: %s\n", hscl_errmsg());
            pth_close(pf);
            return 1;
        }
        if (fwrite(v, sizeof(float), (size_t)pth_numel(t), stdout) !=
            (size_t)pth_numel(t)) {
            fprintf(stderr, "test_pth: short write on stdout\n");
            free(v);
            pth_close(pf);
            return 1;
        }
        free(v);
    }
    else {
        fprintf(stderr, "test_pth: unknown mode <%s>\n", mode);
        pth_close(pf);
        return 2;
    }

    pth_close(pf);
    return 0;
}
