/****************************************************************************
 *
 * MODULE:       hscl
 * AUTHOR(S):    Yann Chemin <dr.yann.chemin gmail.com>
 * PURPOSE:      Minimal reader for PyTorch checkpoints (torch.save zip
 *               format): stored zip entries + the pickle subset torch
 *               emits for a state_dict, without any Python dependency.
 *               Internal to the library (convert.c and the tests use
 *               it); not part of the public hscl.h API.
 *
 * SPDX-License-Identifier: Unlicense
 *
 *****************************************************************************/

#ifndef HSCL_PTH_H
#define HSCL_PTH_H

#include <stdio.h>
#include <sys/types.h>

#include "hscl.h"

#define PTH_MAX_DIMS 8

/* PTH_C64: complex64, two float32 per element (real, imaginary). */
enum pth_dtype { PTH_F32, PTH_F16, PTH_BF16, PTH_C64 };

/* One tensor of a PyTorch state_dict, described by where its storage
 * lives inside the (uncompressed) zip archive and how it is strided
 * over that storage. */
struct pth_tensor {
    char *name;
    int ndim;
    long shape[PTH_MAX_DIMS];
    long stride[PTH_MAX_DIMS];
    long storage_offset; /* In elements. */
    enum pth_dtype dtype;
    off_t data_offset;    /* Byte offset of the storage in the file. */
    size_t storage_bytes; /* Byte size of the storage entry. */
};

struct pth_file {
    FILE *fp;
    char *path;
    /* Root key the state_dict was found under ("model", "net",
     * "state_dict"), or "" for a bare state_dict. Kept because the
     * reference tooling (tools/pthshapes.py) prints names prefixed
     * with it. */
    char *root;
    int ntensors;
    struct pth_tensor *tensors;
};

/* Open a PyTorch checkpoint and index its state_dict. Returns HSCL_OK,
 * or a negative HSCL_E* code (message via hscl_errmsg()). */
int pth_open(struct pth_file **out, const char *path);

/* Return the tensor called name, or NULL if absent. */
const struct pth_tensor *pth_find(const struct pth_file *pf, const char *name);

/* Like pth_find(), but report an error (and return NULL) if the tensor
 * is missing or its shape does not match the ndim leading entries of
 * shape[] (-1 matches anything). */
const struct pth_tensor *pth_require(const struct pth_file *pf,
                                     const char *name, int ndim,
                                     const long *shape);

long pth_numel(const struct pth_tensor *t);

/* Total storage bytes of the tensors whose names start with prefix. */
double pth_bytes(const struct pth_file *pf, const char *prefix);

/* Read a real tensor (float32, float16 or bfloat16) as a newly
 * allocated, C-contiguous float32 array; caller frees it. Complex
 * tensors are rejected with HSCL_E_UNSUPPORTED. Returns HSCL_OK or a
 * negative HSCL_E* code. */
int pth_read_f32(const struct pth_file *pf, const struct pth_tensor *t,
                 float **out);

void pth_close(struct pth_file *pf);

#endif /* HSCL_PTH_H */
