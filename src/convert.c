/****************************************************************************
 *
 * MODULE:       hscl
 * AUTHOR(S):    Yann Chemin <dr.yann.chemin gmail.com>
 * PURPOSE:      .pth -> .hscl conversion (P1.3); the file format is
 *               documented at the top of convert.h. Tensor selection
 *               and name stripping follow the authors' loaders
 *               (state_dict under "model"/"net", leading "module." or
 *               "encoder." stripped, MAE decoder dropped unless kept).
 *
 * SPDX-License-Identifier: Unlicense
 *
 *****************************************************************************/

#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "convert.h"
#include "err.h"
#include "hscl.h"
#include "pth.h"

#define HSCL_ALIGN 64

uint16_t hscl_float_to_half(float f)
{
    uint32_t u, sign, exp, man;
    int e, shift;

    memcpy(&u, &f, 4);
    sign = (u >> 16) & 0x8000;
    exp = (u >> 23) & 0xFF;
    man = u & 0x7FFFFF;

    if (exp == 0xFF) /* Inf or NaN. */
        return (uint16_t)(sign | 0x7C00 | (man ? (man >> 13) | 1 : 0));
    e = (int)exp - 127;
    if (e > 15) /* Overflow: round to Inf under RNE. */
        return (uint16_t)(sign | 0x7C00);
    if (e >= -14) { /* Normal float16. */
        uint32_t h = (uint32_t)((e + 15) << 10) | (man >> 13);
        uint32_t rem = man & 0x1FFF;

        if (rem > 0x1000 || (rem == 0x1000 && (h & 1)))
            h += 1; /* Round to nearest, ties to even; carries are fine. */
        return (uint16_t)(sign | h);
    }
    /* Subnormal float16 or zero: the implicit bit shifts out. */
    shift = -1 - e; /* Value = (0x800000 | man) * 2^(e - 23). */
    if (shift >= 25)
        return (uint16_t)sign; /* Below half the smallest subnormal. */
    {
        uint32_t m = man | 0x800000;
        uint32_t q = m >> shift;
        uint32_t rem = m & ((1u << shift) - 1);

        if (rem > (1u << (shift - 1)) ||
            (rem == (1u << (shift - 1)) && (q & 1)))
            q += 1;
        return (uint16_t)(sign | q);
    }
}

/* IEEE half -> float32, exact for every half value (the reader and the
 * kernel tests need the inverse of hscl_float_to_half()). */
float hscl_half_to_float(uint16_t h)
{
    uint32_t sign = (uint32_t)(h & 0x8000) << 16;
    uint32_t exp = (h >> 10) & 0x1F;
    uint32_t man = h & 0x3FF;

    if (exp == 0) {
        if (man == 0) {
            uint32_t u = sign; /* +/- zero. */
            float f;

            memcpy(&f, &u, 4);
            return f;
        }
        /* Subnormal half: man * 2^-24, exact as a float product. */
        {
            float f = (float)man * 5.9604644775390625e-8f; /* 2^-24. */

            return (sign & 0x8000) ? -f : f;
        }
    }
    {
        uint32_t u;

        if (exp == 0x1F) /* Inf or NaN. */
            u = sign | 0x7F800000u | (man << 13);
        else
            u = sign | ((exp - 15 + 127) << 23) | (man << 13);
        {
            float f;

            memcpy(&f, &u, 4);
            return f;
        }
    }
}

/* The authors' loaders strip a leading "module." (DataParallel) or
 * "encoder." wrapper; apply the same rule so .hscl names match what
 * the encoders look up. */
static const char *strip_prefix(const char *name)
{
    if (strncmp(name, "module.", 7) == 0)
        name += 7;
    if (strncmp(name, "encoder.", 8) == 0)
        name += 8;
    return name;
}

/* MAE decoder tensors are only needed for reconstruction, not for
 * feature extraction (P1.3: encoder tensors only by default). The
 * denoising checkpoints carry none of these, so the rule is uniform. */
static int is_decoder_tensor(const char *name)
{
    return strncmp(name, "decoder", 7) == 0 || strcmp(name, "mask_token") == 0;
}

static int write_all(FILE *fp, const void *buf, size_t n, const char *path)
{
    if (n && fwrite(buf, 1, n, fp) != n) {
        hscl_set_error(HSCL_E_IO, "Write failed in <%s>: %s", path,
                       strerror(errno));
        return HSCL_E_IO;
    }
    return HSCL_OK;
}

static int write_zeros(FILE *fp, size_t n, const char *path)
{
    static const char zeros[HSCL_ALIGN];

    if (n == 0)
        return HSCL_OK;
    return write_all(fp, zeros, n, path);
}

int hscl_convert(const char *pth_path, const char *out_path,
                 const struct hscl_convert_opts *opts)
{
    struct pth_file *pf = NULL;
    FILE *out = NULL;
    struct hscl_header hdr;
    struct hscl_entry *table = NULL;
    long *src = NULL; /* table index -> pf->tensors index */
    float *vals = NULL;
    uint16_t *half = NULL;
    long kept = 0, max_numel = 1, i, j;
    off_t off;
    int rc = HSCL_OK;

    if (!opts) {
        hscl_set_error(HSCL_E_RANGE, "No conversion options given");
        return HSCL_E_RANGE;
    }
    rc = pth_open(&pf, pth_path);
    if (rc != HSCL_OK)
        return rc;

    /* Select the tensors to keep and map them to their source. */
    for (i = 0; i < pf->ntensors; i++) {
        const char *name = strip_prefix(pf->tensors[i].name);

        if (opts->keep_decoder || !is_decoder_tensor(name))
            kept++;
    }
    table = calloc((size_t)(kept ? kept : 1), sizeof(*table));
    src = calloc((size_t)(kept ? kept : 1), sizeof(*src));
    if (!table || !src) {
        hscl_set_error(HSCL_E_MEM, "Out of memory");
        rc = HSCL_E_MEM;
        goto done;
    }
    for (i = 0, j = 0; i < pf->ntensors; i++) {
        const struct pth_tensor *t = &pf->tensors[i];
        const char *name = strip_prefix(t->name);
        long numel = 1, d;

        if (!opts->keep_decoder && is_decoder_tensor(name))
            continue;
        if (strlen(name) >= HSCL_NAME_MAX) {
            hscl_set_error(HSCL_E_RANGE, "Tensor name too long for .hscl: <%s>",
                           name);
            rc = HSCL_E_RANGE;
            goto done;
        }
        for (d = 0; d < t->ndim; d++)
            numel *= t->shape[d];
        if (numel > max_numel)
            max_numel = numel;
        /* Duplicate names after stripping would corrupt the table. */
        for (d = 0; d < kept; d++) {
            if (d != j && table[d].name_len == strlen(name) &&
                memcmp(table[d].name, name, strlen(name)) == 0) {
                hscl_set_error(HSCL_E_FORMAT,
                               "Duplicate tensor name <%s> after prefix "
                               "stripping in <%s>",
                               name, pth_path);
                rc = HSCL_E_FORMAT;
                goto done;
            }
        }
        table[j].name_len = (uint32_t)strlen(name);
        memcpy(table[j].name, name, table[j].name_len);
        table[j].ndim = (uint32_t)t->ndim;
        for (d = 0; d < t->ndim; d++)
            table[j].shape[d] = t->shape[d];
        src[j] = i;
        j++;
    }

    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, HSCL_MAGIC, 8);
    hdr.version = HSCL_FORMAT_VERSION;
    hdr.precision = (uint32_t)opts->precision;
    hdr.ntensors = (uint32_t)kept;
    hdr.entry_size = (uint32_t)sizeof(*table);
    hdr.header_size = 64 + (uint64_t)kept * sizeof(*table);

    out = fopen(out_path, "wb");
    if (!out) {
        hscl_set_error(HSCL_E_IO, "Cannot create <%s>: %s", out_path,
                       strerror(errno));
        rc = HSCL_E_IO;
        goto done;
    }
    rc = write_all(out, &hdr, sizeof(hdr), out_path);
    if (rc != HSCL_OK)
        goto done;
    rc = write_all(out, table, (size_t)kept * sizeof(*table), out_path);
    if (rc != HSCL_OK)
        goto done;

    off = (off_t)((hdr.header_size + HSCL_ALIGN - 1) / HSCL_ALIGN * HSCL_ALIGN);
    if (fseek(out, off, SEEK_SET) != 0) {
        hscl_set_error(HSCL_E_IO, "Seek failed: %s", strerror(errno));
        rc = HSCL_E_IO;
        goto done;
    }
    if (opts->precision == HSCL_FP16) {
        half = malloc((size_t)max_numel * sizeof(*half));
        if (!half) {
            hscl_set_error(HSCL_E_MEM, "Out of memory");
            rc = HSCL_E_MEM;
            goto done;
        }
    }

    for (i = 0; i < kept; i++) {
        struct hscl_entry *e = &table[i];
        const struct pth_tensor *t = &pf->tensors[src[i]];
        long numel = 1, d;
        uint64_t bytes;

        for (d = 0; d < t->ndim; d++)
            numel *= t->shape[d];
        bytes = (uint64_t)numel * (opts->precision == HSCL_FP16 ? 2 : 4);
        if ((off % HSCL_ALIGN) != 0) {
            size_t pad = (size_t)(HSCL_ALIGN - off % HSCL_ALIGN);

            rc = write_zeros(out, pad, out_path);
            if (rc != HSCL_OK)
                goto done;
            off += (off_t)pad;
        }
        rc = pth_read_f32(pf, t, &vals);
        if (rc != HSCL_OK)
            goto done;
        if (opts->precision == HSCL_FP32)
            rc = write_all(out, vals, (size_t)bytes, out_path);
        else {
            for (d = 0; d < numel; d++)
                half[d] = hscl_float_to_half(vals[d]);
            rc = write_all(out, half, (size_t)bytes, out_path);
        }
        free(vals);
        vals = NULL;
        if (rc != HSCL_OK)
            goto done;
        e->data_off = (int64_t)off;
        e->nbytes = bytes;
        off += (off_t)bytes;
    }

    /* Rewrite header and table now that the offsets and the file size
     * are known; a file that fails before this point keeps
     * file_size 0 and zero table offsets, and is rejected by the
     * reader. */
    hdr.file_size = (uint64_t)off;
    if (fseek(out, 64, SEEK_SET) != 0)
        rc = HSCL_E_IO;
    else if (write_all(out, table, (size_t)kept * sizeof(*table), out_path) !=
             HSCL_OK)
        rc = HSCL_E_IO;
    else if (fseek(out, 0, SEEK_SET) != 0)
        rc = HSCL_E_IO;
    else
        rc = write_all(out, &hdr, sizeof(hdr), out_path);
    if (rc != HSCL_OK) {
        hscl_set_error(HSCL_E_IO, "Cannot finish <%s>: %s", out_path,
                       strerror(errno));
        goto done;
    }

done:
    free(vals);
    free(half);
    free(table);
    free(src);
    if (out)
        fclose(out);
    pth_close(pf);
    return rc;
}
