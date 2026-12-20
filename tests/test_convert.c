/****************************************************************************
 *
 * MODULE:       hscl tests
 * AUTHOR(S):    Yann Chemin <dr.yann.chemin gmail.com>
 * PURPOSE:      P1.3 unit-test binary for src/convert.c:
 *                 test_convert <ckpt.pth> <out.hscl> [--keep-decoder]
 *                                                [--fp16]
 *               converts, then verifies the .hscl: header fields, the
 *               tensor table (names/order/selection per the converter
 *               rules, alignment, non-overlap, sizes) and a full
 *               round trip of every tensor against the source .pth
 *               (bitwise for fp32; for fp16 the stored half must equal
 *               hscl_float_to_half of the source float).
 *
 * SPDX-License-Identifier: Unlicense
 *
 *****************************************************************************/

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "convert.h"
#include "hscl.h"
#include "pth.h"

/* The selection rules are the spec (convert.c implements them); the
 * test restates them independently. */
static const char *expected_name(const struct pth_tensor *t)
{
    const char *name = t->name;

    if (strncmp(name, "module.", 7) == 0)
        name += 7;
    if (strncmp(name, "encoder.", 8) == 0)
        name += 8;
    return name;
}

static int expected_dropped(const char *name, int keep_decoder)
{
    return !keep_decoder && (strncmp(name, "decoder", 7) == 0 ||
                             strcmp(name, "mask_token") == 0);
}

static long file_size_of(const char *path)
{
    FILE *fp = fopen(path, "rb");
    long n;

    if (!fp)
        return -1;
    fseek(fp, 0, SEEK_END);
    n = ftell(fp);
    fclose(fp);
    return n;
}

int main(int argc, char **argv)
{
    struct hscl_convert_opts opts = {0, HSCL_FP32};
    struct pth_file *pf = NULL;
    FILE *fp;
    struct hscl_header hdr;
    struct hscl_entry *table;
    long kept = 0, i, fsize;
    const char *out_path;
    int rc = 1;

    if (argc < 3 || argc > 5) {
        fprintf(stderr, "usage: test_convert <ckpt.pth> <out.hscl>\n"
                        "              [--keep-decoder] [--fp16]\n");
        return 2;
    }
    for (i = 3; i < argc; i++) {
        if (strcmp(argv[i], "--keep-decoder") == 0)
            opts.keep_decoder = 1;
        else if (strcmp(argv[i], "--fp16") == 0)
            opts.precision = HSCL_FP16;
        else {
            fprintf(stderr, "test_convert: unknown option <%s>\n", argv[i]);
            return 2;
        }
    }
    out_path = argv[2];

    if (hscl_convert(argv[1], out_path, &opts) != HSCL_OK) {
        fprintf(stderr, "test_convert: conversion failed: %s\n", hscl_errmsg());
        return 1;
    }
    if (pth_open(&pf, argv[1]) != HSCL_OK) {
        fprintf(stderr, "test_convert: %s\n", hscl_errmsg());
        return 1;
    }
    for (i = 0; i < pf->ntensors; i++) {
        const char *name = expected_name(&pf->tensors[i]);

        if (!expected_dropped(name, opts.keep_decoder))
            kept++;
    }

    fp = fopen(out_path, "rb");
    if (!fp) {
        fprintf(stderr, "test_convert: cannot reopen <%s>\n", out_path);
        goto done;
    }
    fsize = file_size_of(out_path);
    if (fread(&hdr, 1, sizeof(hdr), fp) != sizeof(hdr) ||
        memcmp(hdr.magic, HSCL_MAGIC, 8) != 0) {
        fprintf(stderr, "test_convert: bad magic in <%s>\n", out_path);
        goto done_fp;
    }
    if (hdr.version != HSCL_FORMAT_VERSION ||
        hdr.precision != (uint32_t)opts.precision ||
        hdr.entry_size != (uint32_t)sizeof(struct hscl_entry) ||
        hdr.ntensors != (uint32_t)kept ||
        hdr.header_size != 64 + (uint64_t)kept * sizeof(struct hscl_entry) ||
        hdr.file_size != (uint64_t)fsize) {
        fprintf(stderr,
                "test_convert: bad header in <%s>: version %u precision %u "
                "entries %u ntensors %u (expected %ld) header_size %llu "
                "file_size %llu (expected %ld)\n",
                out_path, hdr.version, hdr.precision, hdr.entry_size,
                hdr.ntensors, kept, (unsigned long long)hdr.header_size,
                (unsigned long long)hdr.file_size, fsize);
        goto done_fp;
    }
    table = calloc(hdr.ntensors ? hdr.ntensors : 1, sizeof(*table));
    if (!table) {
        fprintf(stderr, "test_convert: out of memory\n");
        goto done_fp;
    }
    if (fseek(fp, (long)64, SEEK_SET) != 0 ||
        fread(table, sizeof(*table), hdr.ntensors, fp) != hdr.ntensors) {
        fprintf(stderr, "test_convert: cannot read table in <%s>\n", out_path);
        free(table);
        goto done_fp;
    }

    rc = 0; /* every check below sets rc on failure */
    {
        int64_t prev_end = (int64_t)hdr.header_size;

        for (i = 0; i < hdr.ntensors; i++) {
            const struct hscl_entry *e = &table[i];
            const struct pth_tensor *t = NULL;
            long numel = 1, d, es = opts.precision == HSCL_FP16 ? 2 : 4;
            void *data;
            int found = 0;

            /* Name and order: walk the source with the same rules. */
            for (d = 0; d < pf->ntensors && !found; d++) {
                const char *name = expected_name(&pf->tensors[d]);

                if (expected_dropped(name, opts.keep_decoder))
                    continue;
                if ((long)strlen(name) == (long)e->name_len &&
                    strncmp(name, e->name, e->name_len) == 0) {
                    t = &pf->tensors[d];
                    found = 1;
                }
            }
            if (!found) {
                fprintf(stderr,
                        "test_convert: tensor %ld <%.*s> not in "
                        "the expected set\n",
                        i, (int)e->name_len, e->name);
                rc = 1;
                break;
            }
            for (d = 0; d < t->ndim; d++)
                numel *= t->shape[d];
            if (e->ndim != (uint32_t)t->ndim ||
                memcmp(e->shape, t->shape, (size_t)t->ndim * sizeof(int64_t)) !=
                    0 ||
                e->nbytes != (uint64_t)numel * (uint64_t)es ||
                e->data_off % 64 != 0 || e->data_off < prev_end ||
                (uint64_t)e->data_off + e->nbytes > hdr.file_size) {
                fprintf(stderr,
                        "test_convert: tensor %ld <%.*s>: bad "
                        "table entry (off %lld, nbytes %llu)\n",
                        i, (int)e->name_len, e->name, (long long)e->data_off,
                        (unsigned long long)e->nbytes);
                rc = 1;
                break;
            }
            prev_end = e->data_off + (int64_t)e->nbytes;

            /* Round trip against the source tensor. */
            {
                float *vals = NULL;

                data = malloc((size_t)e->nbytes + 2);
                if (!data) {
                    fprintf(stderr, "test_convert: out of memory\n");
                    rc = 1;
                    break;
                }
                if (fseek(fp, (long)e->data_off, SEEK_SET) != 0 ||
                    fread(data, 1, (size_t)e->nbytes, fp) != e->nbytes) {
                    fprintf(stderr,
                            "test_convert: cannot read data of "
                            "<%.*s>\n",
                            (int)e->name_len, e->name);
                    free(data);
                    rc = 1;
                    break;
                }
                if (pth_read_f32(pf, t, &vals) != HSCL_OK) {
                    fprintf(stderr, "test_convert: %s\n", hscl_errmsg());
                    free(data);
                    rc = 1;
                    break;
                }
                if (opts.precision == HSCL_FP32) {
                    if (memcmp(data, vals, (size_t)e->nbytes) != 0) {
                        fprintf(stderr,
                                "test_convert: <%.*s>: fp32 data "
                                "differs from the source\n",
                                (int)e->name_len, e->name);
                        rc = 1;
                    }
                }
                else {
                    const uint16_t *st = (const uint16_t *)data;
                    long bad = -1, j;

                    for (j = 0; j < numel; j++) {
                        if (st[j] != hscl_float_to_half(vals[j])) {
                            bad = j;
                            break;
                        }
                    }
                    if (bad >= 0) {
                        fprintf(stderr,
                                "test_convert: <%.*s>: fp16[%ld] "
                                "is %04x, expected %04x\n",
                                (int)e->name_len, e->name, bad, st[bad],
                                hscl_float_to_half(vals[bad]));
                        rc = 1;
                    }
                }
                free(vals);
                free(data);
                if (rc)
                    break;
            }
        }
    }
    free(table);

done_fp:
    fclose(fp);
done:
    pth_close(pf);
    if (rc == 0)
        printf("%s: %ld tensors verified (%s)\n", out_path, kept,
               opts.precision == HSCL_FP16 ? "fp16" : "fp32");
    return rc;
}
