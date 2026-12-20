/****************************************************************************
 *
 * MODULE:       hscl
 * AUTHOR(S):    Yann Chemin <dr.yann.chemin gmail.com>
 * PURPOSE:      .pth -> .hscl conversion (P1.3). The .hscl file is the
 *               run-time weight container: one header, a fixed-size
 *               tensor table, then 64-byte aligned tensor data in the
 *               chosen precision (fp32 or fp16, little endian). All
 *               multi-byte values are little endian.
 *
 *               Header (64 bytes):
 *                 0   8  magic "HSCLFMT1"
 *                 8   4  u32 format version (1)
 *                 12  4  u32 precision (0 = fp32, 1 = fp16)
 *                 16  4  u32 ntensors
 *                 20  4  u32 entry size (sizeof(struct hscl_entry))
 *                 24  8  u64 header size (64 + ntensors * entry size,
 *                        the data section starts here, 64-aligned)
 *                 32  8  u64 file size
 *                 40  24 u64 reserved, zero
 *               Tensor table: ntensors entries of struct hscl_entry
 *               (216 bytes), in checkpoint order:
 *                 0   4  u32 name length (no NUL; field is NUL-padded)
 *                 4   4  u32 ndim (<= 8)
 *                 8   120 char name[120]
 *                 128 64 i64 shape[8]
 *                 192 8  i64 data offset from file start (64-aligned)
 *                 200 8  u64 data size in bytes (numel * dtype size)
 *                 208 8  u64 reserved, zero
 *               Data section: each tensor's values at its offset,
 *               stored in the header precision; gaps are zero.
 *
 *               Names follow the authors' loaders: a leading "module."
 *               or "encoder." is stripped. For the base checkpoints
 *               (state_dict under "model") the MAE decoder ("decoder*",
 *               "mask_token") is dropped unless --keep-decoder; the
 *               denoising checkpoints carry no decoder and are kept
 *               whole. src/weights.c (later phase) is the reader.
 *
 * SPDX-License-Identifier: Unlicense
 *
 *****************************************************************************/

#ifndef HSCL_CONVERT_H
#define HSCL_CONVERT_H

#include <stdint.h>

#include "pth.h" /* PTH_MAX_DIMS, struct pth_file. */

#define HSCL_MAGIC "HSCLFMT1"
#define HSCL_FORMAT_VERSION 1
#define HSCL_NAME_MAX 120

enum hscl_fmt_precision { HSCL_FP32 = 0, HSCL_FP16 = 1 };

/* Header (64 bytes) and tensor table entry (216 bytes): the .hscl
 * layout, shared by the converter, the reader (src/weights.c) and the
 * tests. All multi-byte values little endian. */
struct hscl_header {
    char magic[8];
    uint32_t version;
    uint32_t precision;
    uint32_t ntensors;
    uint32_t entry_size;
    uint64_t header_size;
    uint64_t file_size;
    uint64_t reserved[3];
};

struct hscl_entry {
    uint32_t name_len;
    uint32_t ndim;
    char name[HSCL_NAME_MAX];
    int64_t shape[PTH_MAX_DIMS];
    int64_t data_off;
    uint64_t nbytes;
    uint64_t reserved;
};

_Static_assert(sizeof(struct hscl_header) == 64, "hscl header is 64 bytes");
_Static_assert(sizeof(struct hscl_entry) == 216, "hscl entry is 216 bytes");

struct hscl_convert_opts {
    int keep_decoder;              /* Keep MAE decoder tensors. */
    enum hscl_fmt_precision precision; /* Stored dtype. */
};

/* Convert a PyTorch checkpoint to .hscl. Returns HSCL_OK or a negative
 * HSCL_E* code (message via hscl_errmsg()). A file that fails before
 * the final header rewrite keeps file_size 0 and is rejected by the
 * reader; the output is never half-valid. */
int hscl_convert(const char *pth_path, const char *out_path,
                 const struct hscl_convert_opts *opts);

/* Round-to-nearest-even float32 -> float16, as stored by the converter
 * (exported for the unit test; matches torch's .half()). */
uint16_t hscl_float_to_half(float f);

/* Exact float16 -> float32 (every half value round-trips). */
float hscl_half_to_float(uint16_t h);

#endif /* HSCL_CONVERT_H */
