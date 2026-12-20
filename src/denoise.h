/****************************************************************************
 *
 * MODULE:       hscl
 * AUTHOR(S):    Yann Chemin <dr.yann.chemin@gmail.com>
 * PURPOSE:      P8 denoising graph (doc/denoise_graph.md): the five
 *               submodules of SSFusionFramework - the spatial encoder
 *               (patch embed k2 s2 + pos_embed + 12 blocks, Sample-
 *               Attention at i % 3 != 2, up1 ConvTranspose), the
 *               191-channel adapter (4 blocks, 64x64 grid), the
 *               spectral encoder (band pooling 191 -> 100, spat_map,
 *               12 blocks on a 10x10 grid, l1) and its 128-channel
 *               adapter, then the fusion (pool -> fc_spec -> sigmoid
 *               weights -> (1 + w) * img -> concat -> conv3 -> conv
 *               tail). Plus the full-cube pipeline: min-max scale,
 *               overlap tiling with cosine blend (src/prep.h), the
 *               graph per tile, the blend, the min-max undo and the
 *               optional Gaussian inverse band resampling to a
 *               native grid (--to-native, approximate). Internal to
 *               the library; not part of the public hscl.h API (P9).
 *
 * SPDX-License-Identifier: Unlicense
 *
 *****************************************************************************/

#ifndef HSCL_DENOISE_H
#define HSCL_DENOISE_H

#include "ocl.h"
#include "prep.h"
#include "prog.h"
#include "pth.h"
#include "reader.h"

/* Graph geometry (doc/denoise_graph.md, tests/ref/denoise/model.py). */
#define HSCL_DN_BANDS 191       /* input / output bands (HYDICE WDC) */
#define HSCL_DN_IMG 64          /* tile edge in pixels */
#define HSCL_DN_DIM 768         /* spatial / spectral encoder width */
#define HSCL_DN_HEADS 12
#define HSCL_DN_ADIM 191        /* adapter width */
#define HSCL_DN_AHD 180         /* adapter all_head_dim (12 * 15) */
#define HSCL_DN_AHD_PER_HEAD 15
#define HSCL_DN_SDIM 128        /* adapter_spec width */
#define HSCL_DN_SHD 120         /* adapter_spec all_head_dim (12 * 10) */
#define HSCL_DN_SHD_PER_HEAD 10
#define HSCL_DN_SPAT_N 1024     /* spatial tokens (32 x 32) */
#define HSCL_DN_ADAP_N 4096     /* adapter tokens (64 x 64) */
#define HSCL_DN_SPEC_N 100      /* spectral tokens (pooled bands) */
#define HSCL_DN_SPEC_GRID 10    /* spectral sample grid (10 x 10) */
#define HSCL_DN_P 8             /* SampleAttention n_points */
#define HSCL_DN_SOFF 192        /* sampling_offsets out (heads * P * 2) */
#define HSCL_DN_LN_EPS 1e-6f
/* head_dim ^ -0.5 per stack (qk_scale = None everywhere). */
#define HSCL_DN_SCALE_64 0.125f          /* 64 ^ -0.5 */
#define HSCL_DN_SCALE_15 0.25819888975f  /* 15 ^ -0.5 */
#define HSCL_DN_SCALE_10 0.31622776601f  /* 10 ^ -0.5 */

/* One transformer block of any of the four stacks. Weights are the
 * checkpoint tensors (Linear = [out, in], the transb GEMM layout),
 * uploaded in the tensor storage precision. d_soff_w / d_soff_b are
 * NULL on the regular blocks (only the SampleAttention blocks carry
 * sampling_offsets). No host copies are kept. */
struct hscl_dn_blk {
    int dim; /* 768 (spatial / spectral), 191 (adapter), 128 (ad_spec) */
    cl_mem d_norm1_w, d_norm1_b;
    cl_mem d_qkv_w, d_qkv_b;   /* [3 * ahd, dim], [3 * ahd] */
    cl_mem d_soff_w, d_soff_b; /* [HSCL_DN_SOFF, ahd], [HSCL_DN_SOFF] */
    cl_mem d_proj_w, d_proj_b; /* [dim, ahd], [dim] */
    cl_mem d_norm2_w, d_norm2_b;
    cl_mem d_fc1_w, d_fc1_b; /* [mlp, dim], [mlp] */
    cl_mem d_fc2_w, d_fc2_b; /* [dim, mlp], [dim] */
};

/* A stack of blocks with one geometry: the block runner reads dim /
 * ahd / mlp from it. sample[i] != 0 runs block i's SampleAttention
 * (deformable gather on the Hp x Wp token grid), 0 the regular global
 * MHSA (batched per-head GEMMs + softmax_rows). */
struct hscl_dn_stack {
    int dim, ahd, mlp, depth;
    const unsigned char *sample; /* [depth] */
    struct hscl_dn_blk *blk;
};

/* The denoising model: all four stacks, the fusion weights and the
 * per-tile scratch (fixed sizes - the graph runs one 64x64 tile at a
 * time, B = 1). Borrowed ocl must outlive every run. No host weight
 * copies are kept: the run reads the device buffers only. */
struct hscl_denoise {
    struct hscl_ocl *ocl;

    struct hscl_dn_stack spat; /* 12 blocks, 768, sample at i % 3 != 2 */
    struct hscl_dn_stack adap; /* 4 blocks, 191 */
    struct hscl_dn_stack spec; /* 12 blocks, 768 */
    struct hscl_dn_stack adsp; /* 4 blocks, 128 (adapter_spec) */

    /* spatial front end / back end */
    float *sp_pe_w, *sp_pe_b;  /* Conv2d [DIM, BANDS, 2, 2], [DIM] */
    float *sp_up1_w, *sp_up1_b; /* ConvTranspose [DIM, DIM, 2, 2], [DIM] */
    cl_mem d_sp_pos, d_sp_pe_w, d_sp_pe_b, d_sp_up1_w, d_sp_up1_b;

    /* adapter front end */
    cl_mem d_ad_pos, d_ad_pe_w, d_ad_pe_b;

    /* spectral front end / head */
    cl_mem d_se_spatmap_w, d_se_spatmap_b, d_se_pos, d_se_l1_w;

    /* fusion */
    cl_mem d_fc_w1, d_fc_w2, d_conv3_w, d_conv3_b, d_convt_w, d_convt_b;

    /* SampleAttention reference points, normalised token centres
     * ((x + 0.5) / Wp, (y + 0.5) / Hp), one per grid: 32x32 (spatial),
     * 64x64 (adapter), 10x10 (spectral / ad_spec). */
    cl_mem d_ref32, d_ref64, d_ref10;

    /* Scratch, fixed at load: the two residual streams of each stack,
     * the per-block temporaries and the conv buffers. Sizes in
     * elements; see denoise.c for the layout of each. */
    cl_mem s_xa, s_xb; /* spat streams [SPAT_N, DIM] */
    cl_mem s_tmp, s_qkv; /* [SPAT_N, DIM], [SPAT_N, 3 * DIM] */
    cl_mem s_att, s_h; /* [SPAT_N, DIM], [SPAT_N, 4 * DIM] */
    cl_mem s_scores;   /* [heads * SPAT_N, SPAT_N] (batched heads) */
    cl_mem s_soff;     /* [SPAT_N, HSCL_DN_SOFF] sampling offsets */
    cl_mem s_img32;    /* [DIM, SPAT_N] patch-embed / up1 C-major view */
    cl_mem s_f;        /* [DIM, IMG * IMG] up1 output (adapter input) */

    cl_mem a_xa, a_xb; /* adap streams [ADAP_N, ADIM] */
    cl_mem a_tmp, a_qkv; /* [ADAP_N, ADIM], [ADAP_N, 3 * AHD] */
    cl_mem a_att, a_h;   /* [ADAP_N, AHD], [ADAP_N, 4 * ADIM] */
    cl_mem a_soff;       /* [ADAP_N, HSCL_DN_SOFF] */
    cl_mem a_tok;        /* [ADAP_N, DIM] token-major f (front-end scratch) */
    cl_mem a_img;        /* [ADIM, ADAP_N] adapter output (img) */
    /* The adapter's regular block scores [heads, ADAP_N, ADAP_N] are
     * 768 MB at fp32: its heads run sequentially through a_scores_seq
     * (64 MB) instead of one batched buffer. */
    cl_mem a_scores_seq; /* [ADAP_N, ADAP_N] */

    cl_mem p_xa, p_xb; /* spec streams [SPEC_N, DIM] */
    cl_mem p_tmp, p_qkv; /* [SPEC_N, DIM], [SPEC_N, 3 * DIM] */
    cl_mem p_att, p_h;   /* [SPEC_N, DIM], [SPEC_N, 4 * DIM] */
    cl_mem p_soff;       /* [SPEC_N, HSCL_DN_SOFF] */
    cl_mem p_tok;        /* [ADAP_N, BANDS] flatten of the input */
    cl_mem p_pool;       /* [ADAP_N, SPEC_N] pooled bands */
    cl_mem p_map;        /* [SPEC_N, ADAP_N] spat_map input (transpose) */
    cl_mem p_scores;     /* [heads * SPEC_N, SPEC_N] */

    cl_mem q_xa, q_xb; /* ad_spec streams [SPEC_N, SDIM]; l1 writes q_xa */
    cl_mem q_tmp, q_qkv; /* [SPEC_N, SDIM], [SPEC_N, 3 * SHD] */
    cl_mem q_att, q_h;   /* [SPEC_N, SHD], [SPEC_N, 4 * SDIM] */
    cl_mem q_soff;       /* [SPEC_N, HSCL_DN_SOFF] */
    cl_mem q_scores;     /* [heads * SPEC_N, SPEC_N] */

    /* Fusion. f_cat carries the graph input at element offset 0 (its
     * first BANDS * IMG * IMG elements are x0) and receives ss =
     * (1 + w) * img at offset BANDS * IMG * IMG (ss_scale's ooff):
     * conv3_reconstruct then reads the [2 * BANDS, IMG * IMG] concat
     * straight out of it. f_w2 doubles as the pooled-weights scratch
     * ([SPEC_N] of its BANDS elements) before the fc_spec GEMMs. */
    cl_mem f_cat; /* [2 * BANDS, IMG * IMG] */
    cl_mem f_c3;  /* [BANDS, IMG * IMG] conv3 output */
    cl_mem f_out; /* [BANDS, IMG * IMG] tail output */
    cl_mem f_w1;  /* [SDIM] fc_spec intermediate (post-ReLU) */
    cl_mem f_w2;  /* [BANDS] pooled scratch, then the sigmoid weights */
};

/* Options of hscl_denoise_cube(). */
typedef struct hscl_dn_pipe_opts {
    int tile;    /* tile edge in pixels; 0 -> HSCL_DN_IMG (64). The graph
                  * is fixed at 64x64 tiles: any other value is rejected. */
    int overlap; /* overlap between neighbours in pixels (0: none,
                  * < tile) */
    int scale;   /* enum hscl_scale of the input: HSCL_SCALE_NONE keeps
                  * the data as it is (the graph expects [0, 1]-ish
                  * min-maxed data); HSCL_SCALE_MINMAX scales the cube
                  * to [0, 1] over its valid voxels and undoes the
                  * mapping on the output. */
    /* Optional inverse band resampling (--to-native): resample the
     * denoised HSCL_DN_BANDS-band output onto tgt_wl with Gaussian
     * interpolation (source SRF: the cube's own band metadata - after
     * --bands hydice that is the nominal 10 nm on the HYDICE centres;
     * a cube without wavelengths falls back to the HYDICE grid;
     * target SRF: tgt_fwhm, or nominal 10 nm when NULL). Approximate:
     * the 191-band output is a resampling of the native grid, so the
     * inverse cannot be exact. NULL tgt_wl: off. */
    const float *tgt_wl;
    int n_tgt;
    const float *tgt_fwhm;
    int approximate; /* out: 1 when the resampling ran */
} hscl_dn_pipe_opts_t;

void hscl_dn_pipe_opts_default(hscl_dn_pipe_opts_t *opts);

/* Load the denoising model from an open checkpoint (the "net"
 * state_dict of hypersigma_{gaussian,complex}_noise_model.pth; names
 * per doc/denoise_graph.md) and upload every live tensor in the
 * tensor precision of ocl. Dead weights (doc/denoise_graph.md, "dead
 * checkpoint tensors") are not read. Returns HSCL_OK or a negative
 * HSCL_E* code (message via hscl_errmsg()). */
int hscl_denoise_load(struct hscl_denoise **out, const struct pth_file *pf,
                      struct hscl_ocl *ocl);

void hscl_denoise_free(struct hscl_denoise *d);

/* One 64x64 tile through the full graph.
 *   input: [BANDS, IMG, IMG] float32 NCHW (min-maxed data).
 *   out:   [BANDS, IMG, IMG] float32 NCHW, required.
 * Stage dumps (any NULL: skipped), each float32:
 *   img_out: [BANDS, IMG, IMG] NCHW, the adapter output;
 *   sf_out:  [SPEC_N, 128], the spectral encoder's l1 output;
 *   saf_out: [SPEC_N, 128], the adapter_spec output;
 *   w_out:   [BANDS], the fusion sigmoid weights;
 *   ss_out:  [BANDS, IMG, IMG] NCHW, (1 + w) * img.
 * Returns HSCL_OK or a negative HSCL_E* code. */
int hscl_denoise_run(struct hscl_denoise *d, const float *input, float *out,
                     float *img_out, float *sf_out, float *saf_out,
                     float *w_out, float *ss_out);

/* The full-cube pipeline over an in-memory cube (data [y][x][z],
 * NaN = nodata; the cube is not modified): optional min-max scale
 * (stats over the valid voxels), overlap tiling with the raised-
 * cosine blend, hscl_denoise_run() per tile, blend, min-max undo,
 * optional Gaussian inverse band resampling (opts). Nodata pixels are
 * zero-filled for the graph (its receptive field is wider than one
 * pixel) and re-masked as NaN on the output. The output cube is fresh
 * (hscl_cube_free()); its georeferencing is copied from the input.
 * opts NULL: hscl_dn_pipe_opts_default(). sink: the user progress
 * callback and the MetaMonitor flag (NULL: silent). Returns HSCL_OK
 * or a negative HSCL_E* code. */
int hscl_denoise_cube(struct hscl_denoise *d, const hscl_cube_t *cube,
                      hscl_dn_pipe_opts_t *opts, const struct hscl_sink *sink,
                      hscl_cube_t **out);

#endif /* HSCL_DENOISE_H */