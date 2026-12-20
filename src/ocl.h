/****************************************************************************
 *
 * MODULE:       hscl
 * AUTHOR(S):    Yann Chemin <dr.yann.chemin gmail.com>
 * PURPOSE:      OpenCL platform/device selection, program build and
 *               buffer helpers (P2.0). Ported from the proven
 *               ~/dev/i.sam3.opencl/ocl_backend.c to the hscl error
 *               channel (negative HSCL_E* codes, no GRASS): a forced
 *               profile that cannot run fails loudly, auto never falls
 *               back silently.
 *
 * SPDX-License-Identifier: Unlicense
 *
 *****************************************************************************/

#ifndef HSCL_OCL_H
#define HSCL_OCL_H

/* Target the OpenCL 1.2 API, the common denominator of PoCL, Mesa
 * rusticl/Clover and the discrete GPU vendor ICDs. */
#define CL_TARGET_OPENCL_VERSION 120
#define CL_USE_DEPRECATED_OPENCL_1_2_APIS

#include <CL/cl.h>

#include <stddef.h>

/* Device profiles (profile= option, env HSCL_PROFILE). They choose the
 * buffer strategy and the GEMM kernels:
 * - cpu:  host-memory device (PoCL): mapped buffers, GEMM kernels
 *         without local memory, vectorised along the contiguous axis.
 * - igpu: GPU sharing host memory: transfers by mapping instead of
 *         copying; the driver places the buffers.
 * - dgpu: GPU with its own memory on internal PCIe: device buffers.
 * - egpu: GPU behind a slow link (Thunderbolt, PoCL-Remote): device
 *         buffers, transfers through a pinned staging buffer. */
enum hscl_arch {
    HSCL_ARCH_CPU,
    HSCL_ARCH_IGPU,
    HSCL_ARCH_DGPU,
    HSCL_ARCH_EGPU
};

/* One profiled kernel (HSCL_PROFILE_KERNELS): GPU time of every launch
 * under one name, accumulated in hscl_ocl_launch(). */
#define HSCL_PROF_MAX 48
struct hscl_prof_entry {
    char name[48];
    unsigned long n;   /* launches */
    cl_ulong total_ns; /* sum of START..END */
    cl_ulong min_ns, max_ns;
};

struct hscl_ocl {
    cl_platform_id platform;
    cl_device_id device;
    cl_context context;
    cl_command_queue queue;
    cl_program program;
    char device_name[256];
    char platform_name[256];
    char arch_why[128]; /* Why this profile was chosen. */
    cl_ulong max_alloc;
    cl_ulong global_mem;
    cl_ulong local_mem;
    cl_device_type dev_type;
    int is_gpu;
    int unified;         /* CL_DEVICE_HOST_UNIFIED_MEMORY. */
    int arch;            /* enum hscl_arch. */
    int fp16;            /* Tensor storage is IEEE half (precision=fp16). */
    int profile_kernels; /* HSCL_PROFILE_KERNELS: time every launch. */
    struct hscl_prof_entry prof[HSCL_PROF_MAX];
    int prof_n;     /* Entries in use (names distinct). */
    cl_mem staging; /* Pinned staging buffer (egpu). */
    void *staging_ptr;
    size_t staging_size;
};

/* Select a device and build the embedded kernels. profile_opt is "auto"
 * or one of cpu, igpu, dgpu, egpu (NULL: env HSCL_PROFILE, else "auto");
 * precision_opt is "fp32" or "fp16" (NULL: env HSCL_PRECISION, else
 * "fp32"; fp16 stores every tensor operand as IEEE half, arithmetic
 * stays float). A forced profile with no matching device, or a build
 * failure everywhere, returns a negative HSCL_E* code (message via
 * hscl_errmsg(), build log included). With HSCL_DEBUG set, the chosen
 * device and profile are logged to stderr. */
int hscl_ocl_init(struct hscl_ocl *o, const char *profile_opt,
                  const char *precision_opt);

const char *hscl_ocl_arch_name(int arch);

/* One line describing the selection: device, platform, memory, profile
 * and the reason. For the CLI log ("Log the chosen profile and the
 * reason", TODO.md section 4). */
void hscl_ocl_describe(const struct hscl_ocl *o, char *buf, size_t sz);

/* Element size of the tensor storage type T: 2 with precision=fp16,
 * else 4. */
size_t hscl_ocl_elemsize(const struct hscl_ocl *o);

void hscl_ocl_free(struct hscl_ocl *o);

/* Map an OpenCL error to the hscl error channel; returns HSCL_OK or a
 * negative HSCL_E* code. */
int hscl_ocl_check(cl_int err, const char *what);

const char *hscl_ocl_errstr(cl_int err);

/* Kernel by name (NULL and a message on failure). */
cl_kernel hscl_ocl_kernel(struct hscl_ocl *o, const char *name);

/* Enqueue one NDRange, a drop-in for clEnqueueNDRangeKernel (same
 * cl_int result). With HSCL_PROFILE_KERNELS the queue is created with
 * CL_QUEUE_PROFILING_ENABLE, the launch gets an event that is waited
 * on, and the GPU time (START..END) is accumulated under `name` (a
 * table of HSCL_PROF_MAX distinct names; launches past it are not
 * timed). The caller keeps its own clFinish() when it wants the queue
 * drained; profiling waits make those no-ops. */
cl_int hscl_ocl_launch(struct hscl_ocl *o, cl_kernel k, const char *name,
                       cl_uint work_dim, const size_t *gws, const size_t *lws);

/* One line per profiled kernel, slowest first, plus a total, through
 * log(user, 0, ...) (NULL: no-op). A no-op unless launches were timed
 * (HSCL_PROFILE_KERNELS). Called by hscl_ctx_destroy() when the
 * context has a log callback. */
void hscl_ocl_profile_report(struct hscl_ocl *o,
                             void (*log)(void *user, int level,
                                         const char *msg),
                             void *user);

/* Buffer helpers. alloc/upload allocate in the placement the profile
 * wants (host-allocated only on CPU devices, mapped transfers on iGPU);
 * upload_f32/alloc_f32 convert host floats to the tensor storage type
 * (half when precision=fp16). write/read return negative codes. */
int hscl_ocl_alloc(struct hscl_ocl *o, cl_mem *out, size_t n, const char *what);
int hscl_ocl_upload(struct hscl_ocl *o, cl_mem *out, const void *src, size_t n,
                    const char *what);
int hscl_ocl_alloc_f32(struct hscl_ocl *o, cl_mem *out, size_t count,
                       const char *what);
int hscl_ocl_upload_f32(struct hscl_ocl *o, cl_mem *out, const float *src,
                        size_t count, const char *what);
/* Same conversion into an existing buffer (no allocation): the tensor
 * storage type at offset 0. */
int hscl_ocl_write_f32(struct hscl_ocl *o, cl_mem dst, const float *src,
                       size_t count, const char *what);
/* Device tensor storage -> host floats: read count elements, converting
 * from IEEE half when precision=fp16. */
int hscl_ocl_read_f32(struct hscl_ocl *o, cl_mem src, float *dst, size_t count,
                      const char *what);
int hscl_ocl_write(struct hscl_ocl *o, cl_mem dst, size_t off, const void *src,
                   size_t n);
int hscl_ocl_read(struct hscl_ocl *o, cl_mem src, size_t off, void *dst,
                  size_t n);
void hscl_ocl_release(cl_mem *m);

#endif /* HSCL_OCL_H */
