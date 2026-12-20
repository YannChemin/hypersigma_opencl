/****************************************************************************
 *
 * MODULE:       hscl
 * AUTHOR(S):    Yann Chemin <dr.yann.chemin gmail.com>
 * PURPOSE:      OpenCL platform/device selection, program build and
 *               buffer helpers (P2.0); the contract is in ocl.h. Ported
 *               from ~/dev/i.sam3.opencl/ocl_backend.c: same device
 *               search, same profile classification (including the PCI
 *               removable check for eGPUs), same buffer placement rules
 *               (host-allocated only on CPU devices, mapped transfers on
 *               iGPU, pinned staging on eGPU), but on the hscl error
 *               channel instead of GRASS, and one program built with
 *               -DHSCL_F16 for precision=fp16 instead of a second
 *               half-weights program.
 *
 * SPDX-License-Identifier: Unlicense
 *
 *****************************************************************************/

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "convert.h" /* hscl_float_to_half. */
#include "err.h"
#include "hscl.h"
#include "ocl.h"

#include "kernels_cl.h" /* Generated from src/kernels.cl at build time. */

int hscl_ocl_check(cl_int err, const char *what)
{
    if (err != CL_SUCCESS) {
        hscl_set_error(HSCL_E_IO, "OpenCL: %s failed: %s (%d)", what,
                       hscl_ocl_errstr(err), (int)err);
        return HSCL_E_IO;
    }
    return HSCL_OK;
}

const char *hscl_ocl_errstr(cl_int err)
{
    switch (err) {
    case CL_SUCCESS:
        return "CL_SUCCESS";
    case CL_DEVICE_NOT_FOUND:
        return "CL_DEVICE_NOT_FOUND";
    case CL_MEM_OBJECT_ALLOCATION_FAILURE:
        return "CL_MEM_OBJECT_ALLOCATION_FAILURE";
    case CL_OUT_OF_RESOURCES:
        return "CL_OUT_OF_RESOURCES";
    case CL_OUT_OF_HOST_MEMORY:
        return "CL_OUT_OF_HOST_MEMORY";
    case CL_BUILD_PROGRAM_FAILURE:
        return "CL_BUILD_PROGRAM_FAILURE";
    case CL_INVALID_VALUE:
        return "CL_INVALID_VALUE";
    case CL_INVALID_BUFFER_SIZE:
        return "CL_INVALID_BUFFER_SIZE";
    case CL_INVALID_KERNEL_NAME:
        return "CL_INVALID_KERNEL_NAME";
    case CL_INVALID_KERNEL_ARGS:
        return "CL_INVALID_KERNEL_ARGS";
    case CL_INVALID_ARG_INDEX:
        return "CL_INVALID_ARG_INDEX";
    case CL_INVALID_ARG_VALUE:
        return "CL_INVALID_ARG_VALUE";
    case CL_INVALID_ARG_SIZE:
        return "CL_INVALID_ARG_SIZE";
    case CL_INVALID_WORK_GROUP_SIZE:
        return "CL_INVALID_WORK_GROUP_SIZE";
    case CL_INVALID_WORK_ITEM_SIZE:
        return "CL_INVALID_WORK_ITEM_SIZE";
    case CL_INVALID_GLOBAL_WORK_SIZE:
        return "CL_INVALID_GLOBAL_WORK_SIZE";
    case CL_INVALID_MEM_OBJECT:
        return "CL_INVALID_MEM_OBJECT";
    case CL_INVALID_COMMAND_QUEUE:
        return "CL_INVALID_COMMAND_QUEUE";
    default:
        return "unknown OpenCL error";
    }
}

const char *hscl_ocl_arch_name(int arch)
{
    static const char *names[] = {"cpu", "igpu", "dgpu", "egpu"};

    return arch >= 0 && arch <= HSCL_ARCH_EGPU ? names[arch] : "?";
}

size_t hscl_ocl_elemsize(const struct hscl_ocl *o) { return o->fp16 ? 2 : 4; }

void hscl_ocl_describe(const struct hscl_ocl *o, char *buf, size_t sz)
{
    snprintf(buf, sz,
             "%.200s on %.200s, %lu MiB, max buffer %lu MiB, local %lu KiB, "
             "tensors in %s",
             o->device_name, o->platform_name,
             (unsigned long)(o->global_mem >> 20),
             (unsigned long)(o->max_alloc >> 20),
             (unsigned long)(o->local_mem >> 10), o->fp16 ? "fp16" : "fp32");
}

struct candidate {
    cl_platform_id platform;
    cl_device_id device;
};

/* Case-insensitive substring search (strcasestr is a GNU extension). */
static int contains_ci(const char *hay, const char *needle)
{
    size_t i, j, nl = strlen(needle);

    if (!nl)
        return 1;
    for (i = 0; hay[i]; i++) {
        for (j = 0; j < nl && hay[i + j] &&
                    tolower((unsigned char)hay[i + j]) ==
                        tolower((unsigned char)needle[j]);
             j++)
            ;
        if (j == nl)
            return 1;
    }
    return 0;
}

/* HSCL_PLATFORM: keep only the platforms whose name contains it (a
 * substring, case-insensitive), e.g. "rusticl" or "intel". NULL or
 * empty: every platform. */
static int platform_wanted(cl_platform_id p)
{
    const char *want = getenv("HSCL_PLATFORM");
    char name[256];

    if (!want || !*want)
        return 1;
    if (clGetPlatformInfo(p, CL_PLATFORM_NAME, sizeof(name), name, NULL) !=
        CL_SUCCESS)
        return 0;
    return contains_ci(name, want);
}

/* Append the devices of the given type found on all platforms, in
 * platform order, without duplicates. */
static int list_devices(cl_device_type type, struct candidate *out, int n,
                        int max)
{
    cl_platform_id platforms[16];
    cl_device_id devices[8];
    cl_uint np, nd, p, d;
    int k;

    if (clGetPlatformIDs(16, platforms, &np) != CL_SUCCESS)
        return n;
    for (p = 0; p < np; p++) {
        if (!platform_wanted(platforms[p]))
            continue;
        if (clGetDeviceIDs(platforms[p], type, 8, devices, &nd) != CL_SUCCESS)
            continue;
        for (d = 0; d < nd && n < max; d++) {
            for (k = 0; k < n; k++)
                if (out[k].device == devices[d])
                    break;
            if (k == n) {
                out[n].platform = platforms[p];
                out[n++].device = devices[d];
            }
        }
    }
    return n;
}

#ifndef CL_DEVICE_PCI_BUS_INFO_KHR
#define CL_DEVICE_PCI_BUS_INFO_KHR 0x410F
#endif
#ifndef CL_DEVICE_PCI_BUS_ID_NV
#define CL_DEVICE_PCI_BUS_ID_NV 0x4008
#define CL_DEVICE_PCI_SLOT_ID_NV 0x4009
#endif

/* Non-zero when Linux marks the device's PCI function as removable
 * (Thunderbolt / USB4 eGPU). The PCI address comes from
 * cl_khr_pci_bus_info, or from the NVIDIA query; 0 when unknown. */
static int pci_removable(cl_device_id device)
{
    struct {
        cl_uint domain, bus, device, function;
    } pci;
    char path[96], buf[32];
    cl_uint nv_bus, nv_slot;
    FILE *f;
    int r = 0;

    if (clGetDeviceInfo(device, CL_DEVICE_PCI_BUS_INFO_KHR, sizeof(pci), &pci,
                        NULL) != CL_SUCCESS) {
        if (clGetDeviceInfo(device, CL_DEVICE_PCI_BUS_ID_NV, sizeof(nv_bus),
                            &nv_bus, NULL) != CL_SUCCESS ||
            clGetDeviceInfo(device, CL_DEVICE_PCI_SLOT_ID_NV, sizeof(nv_slot),
                            &nv_slot, NULL) != CL_SUCCESS)
            return 0;
        pci.domain = 0;
        pci.bus = nv_bus;
        pci.device = nv_slot >> 3;
        pci.function = nv_slot & 7;
    }
    snprintf(path, sizeof(path),
             "/sys/bus/pci/devices/%04x:%02x:%02x.%x/removable", pci.domain,
             pci.bus, pci.device, pci.function);
    f = fopen(path, "r");
    if (!f)
        return 0;
    if (fgets(buf, sizeof(buf), f))
        r = strncmp(buf, "removable", 9) == 0;
    fclose(f);
    return r;
}

/* Classify one device (port of i.sam3's select_arch detection). */
static int classify(cl_device_type type, int unified, int removable,
                    const char **why)
{
    if ((type & CL_DEVICE_TYPE_CPU) != 0) {
        *why = "CPU device";
        return HSCL_ARCH_CPU;
    }
    if ((type & CL_DEVICE_TYPE_GPU) != 0) {
        if (unified) {
            *why = "GPU sharing host memory";
            return HSCL_ARCH_IGPU;
        }
        if (removable) {
            *why = "GPU on a removable PCI link (Thunderbolt/USB4)";
            return HSCL_ARCH_EGPU;
        }
        *why = "GPU with its own memory";
        return HSCL_ARCH_DGPU;
    }
    *why = "non-GPU, non-CPU device";
    return HSCL_ARCH_CPU;
}

/* Does this device fit a forced profile? */
static int matches_arch(int arch, cl_device_type type, int unified,
                        int removable)
{
    int gpu = (type & CL_DEVICE_TYPE_GPU) != 0;

    switch (arch) {
    case HSCL_ARCH_CPU:
        return (type & CL_DEVICE_TYPE_CPU) != 0;
    case HSCL_ARCH_IGPU:
        return gpu && unified;
    case HSCL_ARCH_EGPU:
        return gpu && !unified && removable;
    case HSCL_ARCH_DGPU:
        return gpu && !unified && !removable;
    }
    return 0;
}

/* Set up context, queue and program on one device. Returns HSCL_OK when
 * the kernels build; the build log is stored in log (capacity sz, may be
 * NULL) on failure. */
static int try_device(struct hscl_ocl *o, const struct candidate *c, char *log,
                      size_t logsz)
{
    size_t len = strlen(kernels_cl);
    char version[128];
    const char *opts;
    char opts_full[192];
    cl_device_type type = 0;
    cl_bool unified = CL_FALSE;
    cl_int err;

    o->platform = c->platform;
    o->device = c->device;
    clGetPlatformInfo(c->platform, CL_PLATFORM_NAME, sizeof(o->platform_name),
                      o->platform_name, NULL);
    clGetDeviceInfo(c->device, CL_DEVICE_NAME, sizeof(o->device_name),
                    o->device_name, NULL);
    clGetDeviceInfo(c->device, CL_DEVICE_MAX_MEM_ALLOC_SIZE, sizeof(cl_ulong),
                    &o->max_alloc, NULL);
    clGetDeviceInfo(c->device, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(cl_ulong),
                    &o->global_mem, NULL);
    clGetDeviceInfo(c->device, CL_DEVICE_LOCAL_MEM_SIZE, sizeof(cl_ulong),
                    &o->local_mem, NULL);
    clGetDeviceInfo(c->device, CL_DEVICE_TYPE, sizeof(type), &type, NULL);
    o->dev_type = type;
    o->is_gpu = (type & CL_DEVICE_TYPE_GPU) != 0;
    clGetDeviceInfo(c->device, CL_DEVICE_HOST_UNIFIED_MEMORY, sizeof(unified),
                    &unified, NULL);
    o->unified = unified == CL_TRUE;

    /* The kernels are OpenCL C 1.1; request 1.2 where available. */
    version[0] = '\0';
    clGetDeviceInfo(c->device, CL_DEVICE_OPENCL_C_VERSION, sizeof(version),
                    version, NULL);
    opts = strncmp(version, "OpenCL C 1.1", 12) == 0 ||
                   strncmp(version, "OpenCL C 1.0", 12) == 0
               ? "-cl-std=CL1.1 -cl-mad-enable"
               : "-cl-std=CL1.2 -cl-mad-enable";
    snprintf(opts_full, sizeof(opts_full), "%s%s", opts,
             o->fp16 ? " -DHSCL_F16" : "");

    {
        cl_int cerr;

        o->context = clCreateContext(NULL, 1, &c->device, NULL, NULL, &cerr);
        if (cerr != CL_SUCCESS) {
            hscl_ocl_check(cerr, "clCreateContext");
            return HSCL_E_IO;
        }
    }
    /* Developer aid: HSCL_PROFILE_KERNELS=1 times every kernel launch
     * (hscl_ocl_launch accumulates the GPU time per kernel; the report
     * goes out through the context's log callback at destroy). */
    o->profile_kernels = getenv("HSCL_PROFILE_KERNELS") != NULL;
    {
        cl_int qerr;

        o->queue = clCreateCommandQueue(
            o->context, c->device,
            o->profile_kernels ? CL_QUEUE_PROFILING_ENABLE : 0, &qerr);
        if (qerr != CL_SUCCESS) {
            hscl_ocl_check(qerr, "clCreateCommandQueue");
            return HSCL_E_IO;
        }
    }
    {
        const char *srcs[1] = {kernels_cl};
        cl_int perr;

        o->program =
            clCreateProgramWithSource(o->context, 1, srcs, &len, &perr);
        if (perr != CL_SUCCESS) {
            hscl_ocl_check(perr, "clCreateProgramWithSource");
            return HSCL_E_IO;
        }
    }
    err = clBuildProgram(o->program, 1, &c->device, opts_full, NULL, NULL);
    if (err == CL_SUCCESS)
        return HSCL_OK;

    if (log) {
        size_t loglen = 0;

        clGetProgramBuildInfo(o->program, c->device, CL_PROGRAM_BUILD_LOG, 0,
                              NULL, &loglen);
        if (loglen > logsz - 1)
            loglen = logsz - 1;
        clGetProgramBuildInfo(o->program, c->device, CL_PROGRAM_BUILD_LOG,
                              loglen, log, NULL);
        log[loglen] = '\0';
    }
    clReleaseProgram(o->program);
    clReleaseCommandQueue(o->queue);
    clReleaseContext(o->context);
    o->program = NULL;
    o->queue = NULL;
    o->context = NULL;
    return HSCL_E_IO;
}

int hscl_ocl_init(struct hscl_ocl *o, const char *profile_opt,
                  const char *precision_opt)
{
    struct candidate cand[32];
    static char build_log[4096];
    int forced = -1, n = 0, i, rc = HSCL_OK;

    memset(o, 0, sizeof(*o));
    if (!profile_opt || !*profile_opt)
        profile_opt = getenv("HSCL_PROFILE");
    if (!profile_opt || !*profile_opt)
        profile_opt = "auto";
    if (strcmp(profile_opt, "auto") == 0)
        forced = -1;
    else if (strcmp(profile_opt, "cpu") == 0)
        forced = HSCL_ARCH_CPU;
    else if (strcmp(profile_opt, "igpu") == 0)
        forced = HSCL_ARCH_IGPU;
    else if (strcmp(profile_opt, "dgpu") == 0)
        forced = HSCL_ARCH_DGPU;
    else if (strcmp(profile_opt, "egpu") == 0)
        forced = HSCL_ARCH_EGPU;
    else {
        hscl_set_error(HSCL_E_RANGE,
                       "Invalid profile <%s> "
                       "(auto, cpu, igpu, dgpu, egpu)",
                       profile_opt);
        return HSCL_E_RANGE;
    }
    if (!precision_opt || !*precision_opt)
        precision_opt = getenv("HSCL_PRECISION");
    if (!precision_opt || !*precision_opt)
        precision_opt = "fp32";
    if (strcmp(precision_opt, "fp32") == 0)
        o->fp16 = 0;
    else if (strcmp(precision_opt, "fp16") == 0)
        o->fp16 = 1;
    else {
        hscl_set_error(HSCL_E_RANGE, "Invalid precision <%s> (fp32, fp16)",
                       precision_opt);
        return HSCL_E_RANGE;
    }

    if (forced < 0) {
        n = list_devices(CL_DEVICE_TYPE_GPU, cand, n, 32);
        n = list_devices(CL_DEVICE_TYPE_CPU, cand, n, 32);
        n = list_devices(CL_DEVICE_TYPE_ALL, cand, n, 32);
    }
    else if (forced == HSCL_ARCH_CPU)
        n = list_devices(CL_DEVICE_TYPE_CPU, cand, n, 32);
    else {
        /* GPU profiles: enumerate the GPUs, then keep only those whose
         * memory/unified/PCI properties match the forced profile. */
        int m = list_devices(CL_DEVICE_TYPE_GPU, cand, 0, 32);

        for (i = 0; i < m; i++) {
            cl_device_type type = 0;
            cl_bool unified = CL_FALSE;

            clGetDeviceInfo(cand[i].device, CL_DEVICE_TYPE, sizeof(type), &type,
                            NULL);
            clGetDeviceInfo(cand[i].device, CL_DEVICE_HOST_UNIFIED_MEMORY,
                            sizeof(unified), &unified, NULL);
            if (matches_arch(forced, type, unified == CL_TRUE,
                             pci_removable(cand[i].device)))
                cand[n++] = cand[i];
        }
    }
    if (n == 0) {
        hscl_set_error(HSCL_E_NOTFOUND,
                       "OpenCL: no usable device for profile <%s>%s",
                       profile_opt, forced < 0 ? "" : " (forced)");
        return HSCL_E_NOTFOUND;
    }

    /* The same GPU can be exposed by several platforms (e.g. Mesa Clover
     * and rusticl) of which only some compile the kernels: take the
     * first one that does. */
    for (i = 0; i < n;) {
        build_log[0] = '\0';
        rc = try_device(o, &cand[i], build_log, sizeof(build_log));
        if (rc == HSCL_OK)
            break;
        if (getenv("HSCL_DEBUG"))
            fprintf(stderr,
                    "hscl: kernels do not build on <%s> [%s], trying the "
                    "next device\nbuild log:\n%s\n",
                    o->device_name, o->platform_name, build_log);
        i++;
    }
    if (i == n) {
        hscl_set_error(HSCL_E_IO,
                       "OpenCL: kernel build failed on every candidate "
                       "device; last build log:\n%s",
                       build_log);
        return HSCL_E_IO;
    }

    {
        const char *why;
        int arch =
            classify(o->dev_type, o->unified, pci_removable(o->device), &why);

        if (forced >= 0) {
            o->arch = forced;
            snprintf(o->arch_why, sizeof(o->arch_why), "forced by profile=%s",
                     profile_opt);
        }
        else {
            o->arch = arch;
            snprintf(o->arch_why, sizeof(o->arch_why), "%s", why);
        }
    }
    if (getenv("HSCL_DEBUG")) {
        char desc[512];

        hscl_ocl_describe(o, desc, sizeof(desc));
        fprintf(stderr, "hscl: OpenCL device: %s\nhscl: profile: %s (%s)\n",
                desc, hscl_ocl_arch_name(o->arch), o->arch_why);
    }
    return HSCL_OK;
}

void hscl_ocl_free(struct hscl_ocl *o)
{
    if (o->staging) {
        clEnqueueUnmapMemObject(o->queue, o->staging, o->staging_ptr, 0, NULL,
                                NULL);
        clFinish(o->queue);
        clReleaseMemObject(o->staging);
    }
    if (o->program)
        clReleaseProgram(o->program);
    if (o->queue)
        clReleaseCommandQueue(o->queue);
    if (o->context)
        clReleaseContext(o->context);
    memset(o, 0, sizeof(*o));
}

int hscl_ocl_alloc(struct hscl_ocl *o, cl_mem *out, size_t n, const char *what)
{
    cl_int err;

    *out = NULL;
    if (n == 0)
        n = 4;
    if (n > o->max_alloc) {
        hscl_set_error(HSCL_E_RANGE,
                       "OpenCL: buffer <%s> needs %lu MiB, more than the "
                       "device maximum allocation of %lu MiB",
                       what, (unsigned long)(n >> 20),
                       (unsigned long)(o->max_alloc >> 20));
        return HSCL_E_RANGE;
    }
    /* A CPU device gets buffers in host memory. On an integrated GPU the
     * driver places them: host-allocated buffers made Intel's kernels
     * about 15 % slower; transfers are mapped instead (hscl_ocl_write). */
    *out = clCreateBuffer(
        o->context,
        CL_MEM_READ_WRITE |
            (o->arch == HSCL_ARCH_CPU ? CL_MEM_ALLOC_HOST_PTR : 0),
        n, NULL, &err);
    if (err != CL_SUCCESS) {
        hscl_ocl_check(err, what);
        return HSCL_E_IO;
    }
    return HSCL_OK;
}

/* Transfers of at least this size go through the pinned staging buffer
 * on an eGPU. */
#define STAGING_MIN (64 << 10)

/* Pinned host buffer of at least n bytes, kept mapped (egpu). */
static void *staging(struct hscl_ocl *o, size_t n)
{
    cl_int err;

    if (n <= o->staging_size)
        return o->staging_ptr;
    if (o->staging) {
        clEnqueueUnmapMemObject(o->queue, o->staging, o->staging_ptr, 0, NULL,
                                NULL);
        clFinish(o->queue);
        clReleaseMemObject(o->staging);
        o->staging = NULL;
        o->staging_ptr = NULL;
        o->staging_size = 0;
    }
    o->staging = clCreateBuffer(
        o->context, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, n, NULL, &err);
    if (err != CL_SUCCESS) {
        hscl_ocl_check(err, "clCreateBuffer (staging)");
        return NULL;
    }
    o->staging_ptr = clEnqueueMapBuffer(o->queue, o->staging, CL_TRUE,
                                        CL_MAP_READ | CL_MAP_WRITE, 0, n, 0,
                                        NULL, NULL, &err);
    if (err != CL_SUCCESS) {
        hscl_ocl_check(err, "clEnqueueMapBuffer (staging)");
        clReleaseMemObject(o->staging);
        o->staging = NULL;
        return NULL;
    }
    o->staging_size = n;
    return o->staging_ptr;
}

int hscl_ocl_write(struct hscl_ocl *o, cl_mem dst, size_t off, const void *src,
                   size_t n)
{
    cl_int err;
    void *p;

    if (n == 0)
        return HSCL_OK;
    if (o->arch == HSCL_ARCH_CPU || o->arch == HSCL_ARCH_IGPU) {
        p = clEnqueueMapBuffer(o->queue, dst, CL_TRUE, CL_MAP_WRITE, off, n, 0,
                               NULL, NULL, &err);
        if (err != CL_SUCCESS)
            return hscl_ocl_check(err, "clEnqueueMapBuffer (write)");
        memcpy(p, src, n);
        err = clEnqueueUnmapMemObject(o->queue, dst, p, 0, NULL, NULL);
        if (err != CL_SUCCESS)
            return hscl_ocl_check(err, "clEnqueueUnmapMemObject (write)");
        return HSCL_OK;
    }
    if (o->arch == HSCL_ARCH_EGPU && n >= STAGING_MIN) {
        p = staging(o, n);
        if (!p)
            return HSCL_E_IO;
        memcpy(p, src, n);
        src = p;
    }
    err = clEnqueueWriteBuffer(o->queue, dst, CL_TRUE, off, n, src, 0, NULL,
                               NULL);
    if (err != CL_SUCCESS)
        return hscl_ocl_check(err, "clEnqueueWriteBuffer");
    return HSCL_OK;
}

int hscl_ocl_read(struct hscl_ocl *o, cl_mem src, size_t off, void *dst,
                  size_t n)
{
    cl_int err;
    void *p;

    if (n == 0)
        return HSCL_OK;
    if (o->arch == HSCL_ARCH_CPU || o->arch == HSCL_ARCH_IGPU) {
        p = clEnqueueMapBuffer(o->queue, src, CL_TRUE, CL_MAP_READ, off, n, 0,
                               NULL, NULL, &err);
        if (err != CL_SUCCESS)
            return hscl_ocl_check(err, "clEnqueueMapBuffer (read)");
        memcpy(dst, p, n);
        err = clEnqueueUnmapMemObject(o->queue, src, p, 0, NULL, NULL);
        if (err != CL_SUCCESS)
            return hscl_ocl_check(err, "clEnqueueUnmapMemObject (read)");
        return HSCL_OK;
    }
    if (o->arch == HSCL_ARCH_EGPU && n >= STAGING_MIN) {
        p = staging(o, n);
        if (!p)
            return HSCL_E_IO;
        err = clEnqueueReadBuffer(o->queue, src, CL_TRUE, off, n, p, 0, NULL,
                                  NULL);
        if (err != CL_SUCCESS)
            return hscl_ocl_check(err, "clEnqueueReadBuffer (staging)");
        memcpy(dst, p, n);
        return HSCL_OK;
    }
    err =
        clEnqueueReadBuffer(o->queue, src, CL_TRUE, off, n, dst, 0, NULL, NULL);
    if (err != CL_SUCCESS)
        return hscl_ocl_check(err, "clEnqueueReadBuffer");
    return HSCL_OK;
}

int hscl_ocl_upload(struct hscl_ocl *o, cl_mem *out, const void *src, size_t n,
                    const char *what)
{
    int rc = hscl_ocl_alloc(o, out, n, what);

    if (rc != HSCL_OK)
        return rc;
    rc = hscl_ocl_write(o, *out, 0, src, n);
    if (rc != HSCL_OK) {
        hscl_ocl_release(out);
        return rc;
    }
    return HSCL_OK;
}

int hscl_ocl_alloc_f32(struct hscl_ocl *o, cl_mem *out, size_t count,
                       const char *what)
{
    return hscl_ocl_alloc(o, out, count * hscl_ocl_elemsize(o), what);
}

/* Host floats -> device tensor storage: converted to IEEE half
 * (round to nearest even, the same conversion as the .hscl files) when
 * precision=fp16, uploaded as floats otherwise. */
int hscl_ocl_write_f32(struct hscl_ocl *o, cl_mem dst, const float *src,
                       size_t count, const char *what)
{
    if (!o->fp16)
        return hscl_ocl_write(o, dst, 0, src, count * sizeof(float));
    {
        uint16_t *h = malloc(count * sizeof(*h));
        size_t i;
        int rc;

        if (!h) {
            hscl_set_error(HSCL_E_MEM, "Out of memory converting <%s>", what);
            return HSCL_E_MEM;
        }
        for (i = 0; i < count; i++)
            h[i] = hscl_float_to_half(src[i]);
        rc = hscl_ocl_write(o, dst, 0, h, count * sizeof(*h));
        free(h);
        return rc;
    }
}

int hscl_ocl_upload_f32(struct hscl_ocl *o, cl_mem *out, const float *src,
                        size_t count, const char *what)
{
    int rc = hscl_ocl_alloc_f32(o, out, count, what);

    if (rc != HSCL_OK)
        return rc;
    rc = hscl_ocl_write_f32(o, *out, src, count, what);
    if (rc != HSCL_OK) {
        hscl_ocl_release(out);
        return rc;
    }
    return HSCL_OK;
}

/* Device tensor storage -> host floats (the read side of
 * hscl_ocl_write_f32): converted from IEEE half when precision=fp16. */
int hscl_ocl_read_f32(struct hscl_ocl *o, cl_mem src, float *dst, size_t count,
                      const char *what)
{
    if (!o->fp16)
        return hscl_ocl_read(o, src, 0, dst, count * sizeof(float));
    {
        uint16_t *h = malloc(count * sizeof(*h));
        size_t i;
        int rc;

        if (!h) {
            hscl_set_error(HSCL_E_MEM, "Out of memory converting <%s>", what);
            return HSCL_E_MEM;
        }
        rc = hscl_ocl_read(o, src, 0, h, count * sizeof(*h));
        if (rc == HSCL_OK)
            for (i = 0; i < count; i++)
                dst[i] = hscl_half_to_float(h[i]);
        free(h);
        return rc;
    }
}

cl_kernel hscl_ocl_kernel(struct hscl_ocl *o, const char *name)
{
    cl_int err;
    cl_kernel k = clCreateKernel(o->program, name, &err);

    if (err != CL_SUCCESS) {
        hscl_set_error(HSCL_E_NOTFOUND, "OpenCL: kernel <%s> not found: %s",
                       name, hscl_ocl_errstr(err));
        return NULL;
    }
    return k;
}

/* Accumulate one timed launch under `name` (a distinct name gets one
 * of the HSCL_PROF_MAX slots; past that, launches are not timed). */
static void hscl_prof_add(struct hscl_ocl *o, const char *name, cl_ulong ns)
{
    int i;

    for (i = 0; i < o->prof_n; i++)
        if (strcmp(o->prof[i].name, name) == 0)
            break;
    if (i == o->prof_n) {
        if (o->prof_n >= HSCL_PROF_MAX)
            return; /* Table full: skip the accounting. */
        snprintf(o->prof[i].name, sizeof(o->prof[i].name), "%s", name);
        o->prof[i].min_ns = (cl_ulong)-1;
        o->prof[i].max_ns = 0;
        o->prof_n++;
    }
    o->prof[i].n++;
    o->prof[i].total_ns += ns;
    if (ns < o->prof[i].min_ns)
        o->prof[i].min_ns = ns;
    if (ns > o->prof[i].max_ns)
        o->prof[i].max_ns = ns;
}

cl_int hscl_ocl_launch(struct hscl_ocl *o, cl_kernel k, const char *name,
                       cl_uint work_dim, const size_t *gws, const size_t *lws)
{
    cl_event ev = NULL;
    cl_int err;

    if (!o->profile_kernels)
        return clEnqueueNDRangeKernel(o->queue, k, work_dim, NULL, gws, lws, 0,
                                      NULL, NULL);
    err = clEnqueueNDRangeKernel(o->queue, k, work_dim, NULL, gws, lws, 0, NULL,
                                 &ev);
    if (err != CL_SUCCESS)
        return err;
    err = clWaitForEvents(1, &ev);
    if (err == CL_SUCCESS) {
        cl_ulong t0 = 0, t1 = 0;

        clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_START, sizeof(t0), &t0,
                                NULL);
        clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_END, sizeof(t1), &t1,
                                NULL);
        hscl_prof_add(o, name, t1 > t0 ? t1 - t0 : 0);
    }
    clReleaseEvent(ev);
    return err;
}

void hscl_ocl_profile_report(struct hscl_ocl *o,
                             void (*log)(void *user, int level,
                                         const char *msg),
                             void *user)
{
    int order[HSCL_PROF_MAX], i, j;
    cl_ulong total = 0;

    if (!o->profile_kernels || o->prof_n == 0 || !log)
        return;
    /* Slowest first: selection sort over the entry indices. */
    for (i = 0; i < o->prof_n; i++)
        order[i] = i;
    for (i = 0; i < o->prof_n; i++)
        for (j = i + 1; j < o->prof_n; j++)
            if (o->prof[order[j]].total_ns > o->prof[order[i]].total_ns) {
                int t = order[i];

                order[i] = order[j];
                order[j] = t;
            }
    for (i = 0; i < o->prof_n; i++) {
        const struct hscl_prof_entry *e = &o->prof[order[i]];
        char line[256];

        total += e->total_ns;
        snprintf(line, sizeof(line),
                 "  %-22s n=%-7lu total=%9.2f ms  avg=%9.1f us  "
                 "min=%8.1f us  max=%9.1f us",
                 e->name, e->n, e->total_ns / 1e6,
                 e->n ? (double)e->total_ns / e->n / 1e3 : 0.0,
                 e->min_ns == (cl_ulong)-1 ? 0.0 : e->min_ns / 1e3,
                 e->max_ns / 1e3);
        log(user, 0, line);
    }
    {
        char line[128];

        snprintf(line, sizeof(line),
                 "  %-22s            total=%9.2f ms  (%d kernels)", "TOTAL",
                 total / 1e6, o->prof_n);
        log(user, 0, line);
    }
}

void hscl_ocl_release(cl_mem *m)
{
    if (*m) {
        clReleaseMemObject(*m);
        *m = NULL;
    }
}
