/****************************************************************************
 *
 * MODULE:       hscl
 * AUTHOR(S):    Yann Chemin <dr.yann.chemin gmail.com>
 * PURPOSE:      Minimal reader for PyTorch checkpoints (torch.save zip
 *               format) without any Python dependency: parses the zip
 *               central directory and the archive/data.pkl state_dict
 *               (the pickle opcodes torch emits), and reads tensor
 *               payloads straight out of the stored entries. Adapted
 *               from i.sam3.opencl/pth_loader.c: the GRASS fatal-error
 *               and allocator calls become the hscl error channel and
 *               plain libc, so this file builds standalone and inside
 *               libhscl. Format problems inside pth_open() unwind via
 *               setjmp/longjmp to one cleanup point; the read functions
 *               return negative HSCL_E* codes instead.
 *
 * SPDX-License-Identifier: Unlicense
 *
 *****************************************************************************/

#define _POSIX_C_SOURCE 200809L /* fseeko/ftello */

#include <errno.h>
#include <setjmp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "err.h"
#include "hscl.h"
#include "pth.h"

/* Zip archive handling. torch.save() writes stored (uncompressed)
 * entries, so an entry's payload can be read in place once the local
 * header has been skipped. */

struct zip_entry {
    char *name;
    int method;
    uint64_t size;
    uint64_t local_offset;
};

struct zip_dir {
    int n;
    struct zip_entry *e;
};

/* Error unwinding: helpers running under pth_open()'s setjmp fail by
 * recording the error and longjmp-ing back to it. */
struct pth_err {
    jmp_buf jmp;
};

#define PTH_FAIL(e, code, ...)                                                 \
    do {                                                                       \
        hscl_set_error(code, __VA_ARGS__);                                     \
        longjmp((e)->jmp, 1);                                                  \
    } while (0)

static void *pmalloc(struct pth_err *e, size_t n)
{
    void *p = calloc(1, n ? n : 1);

    if (!p)
        PTH_FAIL(e, HSCL_E_MEM, "Out of memory");
    return p;
}

static void *prealloc(struct pth_err *e, void *old, size_t n)
{
    void *p = realloc(old, n ? n : 1);

    if (!p)
        PTH_FAIL(e, HSCL_E_MEM, "Out of memory");
    return p;
}

static char *pstore(struct pth_err *e, const char *s)
{
    size_t n = strlen(s) + 1;
    char *p = pmalloc(e, n);

    memcpy(p, s, n);
    return p;
}

static uint16_t rd16(const unsigned char *p)
{
    return (uint16_t)(p[0] | (p[1] << 8));
}

static uint32_t rd32(const unsigned char *p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

static uint64_t rd64(const unsigned char *p)
{
    return (uint64_t)rd32(p) | ((uint64_t)rd32(p + 4) << 32);
}

/* Pickle virtual machine, restricted to what torch.save() emits for a
 * state_dict: dicts/OrderedDicts of tensors rebuilt from persistent
 * storage references. Unknown callables yield opaque objects; unknown
 * opcodes are fatal. */

enum pv_type {
    PV_NONE,
    PV_BOOL,
    PV_INT,
    PV_FLOAT,
    PV_STR,
    PV_TUPLE,
    PV_LIST,
    PV_DICT,
    PV_GLOBAL,
    PV_STORAGE,
    PV_TENSOR,
    PV_MARK,
    PV_OBJ
};

struct pv {
    enum pv_type t;
    long i;
    double f;
    char *s;  /* PV_STR text, PV_GLOBAL module, PV_STORAGE key. */
    char *s2; /* PV_GLOBAL name. */
    int n, cap;
    struct pv **items; /* Tuple/list items; dict as k0, v0, k1, v1... */
    enum pth_dtype dtype;
    struct pv *storage;
    int ndim;
    long shape[PTH_MAX_DIMS], stride[PTH_MAX_DIMS];
};

struct pvm {
    struct pth_err *e;
    const unsigned char *p, *end;
    struct pv **stack;
    int sp, scap;
    struct pv **memo;
    long mcap;
    struct pv **all; /* Every allocated value, for cleanup. */
    long nall, allcap;
};

/* Everything pth_open() allocates, in one heap object so the
 * setjmp/longjmp cleanup can reach it without touching automatic
 * variables whose values are indeterminate after longjmp. */
struct pth_state {
    struct pth_file *pf; /* May be partially built. */
    struct zip_dir zd;
    unsigned char *ztail; /* zip_read_dir temporaries, freed on error. */
    unsigned char *zcd;
    unsigned char *buf; /* The whole data.pkl. */
    char *prefix;       /* Zip folder of the storages, e.g. "archive/". */
    char *name;         /* Scratch for "<prefix>data/<key>". */
    struct pvm m;
    int ok;
};

static void read_at(struct pth_err *e, FILE *fp, off_t off, void *buf, size_t n,
                    const char *path)
{
    if (fseeko(fp, off, SEEK_SET) != 0 || fread(buf, 1, n, fp) != n)
        PTH_FAIL(e, HSCL_E_IO,
                 "Unable to read %lu bytes at offset %lld in <%s>",
                 (unsigned long)n, (long long)off, path);
}

/* Same read without the unwinding context (used by the read
 * functions, which report errors by return code). */
static int rd_at(FILE *fp, off_t off, void *buf, size_t n, const char *path)
{
    if (fseeko(fp, off, SEEK_SET) != 0 || fread(buf, 1, n, fp) != n) {
        hscl_set_error(HSCL_E_IO,
                       "Unable to read %lu bytes at offset %lld in <%s>",
                       (unsigned long)n, (long long)off, path);
        return HSCL_E_IO;
    }
    return HSCL_OK;
}

static void zip_read_dir(struct pth_err *e, FILE *fp, const char *path,
                         struct zip_dir *zd, struct pth_state *st)
{
    unsigned char *tail, *cd, *p;
    off_t fsize, tail_off, eocd;
    size_t tail_len;
    uint64_t cd_off, cd_size, nent;
    long i;

    if (fseeko(fp, 0, SEEK_END) != 0)
        PTH_FAIL(e, HSCL_E_IO, "Unable to seek in <%s>", path);
    fsize = ftello(fp);
    if (fsize < 0)
        PTH_FAIL(e, HSCL_E_IO, "Unable to size <%s>: %s", path,
                 strerror(errno));
    tail_len = fsize < 65557 ? (size_t)fsize : 65557;
    tail_off = fsize - (off_t)tail_len;
    tail = pmalloc(e, tail_len);
    st->ztail = tail; /* Freed by pth_free_temps, also on failure. */
    read_at(e, fp, tail_off, tail, tail_len, path);

    eocd = -1;
    for (i = (long)tail_len - 22; i >= 0; i--) {
        if (rd32(tail + i) == 0x06054b50) {
            eocd = i;
            break;
        }
    }
    if (eocd < 0)
        PTH_FAIL(e, HSCL_E_FORMAT,
                 "<%s> is not a zip archive (PyTorch >= 1.6 "
                 "checkpoint format expected)",
                 path);

    nent = rd16(tail + eocd + 10);
    cd_size = rd32(tail + eocd + 12);
    cd_off = rd32(tail + eocd + 16);

    if (nent == 0xFFFF || cd_size == 0xFFFFFFFF || cd_off == 0xFFFFFFFF) {
        /* Zip64: the locator sits right before the classic record. */
        unsigned char loc[20], rec[56];

        if (eocd < 20 || rd32(tail + eocd - 20) != 0x07064b50)
            PTH_FAIL(e, HSCL_E_FORMAT, "Corrupt zip64 directory in <%s>", path);
        memcpy(loc, tail + eocd - 20, 20);
        read_at(e, fp, (off_t)rd64(loc + 8), rec, sizeof(rec), path);
        if (rd32(rec) != 0x06064b50)
            PTH_FAIL(e, HSCL_E_FORMAT, "Corrupt zip64 end record in <%s>",
                     path);
        nent = rd64(rec + 32);
        cd_size = rd64(rec + 40);
        cd_off = rd64(rec + 48);
    }
    free(tail);
    st->ztail = NULL;

    if (nent > 10000000)
        PTH_FAIL(e, HSCL_E_FORMAT, "Implausible entry count %llu in <%s>",
                 (unsigned long long)nent, path);
    cd = pmalloc(e, cd_size);
    st->zcd = cd; /* Freed by pth_free_temps, also on failure. */
    read_at(e, fp, (off_t)cd_off, cd, cd_size, path);

    zd->n = (int)nent;
    zd->e = pmalloc(e, (size_t)(nent ? nent : 1) * sizeof(struct zip_entry));
    p = cd;
    for (i = 0; i < (long)nent; i++) {
        struct zip_entry *ent = &zd->e[i];
        unsigned nlen, elen, clen;
        uint32_t csize, usize, loff;
        const unsigned char *x, *xend;

        if (p + 46 > cd + cd_size || rd32(p) != 0x02014b50)
            PTH_FAIL(e, HSCL_E_FORMAT,
                     "Corrupt zip central directory "
                     "in <%s>",
                     path);
        ent->method = rd16(p + 10);
        csize = rd32(p + 20);
        usize = rd32(p + 24);
        nlen = rd16(p + 28);
        elen = rd16(p + 30);
        clen = rd16(p + 32);
        loff = rd32(p + 42);
        ent->name = pmalloc(e, (size_t)nlen + 1);
        memcpy(ent->name, p + 46, nlen);
        ent->name[nlen] = '\0';
        ent->size = usize;
        ent->local_offset = loff;

        /* Zip64 extra field carries the 64-bit values that overflowed. */
        x = p + 46 + nlen;
        xend = x + elen;
        while (x + 4 <= xend) {
            unsigned id = rd16(x), len = rd16(x + 2);
            const unsigned char *v = x + 4;

            if (id == 0x0001) {
                if (usize == 0xFFFFFFFF) {
                    ent->size = rd64(v);
                    v += 8;
                }
                if (csize == 0xFFFFFFFF)
                    v += 8;
                if (loff == 0xFFFFFFFF)
                    ent->local_offset = rd64(v);
            }
            x += 4 + len;
        }
        p += 46 + nlen + elen + clen;
    }
    st->zcd = NULL; /* Freed already; pth_free_temps skips NULL. */
    free(cd);
}

static const struct zip_entry *zip_find(const struct zip_dir *zd,
                                        const char *name)
{
    int i;

    for (i = 0; i < zd->n; i++)
        if (strcmp(zd->e[i].name, name) == 0)
            return &zd->e[i];
    return NULL;
}

static off_t zip_data_offset(struct pth_err *e, FILE *fp, const char *path,
                             const struct zip_entry *ent)
{
    unsigned char h[30];

    if (ent->method != 0)
        PTH_FAIL(e, HSCL_E_UNSUPPORTED,
                 "Zip entry <%s> in <%s> is compressed; only stored "
                 "entries (as written by torch.save) are supported",
                 ent->name, path);
    read_at(e, fp, (off_t)ent->local_offset, h, sizeof(h), path);
    if (rd32(h) != 0x04034b50)
        PTH_FAIL(e, HSCL_E_FORMAT, "Corrupt local header for <%s> in <%s>",
                 ent->name, path);
    return (off_t)ent->local_offset + 30 + rd16(h + 26) + rd16(h + 28);
}

static struct pv *pv_new(struct pvm *m, enum pv_type t)
{
    struct pv *v = pmalloc(m->e, sizeof(struct pv));

    v->t = t;
    if (m->nall == m->allcap) {
        m->allcap = m->allcap ? 2 * m->allcap : 4096;
        m->all =
            prealloc(m->e, m->all, (size_t)m->allcap * sizeof(struct pv *));
    }
    m->all[m->nall++] = v;
    return v;
}

static void pv_append(struct pvm *m, struct pv *c, struct pv *v)
{
    if (c->n == c->cap) {
        c->cap = c->cap ? 2 * c->cap : 8;
        c->items =
            prealloc(m->e, c->items, (size_t)c->cap * sizeof(struct pv *));
    }
    c->items[c->n++] = v;
}

static void push(struct pvm *m, struct pv *v)
{
    if (m->sp == m->scap) {
        m->scap = m->scap ? 2 * m->scap : 256;
        m->stack =
            prealloc(m->e, m->stack, (size_t)m->scap * sizeof(struct pv *));
    }
    m->stack[m->sp++] = v;
}

static struct pv *pop(struct pvm *m)
{
    if (m->sp <= 0)
        PTH_FAIL(m->e, HSCL_E_FORMAT, "Pickle stack underflow in checkpoint");
    return m->stack[--m->sp];
}

static struct pv *top(struct pvm *m)
{
    if (m->sp <= 0)
        PTH_FAIL(m->e, HSCL_E_FORMAT, "Pickle stack underflow in checkpoint");
    return m->stack[m->sp - 1];
}

/* Return the stack index of the topmost mark and discard the mark. */
static int pop_mark(struct pvm *m)
{
    int k;

    for (k = m->sp - 1; k >= 0; k--)
        if (m->stack[k]->t == PV_MARK)
            return k;
    PTH_FAIL(m->e, HSCL_E_FORMAT, "Pickle mark not found in checkpoint");
    return -1;
}

static const unsigned char *take(struct pvm *m, size_t n)
{
    const unsigned char *q = m->p;

    if ((size_t)(m->end - m->p) < n)
        PTH_FAIL(m->e, HSCL_E_FORMAT, "Truncated pickle in checkpoint");
    m->p += n;
    return q;
}

static char *take_line(struct pvm *m)
{
    const unsigned char *q = m->p;
    char *s;
    size_t n;

    while (m->p < m->end && *m->p != '\n')
        m->p++;
    if (m->p >= m->end)
        PTH_FAIL(m->e, HSCL_E_FORMAT, "Truncated pickle in checkpoint");
    n = (size_t)(m->p - q);
    s = pmalloc(m->e, n + 1);
    memcpy(s, q, n);
    s[n] = '\0';
    m->p++;
    return s;
}

static void memo_put(struct pvm *m, long idx, struct pv *v)
{
    if (idx < 0)
        PTH_FAIL(m->e, HSCL_E_FORMAT, "Invalid pickle memo index");
    if (idx >= m->mcap) {
        long ncap = m->mcap ? m->mcap : 1024;

        while (ncap <= idx)
            ncap *= 2;
        m->memo = prealloc(m->e, m->memo, (size_t)ncap * sizeof(struct pv *));
        memset(m->memo + m->mcap, 0,
               (size_t)(ncap - m->mcap) * sizeof(struct pv *));
        m->mcap = ncap;
    }
    m->memo[idx] = v;
}

static struct pv *memo_get(struct pvm *m, long idx)
{
    if (idx < 0 || idx >= m->mcap || !m->memo[idx])
        PTH_FAIL(m->e, HSCL_E_FORMAT, "Invalid pickle memo reference %ld", idx);
    return m->memo[idx];
}

static struct pv *make_str(struct pvm *m, const unsigned char *s, size_t n)
{
    struct pv *v = pv_new(m, PV_STR);

    v->s = pmalloc(m->e, n + 1);
    memcpy(v->s, s, n);
    v->s[n] = '\0';
    return v;
}

static struct pv *make_tuple_from(struct pvm *m, int from)
{
    struct pv *v = pv_new(m, PV_TUPLE);
    int k;

    for (k = from; k < m->sp; k++)
        pv_append(m, v, m->stack[k]);
    m->sp = from;
    return v;
}

static long pv_int(struct pvm *m, const struct pv *v)
{
    if (v->t == PV_INT || v->t == PV_BOOL)
        return v->i;
    PTH_FAIL(m->e, HSCL_E_FORMAT, "Integer expected in checkpoint pickle");
    return 0;
}

static int is_global(const struct pv *v, const char *mod, const char *name)
{
    return v->t == PV_GLOBAL && strcmp(v->s, mod) == 0 &&
           strcmp(v->s2, name) == 0;
}

static struct pv *reduce(struct pvm *m, struct pv *fn, struct pv *args)
{
    struct pv *v;
    int d;

    if (args->t != PV_TUPLE)
        PTH_FAIL(m->e, HSCL_E_FORMAT, "Pickle REDUCE without argument tuple");

    if (is_global(fn, "torch._utils", "_rebuild_tensor_v2") ||
        is_global(fn, "torch._utils", "_rebuild_tensor")) {
        struct pv *size, *stride;

        if (args->n < 4 || args->items[0]->t != PV_STORAGE ||
            args->items[2]->t != PV_TUPLE || args->items[3]->t != PV_TUPLE)
            PTH_FAIL(m->e, HSCL_E_FORMAT,
                     "Unexpected tensor rebuild arguments");
        size = args->items[2];
        stride = args->items[3];
        if (size->n > PTH_MAX_DIMS || size->n != stride->n)
            PTH_FAIL(m->e, HSCL_E_UNSUPPORTED, "Unsupported tensor rank %d",
                     size->n);
        v = pv_new(m, PV_TENSOR);
        v->storage = args->items[0];
        v->i = pv_int(m, args->items[1]);
        v->ndim = size->n;
        for (d = 0; d < size->n; d++) {
            v->shape[d] = pv_int(m, size->items[d]);
            v->stride[d] = pv_int(m, stride->items[d]);
        }
        return v;
    }
    if (is_global(fn, "torch._utils", "_rebuild_parameter") ||
        is_global(fn, "torch._utils", "_rebuild_parameter_with_state")) {
        if (args->n < 1 || args->items[0]->t != PV_TENSOR)
            PTH_FAIL(m->e, HSCL_E_FORMAT,
                     "Unexpected parameter rebuild arguments");
        return args->items[0];
    }
    if (is_global(fn, "collections", "OrderedDict"))
        return pv_new(m, PV_DICT);

    return pv_new(m, PV_OBJ);
}

static struct pv *persistent_load(struct pvm *m, struct pv *pid)
{
    struct pv *v, *type;
    const char *tn;

    if (pid->t != PV_TUPLE || pid->n < 5 || pid->items[0]->t != PV_STR ||
        strcmp(pid->items[0]->s, "storage") != 0 ||
        pid->items[1]->t != PV_GLOBAL || pid->items[2]->t != PV_STR)
        PTH_FAIL(m->e, HSCL_E_FORMAT,
                 "Unsupported persistent id in checkpoint");

    type = pid->items[1];
    tn = type->s2;
    v = pv_new(m, PV_STORAGE);
    if (strcmp(tn, "FloatStorage") == 0)
        v->dtype = PTH_F32;
    else if (strcmp(tn, "HalfStorage") == 0)
        v->dtype = PTH_F16;
    else if (strcmp(tn, "BFloat16Storage") == 0)
        v->dtype = PTH_BF16;
    else if (strcmp(tn, "ComplexFloatStorage") == 0)
        v->dtype = PTH_C64;
    else
        PTH_FAIL(m->e, HSCL_E_UNSUPPORTED,
                 "Unsupported tensor storage type <%s.%s> in checkpoint "
                 "(float32, float16, bfloat16 and complex64 are "
                 "supported)",
                 type->s, tn);
    v->s = pid->items[2]->s; /* Aliased, not owned. */
    return v;
}

static struct pv *run_pickle(struct pvm *m)
{
    for (;;) {
        unsigned char op = *take(m, 1);
        struct pv *v, *a, *b;
        int k;

        switch (op) {
        case 0x80: /* PROTO */
            take(m, 1);
            break;
        case 0x95: /* FRAME */
            take(m, 8);
            break;
        case '.': /* STOP */
            return pop(m);
        case '(': /* MARK */
            push(m, pv_new(m, PV_MARK));
            break;
        case '}': /* EMPTY_DICT */
            push(m, pv_new(m, PV_DICT));
            break;
        case ']': /* EMPTY_LIST */
            push(m, pv_new(m, PV_LIST));
            break;
        case ')': /* EMPTY_TUPLE */
            push(m, pv_new(m, PV_TUPLE));
            break;
        case 'N': /* NONE */
            push(m, pv_new(m, PV_NONE));
            break;
        case 0x88: /* NEWTRUE */
        case 0x89: /* NEWFALSE */
            v = pv_new(m, PV_BOOL);
            v->i = op == 0x88;
            push(m, v);
            break;
        case 'J': /* BININT */
            v = pv_new(m, PV_INT);
            v->i = (int32_t)rd32(take(m, 4));
            push(m, v);
            break;
        case 'K': /* BININT1 */
            v = pv_new(m, PV_INT);
            v->i = *take(m, 1);
            push(m, v);
            break;
        case 'M': /* BININT2 */
            v = pv_new(m, PV_INT);
            v->i = rd16(take(m, 2));
            push(m, v);
            break;
        case 0x8a: { /* LONG1 */
            int n = *take(m, 1);
            const unsigned char *q = take(m, n);
            uint64_t u = 0;

            if (n > 8)
                PTH_FAIL(m->e, HSCL_E_FORMAT,
                         "Integer too large in checkpoint pickle");
            for (k = n - 1; k >= 0; k--)
                u = (u << 8) | q[k];
            if (n > 0 && n < 8 && (q[n - 1] & 0x80))
                u |= ~(uint64_t)0 << (8 * n);
            v = pv_new(m, PV_INT);
            v->i = (long)u;
            push(m, v);
            break;
        }
        case 'G': { /* BINFLOAT, big endian */
            const unsigned char *q = take(m, 8);
            uint64_t u = 0;
            double d;

            for (k = 0; k < 8; k++)
                u = (u << 8) | q[k];
            memcpy(&d, &u, 8);
            v = pv_new(m, PV_FLOAT);
            v->f = d;
            push(m, v);
            break;
        }
        case 'X': { /* BINUNICODE */
            uint32_t n = rd32(take(m, 4));

            push(m, make_str(m, take(m, n), n));
            break;
        }
        case 0x8c: { /* SHORT_BINUNICODE */
            unsigned n = *take(m, 1);

            push(m, make_str(m, take(m, n), n));
            break;
        }
        case 0x8d: { /* BINUNICODE8 */
            uint64_t n = rd64(take(m, 8));

            push(m, make_str(m, take(m, n), n));
            break;
        }
        case 'T': { /* BINSTRING */
            uint32_t n = rd32(take(m, 4));

            push(m, make_str(m, take(m, n), n));
            break;
        }
        case 'U': { /* SHORT_BINSTRING */
            unsigned n = *take(m, 1);

            push(m, make_str(m, take(m, n), n));
            break;
        }
        case 'c': /* GLOBAL */
            v = pv_new(m, PV_GLOBAL);
            v->s = take_line(m);
            v->s2 = take_line(m);
            push(m, v);
            break;
        case 0x93: /* STACK_GLOBAL */
            b = pop(m);
            a = pop(m);
            if (a->t != PV_STR || b->t != PV_STR)
                PTH_FAIL(m->e, HSCL_E_FORMAT,
                         "Invalid STACK_GLOBAL in checkpoint");
            v = pv_new(m, PV_GLOBAL);
            v->s = pstore(m->e, a->s);
            v->s2 = pstore(m->e, b->s);
            push(m, v);
            break;
        case 'q': /* BINPUT */
            memo_put(m, *take(m, 1), top(m));
            break;
        case 'r': /* LONG_BINPUT */
            memo_put(m, (long)rd32(take(m, 4)), top(m));
            break;
        case 0x94: /* MEMOIZE */
        {
            long idx = 0;

            while (idx < m->mcap && m->memo[idx])
                idx++;
            memo_put(m, idx, top(m));
            break;
        }
        case 'h': /* BINGET */
            push(m, memo_get(m, *take(m, 1)));
            break;
        case 'j': /* LONG_BINGET */
            push(m, memo_get(m, (long)rd32(take(m, 4))));
            break;
        case 't': /* TUPLE */
            k = pop_mark(m);
            v = make_tuple_from(m, k + 1);
            m->sp = k;
            push(m, v);
            break;
        case 0x85: /* TUPLE1 */
        case 0x86: /* TUPLE2 */
        case 0x87: /* TUPLE3 */
            k = m->sp - (op - 0x84);
            if (k < 0)
                PTH_FAIL(m->e, HSCL_E_FORMAT,
                         "Pickle stack underflow in checkpoint");
            push(m, make_tuple_from(m, k));
            break;
        case 'Q': /* BINPERSID */
            push(m, persistent_load(m, pop(m)));
            break;
        case 'R': /* REDUCE */
            a = pop(m);
            b = pop(m);
            push(m, reduce(m, b, a));
            break;
        case 0x81: /* NEWOBJ */
            pop(m);
            pop(m);
            push(m, pv_new(m, PV_OBJ));
            break;
        case 'b': /* BUILD: state is irrelevant for a state_dict. */
            pop(m);
            break;
        case 's': /* SETITEM */
            b = pop(m);
            a = pop(m);
            v = top(m);
            if (v->t == PV_DICT) {
                pv_append(m, v, a);
                pv_append(m, v, b);
            }
            break;
        case 'u': /* SETITEMS */
            k = pop_mark(m);
            if (k < 1 || ((m->sp - k - 1) % 2) != 0)
                PTH_FAIL(m->e, HSCL_E_FORMAT,
                         "Invalid SETITEMS in checkpoint pickle");
            v = m->stack[k - 1];
            if (v->t == PV_DICT) {
                int j;

                for (j = k + 1; j < m->sp; j++)
                    pv_append(m, v, m->stack[j]);
            }
            m->sp = k;
            break;
        case 'a': /* APPEND */
            a = pop(m);
            v = top(m);
            if (v->t == PV_LIST)
                pv_append(m, v, a);
            break;
        case 'e': /* APPENDS */
            k = pop_mark(m);
            if (k < 1)
                PTH_FAIL(m->e, HSCL_E_FORMAT,
                         "Invalid APPENDS in checkpoint pickle");
            v = m->stack[k - 1];
            if (v->t == PV_LIST) {
                int j;

                for (j = k + 1; j < m->sp; j++)
                    pv_append(m, v, m->stack[j]);
            }
            m->sp = k;
            break;
        default:
            PTH_FAIL(m->e, HSCL_E_FORMAT,
                     "Unsupported pickle opcode 0x%02x in checkpoint", op);
        }
    }
}

static int dict_has_tensors(const struct pv *d)
{
    int k;

    for (k = 1; k < d->n; k += 2)
        if (d->items[k]->t == PV_TENSOR)
            return 1;
    return 0;
}

/* Accept a bare state_dict, or a wrapper dict holding one under
 * "state_dict", "model" (the base checkpoints) or "net" (the denoising
 * checkpoints). The root key is returned so callers can prefix names
 * the way the reference tooling does. */
static const struct pv *find_state_dict(const struct pv *root,
                                        const char **out_key)
{
    static const char *keys[] = {"state_dict", "model", "net"};
    size_t c;
    int k;

    *out_key = "";
    if (root->t != PV_DICT)
        return NULL;
    if (dict_has_tensors(root))
        return root;
    for (c = 0; c < sizeof(keys) / sizeof(keys[0]); c++) {
        for (k = 0; k + 1 < root->n; k += 2) {
            const struct pv *key = root->items[k], *val = root->items[k + 1];

            if (key->t == PV_STR && val->t == PV_DICT &&
                strcmp(key->s, keys[c]) == 0 && dict_has_tensors(val)) {
                *out_key = keys[c];
                return val;
            }
        }
    }
    return NULL;
}

static size_t dtype_size(enum pth_dtype d)
{
    return d == PTH_C64 ? 8 : d == PTH_F32 ? 4 : 2;
}

static void pth_free_temps(struct pth_state *st)
{
    struct pvm *m = &st->m;
    long i;

    for (i = 0; i < m->nall; i++) {
        struct pv *v = m->all[i];

        /* PV_STORAGE keys alias PV_STR payloads and are not freed. */
        if (v->t == PV_STR || v->t == PV_GLOBAL)
            free(v->s);
        if (v->t == PV_GLOBAL)
            free(v->s2);
        free(v->items);
        free(v);
    }
    free(m->all);
    free(m->stack);
    free(m->memo);
    free(st->ztail);
    free(st->zcd);
    free(st->buf);
    free(st->prefix);
    free(st->name);
    for (i = 0; i < st->zd.n; i++)
        free(st->zd.e[i].name);
    free(st->zd.e);
}

static void pth_state_free(struct pth_state *st)
{
    struct pth_file *pf = st->pf;
    int i;

    pth_free_temps(st);
    if (pf) {
        if (pf->fp)
            fclose(pf->fp);
        for (i = 0; i < pf->ntensors; i++)
            free(pf->tensors[i].name);
        free(pf->tensors);
        free(pf->path);
        free(pf->root);
        free(pf);
    }
    free(st);
}

int pth_open(struct pth_file **out, const char *path)
{
    struct pth_err err;
    struct pth_state *st;
    const struct zip_entry *pkl = NULL;
    const struct pv *sd;
    const char *root_key;
    unsigned char *buf;
    size_t plen;
    int i, k, nt;

    *out = NULL;
    st = calloc(1, sizeof(*st));
    if (!st) {
        hscl_set_error(HSCL_E_MEM, "Out of memory");
        return HSCL_E_MEM;
    }
    if (setjmp(err.jmp) == 0) {
        st->pf = pmalloc(&err, sizeof(struct pth_file));
        st->pf->path = pstore(&err, path);
        st->pf->fp = fopen(path, "rb");
        if (!st->pf->fp)
            PTH_FAIL(&err, HSCL_E_IO, "Unable to open checkpoint <%s>: %s",
                     path, strerror(errno));

        zip_read_dir(&err, st->pf->fp, path, &st->zd, st);

        /* The archive root folder is named after the saved file, so
         * locate data.pkl by suffix and derive the prefix from it. */
        for (i = 0; i < st->zd.n; i++) {
            size_t n = strlen(st->zd.e[i].name);

            if (n >= 8 && strcmp(st->zd.e[i].name + n - 8, "data.pkl") == 0 &&
                (n == 8 || st->zd.e[i].name[n - 9] == '/')) {
                pkl = &st->zd.e[i];
                break;
            }
        }
        if (!pkl)
            PTH_FAIL(&err, HSCL_E_FORMAT,
                     "No data.pkl in <%s>: not a PyTorch checkpoint", path);
        if (pkl->method != 0)
            PTH_FAIL(&err, HSCL_E_UNSUPPORTED,
                     "Checkpoint entry %s is compressed (method %d); "
                     "torch checkpoints are stored uncompressed",
                     pkl->name, pkl->method);
        plen = strlen(pkl->name) - 8;
        st->prefix = pmalloc(&err, plen + 1);
        memcpy(st->prefix, pkl->name, plen);
        st->prefix[plen] = '\0';

        buf = pmalloc(&err, pkl->size + 1);
        st->buf = buf;
        read_at(&err, st->pf->fp, zip_data_offset(&err, st->pf->fp, path, pkl),
                buf, pkl->size, path);
        buf[pkl->size] = '\0';

        memset(&st->m, 0, sizeof(st->m));
        st->m.e = &err;
        st->m.p = buf;
        st->m.end = buf + pkl->size;
        sd = find_state_dict(run_pickle(&st->m), &root_key);
        if (!sd)
            PTH_FAIL(&err, HSCL_E_FORMAT,
                     "No state_dict of tensors found in <%s>", path);
        st->pf->root = pstore(&err, root_key);

        nt = 0;
        for (k = 1; k < sd->n; k += 2)
            if (sd->items[k]->t == PV_TENSOR && sd->items[k - 1]->t == PV_STR)
                nt++;
        st->pf->tensors =
            pmalloc(&err, (size_t)(nt ? nt : 1) * sizeof(struct pth_tensor));

        st->name = pmalloc(&err, plen + 256);
        for (k = 1; k < sd->n; k += 2) {
            const struct pv *key = sd->items[k - 1], *tv = sd->items[k];
            struct pth_tensor *t;
            const struct zip_entry *ze;
            long last;
            int d;
            int w;

            if (tv->t != PV_TENSOR || key->t != PV_STR)
                continue;
            t = &st->pf->tensors[st->pf->ntensors++];
            t->name = pstore(&err, key->s);
            t->ndim = tv->ndim;
            t->storage_offset = tv->i;
            t->dtype = tv->storage->dtype;
            for (d = 0; d < tv->ndim; d++) {
                t->shape[d] = tv->shape[d];
                t->stride[d] = tv->stride[d];
            }

            w = snprintf(st->name, plen + 256, "%sdata/%s", st->prefix,
                         tv->storage->s);
            if (w < 0 || (size_t)w >= plen + 256)
                PTH_FAIL(&err, HSCL_E_INTERNAL, "Storage name too long in <%s>",
                         path);
            ze = zip_find(&st->zd, st->name);
            if (!ze)
                PTH_FAIL(&err, HSCL_E_NOTFOUND,
                         "Storage <%s> of tensor <%s> missing in <%s>",
                         st->name, t->name, path);
            t->data_offset = zip_data_offset(&err, st->pf->fp, path, ze);
            t->storage_bytes = ze->size;

            /* Validate that every strided element lies inside the
             * storage. */
            last = t->storage_offset;
            for (d = 0; d < t->ndim; d++) {
                if (t->shape[d] <= 0)
                    PTH_FAIL(&err, HSCL_E_FORMAT,
                             "Empty tensor <%s> in "
                             "checkpoint",
                             t->name);
                last += (t->shape[d] - 1) * t->stride[d];
            }
            if (t->storage_offset < 0 ||
                (size_t)(last + 1) * dtype_size(t->dtype) > t->storage_bytes)
                PTH_FAIL(&err, HSCL_E_FORMAT,
                         "Tensor <%s> exceeds its storage in <%s>", t->name,
                         path);
        }
        st->ok = 1;
    }
    if (st->ok) {
        struct pth_file *pf = st->pf;

        pth_free_temps(st);
        free(st);
        *out = pf;
        return HSCL_OK;
    }
    pth_state_free(st);
    {
        int code = hscl_errcode();

        return code ? code : HSCL_E_INTERNAL;
    }
}

const struct pth_tensor *pth_find(const struct pth_file *pf, const char *name)
{
    int i;

    for (i = 0; i < pf->ntensors; i++)
        if (strcmp(pf->tensors[i].name, name) == 0)
            return &pf->tensors[i];
    return NULL;
}

const struct pth_tensor *pth_require(const struct pth_file *pf,
                                     const char *name, int ndim,
                                     const long *shape)
{
    const struct pth_tensor *t = pth_find(pf, name);
    int d;

    if (!t) {
        hscl_set_error(HSCL_E_NOTFOUND,
                       "Tensor <%s> not found in "
                       "checkpoint <%s>",
                       name, pf->path);
        return NULL;
    }
    if (t->ndim != ndim) {
        hscl_set_error(HSCL_E_RANGE, "Tensor <%s> has rank %d, expected %d",
                       name, t->ndim, ndim);
        return NULL;
    }
    for (d = 0; d < ndim; d++)
        if (shape && shape[d] >= 0 && t->shape[d] != shape[d]) {
            hscl_set_error(HSCL_E_RANGE,
                           "Tensor <%s> has size %ld along axis %d, "
                           "expected %ld",
                           name, t->shape[d], d, shape[d]);
            return NULL;
        }
    return t;
}

long pth_numel(const struct pth_tensor *t)
{
    long n = 1;
    int d;

    for (d = 0; d < t->ndim; d++)
        n *= t->shape[d];
    return n;
}

double pth_bytes(const struct pth_file *pf, const char *prefix)
{
    size_t len = strlen(prefix);
    double sum = 0;
    int i;

    for (i = 0; i < pf->ntensors; i++)
        if (strncmp(pf->tensors[i].name, prefix, len) == 0)
            sum += (double)pth_numel(&pf->tensors[i]) *
                   dtype_size(pf->tensors[i].dtype);
    return sum;
}

static float half_to_float(uint16_t h)
{
    uint32_t sign = (uint32_t)(h & 0x8000) << 16;
    uint32_t exp = (h >> 10) & 0x1f, man = h & 0x3ff, u;
    float f;

    if (exp == 0) {
        if (man == 0)
            u = sign;
        else {
            /* Subnormal: renormalize into a float32 normal. */
            exp = 127 - 15 + 1;
            while (!(man & 0x400)) {
                man <<= 1;
                exp--;
            }
            u = sign | (exp << 23) | ((man & 0x3ff) << 13);
        }
    }
    else if (exp == 31)
        u = sign | 0x7f800000 | (man << 13);
    else
        u = sign | ((exp + 127 - 15) << 23) | (man << 13);
    memcpy(&f, &u, 4);
    return f;
}

static float elem_to_float(const unsigned char *p, enum pth_dtype d)
{
    float f;
    uint32_t u;

    switch (d) {
    case PTH_F32:
        memcpy(&f, p, 4);
        return f;
    case PTH_F16:
        return half_to_float(rd16(p));
    default: /* PTH_BF16 */
        u = (uint32_t)rd16(p) << 16;
        memcpy(&f, &u, 4);
        return f;
    }
}

int pth_read_f32(const struct pth_file *pf, const struct pth_tensor *t,
                 float **out)
{
    long n = pth_numel(t), expect = 1, i;
    size_t es = dtype_size(t->dtype);
    int d, contiguous = 1, rc = HSCL_OK;
    float *o;
    unsigned char *raw;

    *out = NULL;
    if (t->dtype == PTH_C64) {
        hscl_set_error(HSCL_E_UNSUPPORTED,
                       "Tensor <%s> is complex, a real tensor is expected",
                       t->name);
        return HSCL_E_UNSUPPORTED;
    }
    o = malloc((size_t)n * sizeof(float) + 1);
    if (!o) {
        hscl_set_error(HSCL_E_MEM, "Out of memory");
        return HSCL_E_MEM;
    }
    for (d = t->ndim - 1; d >= 0; d--) {
        if (t->shape[d] != 1 && t->stride[d] != expect)
            contiguous = 0;
        expect *= t->shape[d];
    }

    if (contiguous) {
        raw = t->dtype == PTH_F32 ? (unsigned char *)o
                                  : malloc((size_t)n * es + 1);
        if (!raw) {
            free(o);
            hscl_set_error(HSCL_E_MEM, "Out of memory");
            return HSCL_E_MEM;
        }
        rc = rd_at(pf->fp, t->data_offset + (off_t)t->storage_offset * es, raw,
                   (size_t)n * es, pf->path);
        if (rc != HSCL_OK) {
            free(raw);
            free(o);
            return rc;
        }
        if (t->dtype != PTH_F32) {
            for (i = 0; i < n; i++)
                o[i] = elem_to_float(raw + (size_t)i * es, t->dtype);
            free(raw);
        }
        *out = o;
        return HSCL_OK;
    }

    /* Strided view: read the whole storage and gather in C order. */
    raw = malloc(t->storage_bytes + 1);
    if (!raw) {
        free(o);
        hscl_set_error(HSCL_E_MEM, "Out of memory");
        return HSCL_E_MEM;
    }
    rc = rd_at(pf->fp, t->data_offset, raw, t->storage_bytes, pf->path);
    if (rc != HSCL_OK) {
        free(raw);
        free(o);
        return rc;
    }
    {
        long idx[PTH_MAX_DIMS] = {0};

        for (i = 0; i < n; i++) {
            long off = t->storage_offset;

            for (d = 0; d < t->ndim; d++)
                off += idx[d] * t->stride[d];
            o[i] = elem_to_float(raw + (size_t)off * es, t->dtype);
            for (d = t->ndim - 1; d >= 0; d--) {
                if (++idx[d] < t->shape[d])
                    break;
                idx[d] = 0;
            }
        }
    }
    free(raw);
    *out = o;
    return HSCL_OK;
}

void pth_close(struct pth_file *pf)
{
    int i;

    if (!pf)
        return;
    if (pf->fp)
        fclose(pf->fp);
    for (i = 0; i < pf->ntensors; i++)
        free(pf->tensors[i].name);
    free(pf->tensors);
    free(pf->path);
    free(pf->root);
    memset(pf, 0, sizeof(*pf));
    free(pf);
}
