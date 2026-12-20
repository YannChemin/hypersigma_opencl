/****************************************************************************
 *
 * MODULE:       hscl
 * AUTHOR(S):    Yann Chemin <dr.yann.chemin gmail.com>
 * PURPOSE:      First-run weight fetch (P1.4); the contract is in
 *               download.h. Resumable (HTTP Range on a .part file),
 *               locked against concurrent runs, size- and sha256-
 *               checked against the pinned LFS oids, with a
 *               MetaMonitor progress slot. SHA-256 is implemented
 *               here (FIPS 180-4) to avoid a crypto dependency.
 *
 * SPDX-License-Identifier: Unlicense
 *
 *****************************************************************************/

#define _POSIX_C_SOURCE 200809L
#define _DEFAULT_SOURCE

#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>

#include <curl/curl.h>

#include "download.h"
#include "err.h"
#include "hscl.h"
#include "prog.h"

const struct hscl_artifact hscl_artifacts[] = {
    {"spat-vit-base-ultra-checkpoint-1599.pth",
     "spat-vit-base-ultra-checkpoint-1599.pth", 1436444759,
     "df6584e8124a9916687a21193bad0516439c97ed712ba7a854e1843d3d5fabc7"},
    {"spec-vit-base-ultra-checkpoint-1599.pth",
     "spec-vit-base-ultra-checkpoint-1599.pth", 1391770843,
     "662845ed9669c9fc8f39b18b19a10dff61792a9c8700b6bfea439815f7c86d6f"},
    {"hypersigma_gaussian_noise_model.pth",
     "Denoising_models/hypersigma_gaussian_noise_model.pth", 2266408098,
     "dc101cfe7d462d721eb46395b1621d82103cf4e72166d8591b5619cb2d10e806"},
    {"hypersigma_complex_noise_model.pth",
     "Denoising_models/hypersigma_complex_noise_model.pth", 2266408098,
     "8b1162aae6811af67d287b9271e74154db5448c5e2fd6df953dae5d7807bbe7e"},
};
const int hscl_nartifacts =
    (int)(sizeof(hscl_artifacts) / sizeof(hscl_artifacts[0]));

const struct hscl_artifact *hscl_artifact_find(const char *file)
{
    int i;

    for (i = 0; i < hscl_nartifacts; i++) {
        if (strcmp(hscl_artifacts[i].file, file) == 0)
            return &hscl_artifacts[i];
    }
    return NULL;
}

/* ------------------------------------------------------------------ */
/* SHA-256 (FIPS 180-4), streaming.                                    */

struct sha256 {
    uint32_t h[8];
    uint64_t len; /* Bytes fed so far. */
    unsigned char buf[64];
    size_t buflen;
};

static const uint32_t sha_k[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1,
    0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3,
    0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786,
    0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147,
    0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
    0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
    0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a,
    0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
    0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};

#define ROR32(x, n) (((x) >> (n)) | ((x) << (32 - (n))))

static void sha_block(struct sha256 *c, const unsigned char *p)
{
    uint32_t w[64], a, b, cc, d, e, f, g, h;
    int i;

    for (i = 0; i < 16; i++)
        w[i] = ((uint32_t)p[4 * i] << 24) | ((uint32_t)p[4 * i + 1] << 16) |
               ((uint32_t)p[4 * i + 2] << 8) | (uint32_t)p[4 * i + 3];
    for (i = 16; i < 64; i++) {
        uint32_t s0 =
            ROR32(w[i - 15], 7) ^ ROR32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 =
            ROR32(w[i - 2], 17) ^ ROR32(w[i - 2], 19) ^ (w[i - 2] >> 10);

        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    a = c->h[0];
    b = c->h[1];
    cc = c->h[2];
    d = c->h[3];
    e = c->h[4];
    f = c->h[5];
    g = c->h[6];
    h = c->h[7];
    for (i = 0; i < 64; i++) {
        uint32_t s1 = ROR32(e, 6) ^ ROR32(e, 11) ^ ROR32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + s1 + ch + sha_k[i] + w[i];
        uint32_t s0 = ROR32(a, 2) ^ ROR32(a, 13) ^ ROR32(a, 22);
        uint32_t maj = (a & b) ^ (a & cc) ^ (b & cc);
        uint32_t t2 = s0 + maj;

        h = g;
        g = f;
        f = e;
        e = d + t1;
        d = cc;
        cc = b;
        b = a;
        a = t1 + t2;
    }
    c->h[0] += a;
    c->h[1] += b;
    c->h[2] += cc;
    c->h[3] += d;
    c->h[4] += e;
    c->h[5] += f;
    c->h[6] += g;
    c->h[7] += h;
}

static void sha_init(struct sha256 *c)
{
    static const uint32_t h0[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372,
                                   0xa54ff53a, 0x510e527f, 0x9b05688c,
                                   0x1f83d9ab, 0x5be0cd19};
    int i;

    for (i = 0; i < 8; i++)
        c->h[i] = h0[i];
    c->len = 0;
    c->buflen = 0;
}

static void sha_update(struct sha256 *c, const void *data, size_t n)
{
    const unsigned char *p = (const unsigned char *)data;

    c->len += n;
    if (c->buflen) {
        size_t take = 64 - c->buflen < n ? 64 - c->buflen : n;

        memcpy(c->buf + c->buflen, p, take);
        c->buflen += take;
        p += take;
        n -= take;
        if (c->buflen == 64) {
            sha_block(c, c->buf);
            c->buflen = 0;
        }
    }
    while (n >= 64) {
        sha_block(c, p);
        p += 64;
        n -= 64;
    }
    if (n) {
        memcpy(c->buf, p, n);
        c->buflen = n;
    }
}

static void sha_final(struct sha256 *c, unsigned char out[32])
{
    uint64_t bits = c->len * 8;
    unsigned char pad = 0x80;
    unsigned char z[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    int i;

    sha_update(c, &pad, 1);
    while (c->buflen != 56) {
        unsigned char zz = 0;

        sha_update(c, &zz, 1);
    }
    for (i = 7; i >= 0; i--)
        z[i] = (unsigned char)(bits >> (8 * (7 - i)));
    sha_update(c, z, 8);
    for (i = 0; i < 8; i++) {
        out[4 * i] = (unsigned char)(c->h[i] >> 24);
        out[4 * i + 1] = (unsigned char)(c->h[i] >> 16);
        out[4 * i + 2] = (unsigned char)(c->h[i] >> 8);
        out[4 * i + 3] = (unsigned char)c->h[i];
    }
}

/* sha256 of a whole file, lowercase hex; NULL on IO error. */
static char *sha_file(const char *path)
{
    struct sha256 c;
    unsigned char dig[32];
    static char hex[65];
    unsigned char buf[65536];
    FILE *fp = fopen(path, "rb");
    size_t n;
    int i;

    if (!fp)
        return NULL;
    sha_init(&c);
    while ((n = fread(buf, 1, sizeof(buf), fp)) > 0)
        sha_update(&c, buf, n);
    if (ferror(fp)) {
        fclose(fp);
        return NULL;
    }
    fclose(fp);
    sha_final(&c, dig);
    for (i = 0; i < 32; i++)
        sprintf(hex + 2 * i, "%02x", dig[i]);
    return hex;
}

/* ------------------------------------------------------------------ */
/* MetaMonitor slot (best effort: progress must never break a fetch).  */

static void mm_slot(const struct hscl_artifact *a, double percent,
                    const char *detail, const char *state, int mm)
{
    char stem[256], path_stem[300], name[300];
    const char *dot;
    size_t n;

    if (!mm)
        return;
    dot = strrchr(a->file, '.');
    n = dot ? (size_t)(dot - a->file) : strlen(a->file);
    if (n >= sizeof(stem))
        n = sizeof(stem) - 1;
    memcpy(stem, a->file, n);
    stem[n] = 0;
    snprintf(path_stem, sizeof(path_stem), "hscl-download-%s", stem);
    snprintf(name, sizeof(name), "hscl download %s", a->file);
    hscl_mm_slot(path_stem, name, percent, detail, state, mm);
}

/* ------------------------------------------------------------------ */
/* The transfer.                                                       */

struct sink {
    FILE *fp;
    CURL *curl;
    struct sha256 sha;
    long long got;    /* Bytes of this transfer. */
    long long before; /* Bytes already in the .part (hashed prefix). */
    long long total;  /* before + got: whole-file position. */
    const struct hscl_artifact *a;
    int write_failed;
    int mm;                /* MetaMonitor slot on. */
    hscl_progress_fn fn;   /* User callback (NULL: none). */
    void *fn_user;         /* Its first argument. */
    struct timeval last_slot;
};

static void slot_now(struct sink *s)
{
    char detail[64];
    double pct = s->total * 100.0 / (double)s->a->size;

    if (pct > 100.0)
        pct = 100.0;
    snprintf(detail, sizeof(detail), "%.0f/%.0f MB", s->total / 1e6,
             s->a->size / 1e6);
    mm_slot(s->a, pct, detail, "running", s->mm);
    if (s->fn)
        s->fn(s->fn_user, pct / 100.0, s->a->file);
    gettimeofday(&s->last_slot, NULL);
}

static size_t sink_write(void *data, size_t sz, size_t nmemb, void *user)
{
    struct sink *s = (struct sink *)user;
    size_t n = sz * nmemb;
    struct timeval tv;
    long elapsed;

    /* First body chunk: headers are in, so the response code is
     * final. A 200 where a Range was requested means the server
     * ignored it and resent everything: drop the stale prefix and
     * write from the start instead of appending garbage. */
    if (s->got == 0 && s->before > 0) {
        long code = 200;

        curl_easy_getinfo(s->curl, CURLINFO_RESPONSE_CODE, &code);
        if (code == 200) {
            if (ftruncate(fileno(s->fp), 0) != 0 ||
                fseek(s->fp, 0, SEEK_SET) != 0) {
                s->write_failed = 1;
                return 0;
            }
            sha_init(&s->sha);
            s->before = 0;
            s->total = 0;
        }
    }
    gettimeofday(&tv, NULL);
    elapsed = (tv.tv_sec - s->last_slot.tv_sec) * 1000 +
              (tv.tv_usec - s->last_slot.tv_usec) / 1000;
    if (elapsed >= 1000 || s->got == 0)
        slot_now(s);

    if (n && fwrite(data, 1, n, s->fp) != n) {
        s->write_failed = 1;
        return 0; /* Abort the transfer. */
    }
    sha_update(&s->sha, data, n);
    s->got += (long long)n;
    s->total += (long long)n;
    return n;
}

/* mkdir -p of dirname(path). */
static int make_parent(const char *path)
{
    char buf[4096];
    char *p, *slash;
    size_t n;

    if (strlen(path) >= sizeof(buf)) {
        hscl_set_error(HSCL_E_RANGE, "Path too long: <%s>", path);
        return HSCL_E_RANGE;
    }
    strcpy(buf, path);
    n = strlen(buf);
    while (n > 0 && buf[n - 1] != '/')
        buf[--n] = 0;
    for (p = buf + 1; (slash = strchr(p, '/')) != NULL;) {
        *slash = 0;
        if (mkdir(buf, 0777) != 0 && errno != EEXIST) {
            hscl_set_error(HSCL_E_IO, "Cannot create <%s>: %s", buf,
                           strerror(errno));
            return HSCL_E_IO;
        }
        p = slash + 1;
    }
    return HSCL_OK;
}

static int fetch_stream(const struct hscl_artifact *a, const char *part,
                        const char *final, const struct hscl_sink *sink)
{
    const char *base = getenv("HSCL_FETCH_BASE");
    char url[4096];
    struct sink s;
    CURL *curl;
    CURLcode rc;
    long code = 0;
    struct stat st;
    int fd;
    int mm = sink ? sink->mm : 0;
    FILE *fp;

    if (!base)
        base = HSCL_FETCH_BASE_DEFAULT;
    snprintf(url, sizeof(url), "%s/%s", base, a->remote);

    fd = open(part, O_RDWR | O_CREAT | O_CLOEXEC, 0644);
    if (fd < 0) {
        hscl_set_error(HSCL_E_IO, "Cannot create <%s>: %s", part,
                       strerror(errno));
        return HSCL_E_IO;
    }
    if (flock(fd, LOCK_EX | LOCK_NB) != 0) {
        close(fd);
        hscl_set_error(HSCL_E_IO,
                       "Another hscl download is in progress on <%s>", part);
        return HSCL_E_IO;
    }
    if (fstat(fd, &st) != 0) {
        close(fd);
        hscl_set_error(HSCL_E_IO, "Cannot stat <%s>: %s", part,
                       strerror(errno));
        return HSCL_E_IO;
    }
    fp = fdopen(fd, "rb+");
    if (!fp) {
        close(fd);
        hscl_set_error(HSCL_E_IO, "Cannot open <%s>: %s", part,
                       strerror(errno));
        return HSCL_E_IO;
    }

    memset(&s, 0, sizeof(s));
    s.fp = fp;
    s.a = a;
    s.mm = mm;
    s.fn = sink ? sink->fn : NULL;
    s.fn_user = sink ? sink->user : NULL;
    sha_init(&s.sha);
    s.before = st.st_size;
    /* A .part larger than the pinned file cannot be a valid prefix. */
    if (s.before > a->size)
        s.before = 0;
    if (fseek(fp, s.before, SEEK_SET) != 0) {
        fclose(fp);
        hscl_set_error(HSCL_E_IO, "Seek failed in <%s>", part);
        return HSCL_E_IO;
    }
    /* The resumed prefix must be hashed too: read it back. */
    if (s.before > 0) {
        unsigned char buf[65536];
        long long left = s.before;
        size_t n;

        if (fseek(fp, 0, SEEK_SET) != 0) {
            fclose(fp);
            hscl_set_error(HSCL_E_IO, "Seek failed in <%s>", part);
            return HSCL_E_IO;
        }
        while (left > 0 && (n = fread(buf, 1, sizeof(buf), fp)) > 0) {
            sha_update(&s.sha, buf, n);
            left -= (long long)n;
        }
        if (left > 0) {
            fclose(fp);
            hscl_set_error(HSCL_E_IO, "Cannot re-read <%s>", part);
            return HSCL_E_IO;
        }
        if (fseek(fp, s.before, SEEK_SET) != 0) {
            fclose(fp);
            hscl_set_error(HSCL_E_IO, "Seek failed in <%s>", part);
            return HSCL_E_IO;
        }
    }
    s.total = s.before;
    gettimeofday(&s.last_slot, NULL);
    s.last_slot.tv_sec -= 2; /* Force an initial slot write. */
    slot_now(&s);

    curl = curl_easy_init();
    if (!curl) {
        fclose(fp);
        hscl_set_error(HSCL_E_INTERNAL, "curl_easy_init failed");
        return HSCL_E_INTERNAL;
    }
    s.curl = curl;
    curl_easy_setopt(curl, CURLOPT_URL, url);
    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, sink_write);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, &s);
    curl_easy_setopt(curl, CURLOPT_FOLLOWLOCATION, 1L);
    curl_easy_setopt(curl, CURLOPT_MAXREDIRS, 10L);
    curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT, 30L);
    curl_easy_setopt(curl, CURLOPT_LOW_SPEED_LIMIT, 4096L);
    curl_easy_setopt(curl, CURLOPT_LOW_SPEED_TIME, 120L);
    curl_easy_setopt(curl, CURLOPT_NOSIGNAL, 1L);
    if (s.before > 0) {
        char range[64];

        snprintf(range, sizeof(range), "bytes=%lld-", s.before);
        curl_easy_setopt(curl, CURLOPT_RANGE, range);
    }
    rc = curl_easy_perform(curl);
    curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &code);
    curl_easy_cleanup(curl);

    if (fflush(fp) != 0 || ferror(fp)) {
        rc = CURLE_WRITE_ERROR;
        s.write_failed = 1;
    }
    fsync(fileno(fp));

    if (rc != CURLE_OK || s.write_failed) {
        mm_slot(a, s.total * 100.0 / (double)a->size, "stalled", "failed", mm);
        fclose(fp);
        hscl_set_error(HSCL_E_IO,
                       "Download of <%s> failed: %s%s "
                       "(%lld of %lld bytes kept in <%s>, resumable)",
                       a->file, curl_easy_strerror(rc),
                       s.write_failed ? "; disk write failed" : "", s.total,
                       a->size, part);
        return HSCL_E_IO;
    }
    if (code != 200 && code != 206) {
        mm_slot(a, 0, "HTTP error", "failed", mm);
        fclose(fp);
        hscl_set_error(HSCL_E_IO, "Server returned HTTP %ld for <%s>", code,
                       a->file);
        return HSCL_E_IO;
    }
    fclose(fp);

    if (s.total != a->size) {
        mm_slot(a, 0, "size mismatch", "failed", mm);
        unlink(part);
        hscl_set_error(HSCL_E_IO,
                       "<%s>: got %lld bytes, the pinned file has %lld",
                       a->file, s.total, a->size);
        return HSCL_E_IO;
    }
    {
        unsigned char dig[32];
        char hex[65];
        int i;

        sha_final(&s.sha, dig);
        for (i = 0; i < 32; i++)
            sprintf(hex + 2 * i, "%02x", dig[i]);
        if (strcmp(hex, a->sha256) != 0) {
            mm_slot(a, 100, "sha256 mismatch", "failed", mm);
            unlink(part);
            hscl_set_error(HSCL_E_IO,
                           "<%s>: sha256 mismatch (got %s, pinned %s); "
                           "the partial file was removed",
                           a->file, hex, a->sha256);
            return HSCL_E_IO;
        }
    }
    if (rename(part, final) != 0) {
        mm_slot(a, 100, "rename failed", "failed", mm);
        hscl_set_error(HSCL_E_IO, "Cannot rename <%s> to <%s>: %s", part, final,
                       strerror(errno));
        return HSCL_E_IO;
    }
    mm_slot(a, 100, "ok", "done", mm);
    if (sink && sink->fn)
        sink->fn(sink->user, 1.0, a->file);
    return HSCL_OK;
}

int hscl_fetch_into(const char *file, const char *dest_dir,
                    const struct hscl_sink *sink)
{
    const struct hscl_artifact *a = hscl_artifact_find(file);

    if (!a) {
        hscl_set_error(HSCL_E_NOTFOUND, "Unknown weight file <%s>", file);
        return HSCL_E_NOTFOUND;
    }
    return hscl_fetch_custom(a, dest_dir, sink);
}

/* The default models directory: $HSCL_MODELS, else $HSCL_MODEL_DIR
 * (the legacy name), else $HOME/models/hypersigma. */
int hscl_default_models_dir(char *buf, size_t len)
{
    const char *dir = getenv("HSCL_MODELS");
    const char *home;

    if (!dir || !*dir)
        dir = getenv("HSCL_MODEL_DIR");
    if (!dir || !*dir) {
        home = getenv("HOME");
        if (!home) {
            hscl_set_error(HSCL_E_IO,
                           "No HOME and no HSCL_MODELS for the models "
                           "directory");
            return HSCL_E_IO;
        }
        if (snprintf(buf, len, "%s/models/hypersigma", home) >= (int)len) {
            hscl_set_error(HSCL_E_RANGE, "HOME path too long for the models "
                                         "directory");
            return HSCL_E_RANGE;
        }
        return HSCL_OK;
    }
    if (snprintf(buf, len, "%s", dir) >= (int)len) {
        hscl_set_error(HSCL_E_RANGE, "HSCL_MODELS path too long");
        return HSCL_E_RANGE;
    }
    return HSCL_OK;
}

int hscl_fetch_custom(const struct hscl_artifact *a, const char *dest_dir,
                      const struct hscl_sink *sink)
{
    char final[4096], part[4104], dir_buf[4096];
    const char *dir = dest_dir;
    int mm = sink ? sink->mm : 0;

    if (!dir) {
        if (hscl_default_models_dir(dir_buf, sizeof(dir_buf)) != HSCL_OK)
            return hscl_errcode();
        dir = dir_buf;
    }
    if (snprintf(final, sizeof(final), "%s/%s", dir, a->file) >=
        (int)sizeof(final)) {
        hscl_set_error(HSCL_E_RANGE, "Path too long for <%s>", a->file);
        return HSCL_E_RANGE;
    }
    snprintf(part, sizeof(part), "%s.part", final);

    /* Already there: verify and be done without touching network. */
    {
        struct stat st;

        if (stat(final, &st) == 0) {
            const char *dig;

            if (!S_ISREG(st.st_mode)) {
                hscl_set_error(HSCL_E_IO, "<%s> is not a regular file", final);
                return HSCL_E_IO;
            }
            dig = sha_file(final);
            if (!dig) {
                hscl_set_error(HSCL_E_IO, "Cannot read <%s> to verify it",
                               final);
                return HSCL_E_IO;
            }
            if (strcmp(dig, a->sha256) == 0) {
                mm_slot(a, 100, "cached", "done", mm);
                if (sink && sink->fn)
                    sink->fn(sink->user, 1.0, a->file);
                return HSCL_OK;
            }
            hscl_set_error(HSCL_E_IO,
                           "<%s> exists but its sha256 is %s, the pinned "
                           "one is %s; remove it and run again",
                           final, dig, a->sha256);
            return HSCL_E_IO;
        }
        if (errno != ENOENT) {
            hscl_set_error(HSCL_E_IO, "Cannot stat <%s>: %s", final,
                           strerror(errno));
            return HSCL_E_IO;
        }
    }

    if (getenv("HSCL_OFFLINE") && strcmp(getenv("HSCL_OFFLINE"), "0") != 0) {
        hscl_set_error(HSCL_E_OFFLINE,
                       "Offline (HSCL_OFFLINE): <%s> is missing; download "
                       "it manually into <%s> or unset HSCL_OFFLINE",
                       a->file, dir);
        return HSCL_E_OFFLINE;
    }

    {
        int rc = make_parent(final);

        if (rc != HSCL_OK)
            return rc;
    }
    return fetch_stream(a, part, final, sink);
}
