/****************************************************************************
 *
 * MODULE:       hscl tests
 * AUTHOR(S):    Yann Chemin <dr.yann.chemin gmail.com>
 * PURPOSE:      P1.4 unit-test binary for src/download.c:
 *                 test_download --table
 *                     print the pinned artifact table as TSV
 *                     (file, remote, size, sha256); tests/test_download.py
 *                     diffs it against the Hugging Face API at the
 *                     pinned revision.
 *                 test_download --fetch FILE [DEST_DIR]
 *                     hscl_fetch() one pinned artifact.
 *                 test_download --custom LOCAL REMOTE SIZE SHA256 [DEST]
 *                     hscl_fetch_custom() with an injected descriptor,
 *                     for the local fixture-server tests.
 *               Exit code: 0 on success, otherwise the negative error
 *               code the library returned (so the driver can assert on
 *               HSCL_E_OFFLINE etc.); the library message goes to
 *               stderr.
 *
 * SPDX-License-Identifier: Unlicense
 *
 *****************************************************************************/

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "download.h"
#include "hscl.h"

static int fetch(const struct hscl_artifact *a, const char *dest)
{
    struct hscl_sink sink;
    int rc;

    /* MetaMonitor on: the driver asserts on the slot file (P1.4). */
    memset(&sink, 0, sizeof(sink));
    sink.mm = 1;
    rc = hscl_fetch_custom(a, dest, &sink);

    /* Exit statuses cannot be negative: report the library code on
     * stdout and exit 0/1; the driver asserts on the printed code. */
    printf("code %d\n", rc);
    if (rc != HSCL_OK)
        fprintf(stderr, "test_download: %s\n", hscl_errmsg());
    return rc == HSCL_OK ? 0 : 1;
}

int main(int argc, char **argv)
{
    int i;

    if (argc >= 2 && strcmp(argv[1], "--table") == 0) {
        for (i = 0; i < hscl_nartifacts; i++) {
            const struct hscl_artifact *a = &hscl_artifacts[i];

            printf("%s\t%s\t%lld\t%s\n", a->file, a->remote, a->size,
                   a->sha256);
        }
        return 0;
    }
    if (argc >= 3 && strcmp(argv[1], "--fetch") == 0) {
        const struct hscl_artifact *a = hscl_artifact_find(argv[2]);

        if (!a) {
            fprintf(stderr, "test_download: unknown file <%s>\n", argv[2]);
            return HSCL_E_NOTFOUND;
        }
        return fetch(a, argc > 3 ? argv[3] : NULL);
    }
    if (argc >= 6 && strcmp(argv[1], "--custom") == 0) {
        struct hscl_artifact a;
        long long size;
        char *end;

        memset(&a, 0, sizeof(a));
        a.file = argv[2];
        a.remote = argv[3];
        size = strtoll(argv[4], &end, 10);
        if (*end != 0 || size < 0) {
            fprintf(stderr, "test_download: bad size <%s>\n", argv[4]);
            return 2;
        }
        a.size = size;
        a.sha256 = argv[5];
        if (strlen(a.sha256) != 64) {
            fprintf(stderr, "test_download: sha256 must be 64 hex chars\n");
            return 2;
        }
        return fetch(&a, argc > 6 ? argv[6] : NULL);
    }
    fprintf(stderr,
            "usage: test_download --table\n"
            "       test_download --fetch FILE [DEST_DIR]\n"
            "       test_download --custom LOCAL REMOTE SIZE SHA256 [DEST]\n");
    return 2;
}
