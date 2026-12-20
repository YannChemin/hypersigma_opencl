/****************************************************************************
 *
 * MODULE:       hscl
 * AUTHOR(S):    Yann Chemin <dr.yann.chemin@gmail.com>
 * PURPOSE:      The MetaMonitor slot writer shared by the long runs
 *               (weight fetch, feature pipeline, denoising): one JSON
 *               file {name,percent,detail,pid,state} in the spool
 *               ($METAMONITOR_SPOOL, else $XDG_RUNTIME_DIR/metamonitor/
 *               slots, else /run/user/<uid>/...), overwritten at every
 *               stage. Best effort: reporting never breaks the run it
 *               reports.
 *
 * SPDX-License-Identifier: Unlicense
 *
 *****************************************************************************/

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "prog.h"

void hscl_mm_slot(const char *path_stem, const char *name, double percent,
                  const char *detail, const char *state, int mm)
{
    const char *spool = getenv("METAMONITOR_SPOOL");
    char slots[4096], path[4096 + 300];
    const char *xdg;
    static char fallback[64];
    FILE *fp;

    if (!mm || !path_stem || !name)
        return;
    if (!spool) {
        struct stat st;

        xdg = getenv("XDG_RUNTIME_DIR");
        if (!xdg) {
            /* No session: fall back to /run/user/<uid> if it exists. */
            if (stat("/run/user", &st) != 0)
                return;
            snprintf(fallback, sizeof(fallback), "/run/user/%d", (int)getuid());
            xdg = fallback;
        }
        snprintf(slots, sizeof(slots), "%s/metamonitor/slots", xdg);
        spool = slots;
    }
    snprintf(path, sizeof(path), "%s/%s", spool, path_stem);
    mkdir(spool, 0777); /* Best effort; MetaMonitor usually made it. */
    fp = fopen(path, "w");
    if (!fp)
        return;
    fprintf(fp,
            "{\"name\":\"%s\",\"percent\":%.1f,\"detail\":\"%s\","
            "\"pid\":%d,\"state\":\"%s\"}",
            name, percent, detail, (int)getpid(), state);
    fclose(fp);
}