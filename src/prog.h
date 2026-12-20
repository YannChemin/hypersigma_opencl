/****************************************************************************
 *
 * MODULE:       hscl
 * AUTHOR(S):    Yann Chemin <dr.yann.chemin@gmail.com>
 * PURPOSE:      The progress sink threaded through the long-running
 *               internal runs (weight fetch, feature pipeline): the
 *               user callback of hscl_ctx_options (fraction 0..1 +
 *               stage name) plus the MetaMonitor flag of
 *               hscl_ctx_options.metamonitor. A NULL sink, or a sink
 *               without callback and with mm == 0, is silent.
 *               Reporting must never break the run it reports.
 *
 * SPDX-License-Identifier: Unlicense
 *
 *****************************************************************************/

#ifndef HSCL_PROG_H
#define HSCL_PROG_H

#include "hscl.h"

struct hscl_sink {
    hscl_progress_fn fn; /* NULL: no user callback. */
    void *user;          /* Its first argument. */
    int mm;              /* 1: MetaMonitor slot files. */
};

/* Write (overwrite) one MetaMonitor slot file: {name,percent,detail,
 * pid,state} JSON in the spool ($METAMONITOR_SPOOL, else
 * $XDG_RUNTIME_DIR/metamonitor/slots, else /run/user/<uid>/...).
 * path_stem is the slot file name (no extension), name the human-
 * readable run name. detail must be JSON-safe. Best effort: mm == 0
 * or an unwritable spool are silent no-ops, never errors. */
void hscl_mm_slot(const char *path_stem, const char *name, double percent,
                  const char *detail, const char *state, int mm);

#endif /* HSCL_PROG_H */