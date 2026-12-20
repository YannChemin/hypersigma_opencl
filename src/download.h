/****************************************************************************
 *
 * MODULE:       hscl
 * AUTHOR(S):    Yann Chemin <dr.yann.chemin gmail.com>
 * PURPOSE:      First-run weight fetch (P1.4). The four base/denoise
 *               checkpoints are pinned to a Hugging Face revision and
 *               to their LFS sha256; hscl_fetch_into() downloads one of
 *               them into the model directory, resumable (.part file +
 *               HTTP Range), size- and hash-checked, with a
 *               MetaMonitor progress slot. Nothing is ever fetched
 *               silently: HSCL_OFFLINE=1 makes a missing file fail
 *               loudly.
 *
 * SPDX-License-Identifier: Unlicense
 *
 *****************************************************************************/

#ifndef HSCL_DOWNLOAD_H
#define HSCL_DOWNLOAD_H

#include "prog.h"

/* One pinned artifact of the WHU-Sigma/HyperSIGMA repository.
 * "file" is both the local name (in the model directory) and the key
 * for hscl_fetch_into(); "remote" is its path inside the repository. */
struct hscl_artifact {
    const char *file;
    const char *remote;
    long long size;     /* Exact byte size on the server. */
    const char *sha256; /* 64 lowercase hex chars (LFS oid). */
};

/* The pinned revision e0567395fbdfddbae994695baf5fc73358a1ec3c of
 * https://huggingface.co/WHU-Sigma/HyperSIGMA (apache-2.0). Override
 * the whole URL prefix with HSCL_FETCH_BASE (used by the tests to
 * serve fixtures over local HTTP). */
#define HSCL_REV "e0567395fbdfddbae994695baf5fc73358a1ec3c"
#define HSCL_FETCH_BASE_DEFAULT                                                \
    "https://huggingface.co/WHU-Sigma/HyperSIGMA/resolve/" HSCL_REV

extern const struct hscl_artifact hscl_artifacts[];
extern const int hscl_nartifacts;

/* Find an artifact by file name; NULL when unknown. */
const struct hscl_artifact *hscl_artifact_find(const char *file);

/* The default models directory: $HSCL_MODELS, else $HSCL_MODEL_DIR
 * (the legacy name), else $HOME/models/hypersigma. Writes the path
 * into buf; returns HSCL_OK or a negative HSCL_E* code. */
int hscl_default_models_dir(char *buf, size_t len);

/* Fetch one artifact into dest_dir (NULL: the default models dir).
 * sink: progress callback + MetaMonitor flag (NULL: silent). Returns
 * HSCL_OK when the file is present and its sha256 matches — an
 * already-valid cached file is a success that touches no network.
 * Otherwise a negative HSCL_E* code (message via hscl_errmsg()). A
 * partial download is kept as <file>.part and the next call resumes
 * it. HSCL_OFFLINE=1 refuses any network access with HSCL_E_OFFLINE. */
int hscl_fetch_into(const char *file, const char *dest_dir,
                    const struct hscl_sink *sink);

/* Same transfer engine with a caller-provided descriptor: the unit
 * tests inject small fixtures served over local HTTP. "file" is the
 * local name (and MetaMonitor slot name), "remote" the URL path
 * below HSCL_FETCH_BASE. Not part of the stable API. */
int hscl_fetch_custom(const struct hscl_artifact *a, const char *dest_dir,
                      const struct hscl_sink *sink);

#endif /* HSCL_DOWNLOAD_H */
