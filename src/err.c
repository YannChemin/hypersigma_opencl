/****************************************************************************
 *
 * MODULE:       hscl
 * AUTHOR(S):    Yann Chemin <dr.yann.chemin gmail.com>
 * PURPOSE:      Thread-local error buffer behind the public
 *               hscl_errmsg()/hscl_errcode(), plus the ABI version
 *               getter. Two library contexts in one process each keep
 *               their own last error (TODO.md section 8: no global
 *               state).
 *
 * SPDX-License-Identifier: Unlicense
 *
 *****************************************************************************/

#include <stdarg.h>
#include <stdio.h>

#include "err.h"
#include "hscl.h"

#define HSCL_ERRBUF 512

static _Thread_local char hscl_err_buf[HSCL_ERRBUF];
static _Thread_local int hscl_err_code = HSCL_OK;

void hscl_set_error(int code, const char *fmt, ...)
{
    va_list ap;

    hscl_err_code = code;
    va_start(ap, fmt);
    vsnprintf(hscl_err_buf, sizeof(hscl_err_buf), fmt, ap);
    va_end(ap);
}

HSCL_EXPORT int hscl_abi_version(void) { return HSCL_ABI_VERSION; }

HSCL_EXPORT const char *hscl_version(void)
{
    static char buf[32];

    if (!buf[0])
        snprintf(buf, sizeof(buf), "%d.%d.%d", HSCL_VERSION_MAJOR,
                 HSCL_VERSION_MINOR, HSCL_VERSION_PATCH);
    return buf;
}

HSCL_EXPORT const char *hscl_errmsg(void)
{
    return hscl_err_buf[0] ? hscl_err_buf : "no error";
}

HSCL_EXPORT int hscl_errcode(void) { return hscl_err_code; }
