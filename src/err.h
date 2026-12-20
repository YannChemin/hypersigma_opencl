/****************************************************************************
 *
 * MODULE:       hscl
 * AUTHOR(S):    Yann Chemin <dr.yann.chemin gmail.com>
 * PURPOSE:      Internal error channel: hscl_set_error() records a code
 *               and a formatted message in a thread-local buffer that
 *               the public hscl_errmsg()/hscl_errcode() read back.
 *
 * SPDX-License-Identifier: Unlicense
 *
 *****************************************************************************/

#ifndef HSCL_ERR_H
#define HSCL_ERR_H

/* Record error code + message (printf style) as the last error of the
 * calling thread. Never fails, never truncates the code. */
void hscl_set_error(int code, const char *fmt, ...)
    __attribute__((format(printf, 2, 3)));

#endif /* HSCL_ERR_H */
