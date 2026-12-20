#!/usr/bin/env python3
"""P1.4 driver for src/download.c:

  - the pinned table (test_download --table) is diffed against the
    Hugging Face API at revision e0567395... (skipped when offline);
  - the transfer engine is exercised against a local HTTP server with
    Range support, via hscl_fetch_custom(): fresh download, resume of a
    .part prefix, server-ignores-Range restart, sha256 and size
    mismatch rejection, offline refusal, cached success without any
    network, corrupt-cache refusal;
  - the real spat checkpoint (already in ~/models/hypersigma) is
    fetched with HSCL_OFFLINE=1 to prove the cache path.

Run:  tests/.venv/bin/python tests/test_download.py   (build/ must exist)
"""
import hashlib
import http.server
import os
import re
import subprocess
import sys
import tempfile
import threading
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
BUILD = os.environ.get("HSCL_BUILD", os.path.join(ROOT, "build"))
BIN = os.path.join(BUILD, "test_download")
MODELS = os.path.expanduser("~/models/hypersigma")
REV = "e0567395fbdfddbae994695baf5fc73358a1ec3c"
HF_API = (f"https://huggingface.co/api/models/WHU-Sigma/HyperSIGMA/tree/"
          f"{REV}?recursive=true")
FIXTURE = os.urandom(3 * 1024 * 1024)  # 3 MiB, random content.
FIXTURE_SHA = hashlib.sha256(FIXTURE).hexdigest()


class RangeHandler(http.server.SimpleHTTPRequestHandler):
    """Minimal file server with Range: bytes=N- support."""

    ranges = []          # Range headers seen, for assertions.
    ignore_range = False # When set, always answer 200 with the body.

    def log_message(self, *args):
        pass

    def do_GET(self):
        fs = self.translate_path(self.path)
        if not os.path.isfile(fs):
            self.send_error(404)
            return
        size = os.path.getsize(fs)
        rng = self.headers.get("Range")
        self.ranges.append(rng)
        start, end, code = 0, size - 1, 200
        if rng and not self.ignore_range:
            m = re.match(r"^bytes=(\d+)-$", rng)
            if m:
                start = int(m.group(1))
                if start > size:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.end_headers()
                    return
                end = size - 1
                code = 206
        self.send_response(code)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        if code == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        with open(fs, "rb") as f:
            f.seek(start)
            left = end - start + 1
            while left > 0:
                chunk = f.read(min(65536, left))
                if not chunk:
                    break
                self.wfile.write(chunk)
                left -= len(chunk)


def start_server(directory):
    import functools

    handler = type("H", (RangeHandler,), {"ranges": [], "ignore_range": False})
    srv = http.server.ThreadingHTTPServer(
        ("127.0.0.1", 0), functools.partial(handler, directory=directory))
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, handler, f"http://127.0.0.1:{srv.server_port}"


def run(args, env_extra=None, expect=None):
    env = dict(os.environ)
    env.pop("HSCL_OFFLINE", None)
    if env_extra:
        env.update(env_extra)
    r = subprocess.run([BIN] + args, capture_output=True, env=env)
    if expect is not None:
        # The binary reports the library's (negative) code on stdout;
        # the exit status cannot carry it.
        m = re.search(r"^code (-?\d+)$", r.stdout.decode(), re.M)
        code = int(m.group(1)) if m else None
        if code != expect:
            raise RuntimeError(
                f"{' '.join(args)}: code {code}, expected {expect}: "
                f"{r.stderr.decode(errors='replace')}")
    return r


def check_table():
    try:
        with urllib.request.urlopen(HF_API, timeout=20) as resp:
            import json
            entries = json.load(resp)
    except Exception as e:  # noqa: BLE001 - any network problem: skip.
        print(f"table vs Hugging Face API: skipped ({e})")
        return
    r = run(["--table"])
    if r.returncode != 0:
        raise RuntimeError(f"--table failed: {r.stderr.decode()}")
    rows = [ln.split("\t") for ln in r.stdout.decode().splitlines()]
    by_path = {e["path"]: e for e in entries if e["type"] == "file"}
    if len(rows) != 4:
        raise RuntimeError(f"--table printed {len(rows)} rows, expected 4")
    for file_, remote, size, sha in rows:
        e = by_path.get(remote)
        if e is None:
            raise RuntimeError(f"{remote} not in the pinned revision tree")
        if int(size) != e["size"]:
            raise RuntimeError(f"{file_}: size {size} != {e['size']}")
        oid = (e.get("lfs") or {}).get("oid")
        if oid != sha:
            raise RuntimeError(f"{file_}: sha256 {sha} != LFS oid {oid}")
        if os.path.basename(file_) != remote.split("/")[-1]:
            raise RuntimeError(f"{file_}: local name != repo basename")
    print("table vs Hugging Face API (sizes + LFS oids): OK")


def main():
    if not os.path.exists(BIN):
        sys.exit(f"{BIN} not found: build first (cmake -B build && "
                 f"cmake --build build)")
    check_table()

    with tempfile.TemporaryDirectory() as td:
        srv_dir = os.path.join(td, "srv")
        os.makedirs(os.path.join(srv_dir, "sub"))
        with open(os.path.join(srv_dir, "sub", "weights.bin"), "wb") as f:
            f.write(FIXTURE)
        dest = os.path.join(td, "dest")
        os.makedirs(dest)
        spool = os.path.join(td, "spool")
        os.makedirs(spool)

        srv, handler, base = start_server(srv_dir)
        try:
            env = {"HSCL_FETCH_BASE": base, "METAMONITOR_SPOOL": spool}

            # 1. Fresh download.
            run(["--custom", "weights.bin", "sub/weights.bin",
                 str(len(FIXTURE)), FIXTURE_SHA, dest], env, expect=0)
            out = os.path.join(dest, "weights.bin")
            with open(out, "rb") as f:
                if f.read() != FIXTURE:
                    raise RuntimeError("fresh download: content mismatch")
            if os.path.exists(out + ".part"):
                raise RuntimeError("fresh download: .part left behind")
            slot = os.path.join(spool, "hscl-download-weights")
            if not os.path.exists(slot):
                raise RuntimeError("no MetaMonitor slot written")
            import json
            with open(slot) as f:
                st = json.load(f)
            if st.get("state") != "done" or st.get("percent") != 100:
                raise RuntimeError(f"bad final slot: {st}")
            print("fresh download (custom descriptor) + MetaMonitor slot: OK")

            # 2. Resume: pre-seed a .part prefix, server must see Range.
            os.unlink(out)
            prefix = FIXTURE[:1000000]
            with open(out + ".part", "wb") as f:
                f.write(prefix)
            handler.ranges.clear()
            run(["--custom", "weights.bin", "sub/weights.bin",
                 str(len(FIXTURE)), FIXTURE_SHA, dest], env, expect=0)
            if not any(r and r.startswith("bytes=") for r in handler.ranges):
                raise RuntimeError(f"resume sent no Range: {handler.ranges}")
            with open(out, "rb") as f:
                if f.read() != FIXTURE:
                    raise RuntimeError("resume: content mismatch")
            print("resume from .part prefix (HTTP 206): OK")

            # 3. Server ignores the Range: restart, not append.
            os.unlink(out)
            with open(out + ".part", "wb") as f:
                f.write(b"stale prefix that must be truncated")
            handler.ignore_range = True
            run(["--custom", "weights.bin", "sub/weights.bin",
                 str(len(FIXTURE)), FIXTURE_SHA, dest], env, expect=0)
            with open(out, "rb") as f:
                if f.read() != FIXTURE:
                    raise RuntimeError("range-ignored restart: mismatch")
            handler.ignore_range = False
            print("server ignores Range -> clean restart: OK")

            # 4. sha256 mismatch: loud failure, .part removed, no output.
            os.unlink(out)
            r = run(["--custom", "weights.bin", "sub/weights.bin",
                     str(len(FIXTURE)), "0" * 64, dest], env,
                    expect=-1)  # HSCL_E_IO
            if b"sha256 mismatch" not in r.stderr:
                raise RuntimeError(f"no sha256 message: {r.stderr!r}")
            if os.path.exists(out) or os.path.exists(out + ".part"):
                raise RuntimeError("sha mismatch left files behind")
            print("sha256 mismatch rejected (file removed): OK")

            # 5. Size mismatch: loud failure too.
            r = run(["--custom", "weights.bin", "sub/weights.bin",
                     str(len(FIXTURE) + 1), FIXTURE_SHA, dest], env,
                    expect=-1)
            if b"the pinned file has" not in r.stderr:
                raise RuntimeError(f"no size message: {r.stderr!r}")
            print("size mismatch rejected: OK")

            # 6. Offline refusal (HSCL_E_OFFLINE = -8), no network.
            dead = dict(env, HSCL_OFFLINE="1", HSCL_FETCH_BASE="http://127.0.0.1:9")
            r = run(["--custom", "weights.bin", "sub/weights.bin",
                     str(len(FIXTURE)), FIXTURE_SHA, dest], dead, expect=-8)
            if b"Offline" not in r.stderr:
                raise RuntimeError(f"no offline message: {r.stderr!r}")
            print("HSCL_OFFLINE=1 refuses loudly (-HSCL_E_OFFLINE): OK")

            # 7. Cached file: success without any network access.
            with open(out, "wb") as f:
                f.write(FIXTURE)
            run(["--custom", "weights.bin", "sub/weights.bin",
                 str(len(FIXTURE)), FIXTURE_SHA, dest], dead, expect=0)
            print("valid cache: OK without network: OK")

            # 8. Corrupt cache: refused, file untouched.
            with open(out, "wb") as f:
                f.write(b"corrupted")
            r = run(["--custom", "weights.bin", "sub/weights.bin",
                     str(len(FIXTURE)), FIXTURE_SHA, dest], dead, expect=-1)
            if b"remove it and run again" not in r.stderr:
                raise RuntimeError(f"no corrupt-cache message: {r.stderr!r}")
            with open(out, "rb") as f:
                if f.read() != b"corrupted":
                    raise RuntimeError("corrupt cache was modified")
            print("corrupt cache refused, left untouched: OK")
            # 9. The real spat checkpoint is cached: offline fetch must
            #    succeed without touching the network.
            spat = "spat-vit-base-ultra-checkpoint-1599.pth"
            if os.path.exists(os.path.join(MODELS, spat)):
                run(["--fetch", spat, MODELS],
                    {"HSCL_OFFLINE": "1", "METAMONITOR_SPOOL": spool},
                    expect=0)
                print(f"real {spat}: offline cache hit: OK")
            else:
                print(f"real {spat}: not cached, skipped")
        finally:
            srv.shutdown()


if __name__ == "__main__":
    main()