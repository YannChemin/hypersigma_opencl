#!/bin/sh
# tools/bench_sweep.sh - P10 performance sweep.
#
# One TSV line per run: timestamp, label, AC online, loadavg, then the
# hscl-bench columns (profile, platform, device, precision, batch, size,
# ntiles, iters, median_s, best_s, tiles/s median, tiles/s best).
# P10 asks for the runs "on mains power, upower logged": the AC state
# and the load average go on every line so the numbers can be judged
# afterwards.
#
# Usage: tools/bench_sweep.sh [outfile]     (default: stdout)
# Size and grid are fixed here for comparability: 256x256 = 16 tiles.

BIN=./build/hscl-bench
SIZE=${SIZE:-256x256}
OUT=${1:-/dev/stdout}

{
    printf 'time\tlabel\tac\tloadavg\tprofile\tplatform\tdevice\tprecision\tbatch\tsize\tntiles\titers\tmedian_s\tbest_s\ttiles_s_med\ttiles_s_best\n'

    run_case() {
        label=$1
        iters=$2
        prof=$3
        prec=$4
        batch=$5
        shift 5
        ts=$(date +%FT%T)
        ac=$(cat /sys/class/power_supply/ACAD/online 2>/dev/null || echo '?')
        load=$(cut -d' ' -f1-3 /proc/loadavg)
        out=$(env "$@" timeout 1800 "$BIN" --profile "$prof" --precision "$prec" \
              --batch "$batch" --size "$SIZE" --iters "$iters" --warmup 1 \
              2>/dev/null | tail -1)
        if [ -z "$out" ]; then
            printf '%s\t%s\tac=%s\tload=%s\tFAILED\n' "$ts" "$label" "$ac" "$load"
        else
            printf '%s\t%s\tac=%s\tload=%s\t%s\n' "$ts" "$label" "$ac" "$load" "$out"
        fi
    }

    # rusticl needs RUSTICL_ENABLE=iris to enumerate the Intel GPU here
    # (without it the platform exposes no device at all).
    for b in 1 2 4 8 16; do
        for prec in fp32 fp16; do
            run_case "neo-$prec-b$b" 5 igpu "$prec" "$b" HSCL_PLATFORM=intel
            run_case "rusticl-$prec-b$b" 3 igpu "$prec" "$b" \
                RUSTICL_ENABLE=iris HSCL_PLATFORM=rusticl
            run_case "pocl-$prec-b$b" 3 cpu "$prec" "$b" HSCL_PLATFORM=portable
        done
    done
} >> "$OUT"