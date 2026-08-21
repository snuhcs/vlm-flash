#!/usr/bin/env bash
# Run the whole device measurement suite unattended and record the machine
# state alongside the results, so a result directory is self-describing.
#
#   BLOB_DIR=/data FLASH_NAME="Samsung 990 Pro" scripts/measure_all.sh
#
# Nothing here needs a model. Keep the machine otherwise idle: editors,
# notebooks and remote-development servers all perturb the numbers.
set -euo pipefail

BLOB_DIR=${BLOB_DIR:-/data/vlmflash}
OUT=${OUT:-$BLOB_DIR/results-$(date +%Y%m%d-%H%M%S)}
DEVICE_NAME=${DEVICE_NAME:-$(uname -m)}
FLASH_NAME=${FLASH_NAME:-unknown}
# Each reader-thread count needs its own latency table. Keep the paper's
# 6-thread setting as the default; pass a list explicitly for device studies.
THREADS_LIST=${THREADS_LIST:-"6"}
ITERS=${ITERS:-30}             # the paper repeats each latency measurement 30x
PROFILE_ITERS=${PROFILE_ITERS:-10}   # the sweep already medians over many points
COOLDOWN=${COOLDOWN:-10}       # seconds between phases, to bound thermal drift
MAX_KB=${MAX_KB:-512}   # initial ceiling; the paper endpoint is device-specific
STEP_KB=${STEP_KB:-1}          # raise to thin out the sweep when comparing many thread counts
BLOB_MB=${BLOB_MB:-128}
SHAPES=${SHAPES:-"18944x3584 3584x18944 3584x3584 896x4864"}
COMPARE_WITH=${COMPARE_WITH:-}  # bundled profile name to diff against, e.g. orin-agx
# Recorded only; preflight.sh runs on the host.
CONTROL_LEVEL=${CONTROL_LEVEL:-$(sed -n 's/^LEVEL=//p' "${VLMFLASH_PREFLIGHT_STATE:-/var/tmp/vlmflash-preflight.state}" 2>/dev/null || echo unknown)}

here=$(cd "$(dirname "$0")" && pwd)
export HERE="$here"

if [ ! -w "$(dirname "$BLOB_DIR")" ] && [ ! -w "$BLOB_DIR" ]; then
    echo "BLOB_DIR=$BLOB_DIR is not writable. Point it at the flash device you"
    echo "want to measure, e.g. BLOB_DIR=/data/vlmflash" >&2
    exit 1
fi
mkdir -p "$BLOB_DIR" "$OUT"

# preflight runs on the host. Preserve its state in the durable result rather
# than merely reading it through a container mount.
PREFLIGHT_STATE=${VLMFLASH_PREFLIGHT_STATE:-/var/tmp/vlmflash-preflight.state}
if [ -f "$PREFLIGHT_STATE" ]; then
    cp "$PREFLIGHT_STATE" "$OUT/preflight.state"
else
    echo "WARNING: no host preflight state at $PREFLIGHT_STATE" >&2
fi

echo "writing results to $OUT"

{
    echo "date            $(date -Is)"
    echo "host            $(uname -a)"
    echo "l4t             $(head -1 /etc/nv_tegra_release 2>/dev/null || echo n/a)"
    echo "cores           $(nproc)"
    echo "thread counts   $THREADS_LIST"
    echo "control level   $CONTROL_LEVEL"
    echo "blob dir        $BLOB_DIR"
    echo
    echo "--- memory ---";      free -h
    echo "--- filesystem ---";  df -hT "$BLOB_DIR"
    echo "--- swap ---";        swapon --show || echo "(none)"
    echo "--- power mode ---";  nvpmodel -q 2>/dev/null || echo "(nvpmodel unavailable)"
    echo "--- clocks ---";      jetson_clocks --show 2>/dev/null | head -20 || echo "(jetson_clocks unavailable)"
    echo "--- cpu clock ---";   printf "min %s max %s governor %s\n" \
        "$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_min_freq 2>/dev/null)" \
        "$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq 2>/dev/null)" \
        "$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null)"
    echo "--- load ---";        cat /proc/loadavg
    echo "--- block queue ---"; for f in scheduler nr_requests read_ahead_kb; do
        printf "%s %s\n" "$f" "$(cat /sys/block/nvme0n1/queue/$f 2>/dev/null)"; done
    echo "--- thermal ---";     for z in /sys/class/thermal/thermal_zone*/; do
        t=$(cat "$z/temp" 2>/dev/null) && [ -n "$t" ] && echo "$(cat "$z/type") $((t/1000))C"; done
    echo "--- drive ---";       nvme smart-log /dev/nvme0n1 2>/dev/null | grep -iE "^temperature|^percentage_used" || echo "(nvme-cli unavailable)"
    echo "--- tegrastats ---";  timeout 3 tegrastats --interval 1000 2>/dev/null | head -2 || echo "(unavailable)"
} > "$OUT/environment.txt" 2>&1
sed -n '1,12p' "$OUT/environment.txt"

# jetson_clocks pins the frequency by setting min = max rather than switching
# the governor, so compare the two limits instead of reading the governor.
cpufreq=/sys/devices/system/cpu/cpu0/cpufreq
fmin=$(cat $cpufreq/scaling_min_freq 2>/dev/null || echo 0)
fmax=$(cat $cpufreq/scaling_max_freq 2>/dev/null || echo 0)
if [ "$fmin" != "$fmax" ] && [ "$CONTROL_LEVEL" != none ]; then
    echo
    echo "WARNING: the cpu clock is not pinned ($fmin-$fmax kHz) and the control"
    echo "         level is '$CONTROL_LEVEL'. Run 'sudo scripts/preflight.sh'"
    echo "         on the host first, or the numbers carry frequency-scaling noise."
fi

echo
echo "[0/4] creating blobs up front, so no phase measures right after a write"
python3 - "$BLOB_DIR" "$BLOB_MB" <<PY
import sys
sys.path.insert(0, "$here")
from profile_flash import write_blob
blob_dir, blob_mb = sys.argv[1], int(sys.argv[2])
write_blob(f"{blob_dir}/dummy.dat", blob_mb * 1024 * 1024)
PY
sync

{
    echo "--- blob allocation ---"
    for b in dummy.dat; do
        ls -l "$BLOB_DIR/$b"
        echo "  apparent $(du -h --apparent-size "$BLOB_DIR/$b" | cut -f1), on disk $(du -h "$BLOB_DIR/$b" | cut -f1)"
        filefrag "$BLOB_DIR/$b" 2>/dev/null || echo "  (filefrag unavailable)"
    done
} > "$OUT/blob.txt" 2>&1
cat "$OUT/blob.txt"
# A logical contiguous read should fit in one filesystem extent.
for b in dummy.dat; do
    smallest=$(filefrag -v "$BLOB_DIR/$b" 2>/dev/null \
        | awk 'NR>3 && NF>5 {n=$6; gsub(/[^0-9]/,"",n); if (n>0 && (n<m || m=="")) m=n} END {print m+0}')
    [ "${smallest:-0}" -gt 0 ] || continue
    smallest_kb=$((smallest * 4))
    echo "  $b: smallest extent ${smallest_kb} KB"
    if [ "$smallest_kb" -lt $((MAX_KB * 4)) ]; then
        echo "WARNING: the smallest extent of $b is ${smallest_kb} KB, close to the"
        echo "         ${MAX_KB} KB chunks being measured, so a logically contiguous read"
        echo "         may span extents. Run e4defrag on it, or free up space."
    fi
done

echo
echo "[1/4] sweeping reader thread count"
python3 "$here/sweep_threads.py" --blob "$BLOB_DIR/dummy.dat" \
    --blob-mb "$BLOB_MB" --output "$OUT/threads.json" \
    2>&1 | tee "$OUT/1_threads.log"
BEST_THREADS=$(python3 -c "import json;print(json.load(open('$OUT/threads.json'))['best'] or 8)")
echo "fastest on this device: $BEST_THREADS threads"
sleep "$COOLDOWN"

resolved=""
for t in $THREADS_LIST; do
    [ "$t" = auto ] && t=$BEST_THREADS
    case " $resolved " in *" $t "*) continue ;; esac
    resolved="$resolved $t"
done
echo "comparing thread counts:$resolved"

for THREADS in $resolved; do
OUT_T="$OUT/threads-$THREADS"
mkdir -p "$OUT_T"
echo
echo "=============== $THREADS reader threads ==============="

echo
echo "[2/4] profiling the flash device (this is the long one)"
python3 "$here/profile_flash.py" \
    --blob "$BLOB_DIR/dummy.dat" --output "$OUT_T/profile.json" \
    --device-name "$DEVICE_NAME" --flash-name "$FLASH_NAME" \
    --threads "$THREADS" --max-kb "$MAX_KB" --step-kb "$STEP_KB" --blob-mb "$BLOB_MB" \
    --iters "$PROFILE_ITERS" \
    2>&1 | tee "$OUT_T/2_profile.log"
sleep "$COOLDOWN"

echo
echo "[3/4] validating the latency model against real reads"
python3 "$here/validate_latency_model.py" \
    --blob "$BLOB_DIR/dummy.dat" --profile "$OUT_T/profile.json" \
    --threads "$THREADS" --blob-mb "$BLOB_MB" --iters "$ITERS" \
    --output "$OUT_T/validate.json" \
    2>&1 | tee "$OUT_T/3_validate.log"
sleep "$COOLDOWN"

done

echo
echo "[4/4] tuning window hyperparameters (thread-independent)"
FIRST_T=$(echo $resolved | cut -d" " -f1)
# shellcheck disable=SC2086
python3 "$here/tune_chunk_params.py" \
    --profile "$OUT/threads-$FIRST_T/profile.json" --shapes $SHAPES --output "$OUT/tuned.json" \
    2>&1 | tee "$OUT/4_tune.log"

echo
echo "=============== summary across thread counts ==============="
{
    echo "control level: $CONTROL_LEVEL"
    printf "%-8s %-12s %-10s\n" threads saturation_KB model_R2
    for t in $resolved; do
        sat=$(python3 -c "
from vlmflash import LatencyTable
print(LatencyTable.from_json('$OUT/threads-$t/profile.json').max_kb)" 2>/dev/null || echo "?")
        r2=$(python3 -c "
import json;print(round(json.load(open('$OUT/threads-$t/validate.json'))['r_squared'], 4))" 2>/dev/null || echo "?")
        printf "%-8s %-12s %-10s\n" "$t" "${sat:-?}" "${r2:-?}"
    done
} | tee "$OUT/summary.txt"

if [ -n "$COMPARE_WITH" ]; then
    echo
    echo "comparing every measured profile against the bundled '$COMPARE_WITH'"
    # shellcheck disable=SC2086
python3 - "$COMPARE_WITH" "$OUT" $resolved > "$OUT/5_compare.log" 2>&1 <<'PY'
import sys
from vlmflash import LatencyTable

name, out = sys.argv[1], sys.argv[2]
threads = sys.argv[3:]
bundled = LatencyTable.bundled(name)
tables = {t: LatencyTable.from_json(f"{out}/threads-{t}/profile.json") for t in threads}

print(f"bundled '{name}' saturates at {bundled.max_kb} KB")
for t, tab in tables.items():
    print(f"  {t:>3} threads saturate at {tab.max_kb} KB")

def peak_mb_s(tab):
    return max((kb / 1024) / (tab.chunk_ms(kb) / 1000) for kb in tab.as_dict())

print(f"\npeak throughput: bundled {peak_mb_s(bundled):.0f} MB/s, " +
      ", ".join(f"{t}t {peak_mb_s(tab):.0f} MB/s" for t, tab in tables.items()))

print(f"\n{'chunk KB':>9} {'bundled':>9}" + "".join(f"{t + 't':>9}" for t in threads))
for kb in (1, 4, 16, 64, 128, 256, min(bundled.max_kb, *(t.max_kb for t in tables.values()))):
    print(f"{kb:9d} {bundled.chunk_ms(kb):9.4f}" +
          "".join(f"{tab.chunk_ms(kb):9.4f}" for tab in tables.values()))
PY
    cat "$OUT/5_compare.log"
fi

{
    echo "--- after the run ---"
    for z in /sys/class/thermal/thermal_zone*/; do
        t=$(cat "$z/temp" 2>/dev/null) && [ -n "$t" ] && echo "$(cat "$z/type") $((t/1000))C"; done
    nvme smart-log /dev/nvme0n1 2>/dev/null | grep -iE "^temperature" || true
} >> "$OUT/environment.txt" 2>&1

echo
echo "done. results in $OUT"
ls -la "$OUT"
