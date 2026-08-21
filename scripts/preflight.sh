#!/usr/bin/env bash
# Put a Jetson into a known state before measuring. Run on the HOST (not in
# the container), with sudo.
#
#   sudo scripts/preflight.sh --level paper     # paper-level controls
#   sudo scripts/preflight.sh --level strict    # additional variance controls
#   sudo scripts/preflight.sh --level none      # change nothing, just report
#   sudo scripts/preflight.sh --restore         # undo exactly what was changed
#
# ``paper`` applies only the controls described in the paper. ``strict`` also
# disables idle and background sources of timing variance.
#
#   level   | clocks swap cache | c-states APST ASPM background-jobs
#   none    |   -     -     -   |    -      -     -         -
#   paper   |   Y     Y     Y   |    -      -     -         -
#   strict  |   Y     Y     Y   |    Y      Y     Y         Y
set -uo pipefail

STATE=${VLMFLASH_PREFLIGHT_STATE:-/var/tmp/vlmflash-preflight.state}
LEVEL=paper
RESTORE=0

while [ $# -gt 0 ]; do
    case "$1" in
        --level) LEVEL=$2; shift 2 ;;
        --restore) RESTORE=1; shift ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done

case "$LEVEL" in none|paper|strict) ;; *) echo "--level must be none, paper or strict" >&2; exit 2 ;; esac
[ "$(id -u)" -eq 0 ] || { echo "run with sudo" >&2; exit 1; }

NVME_DEV=${NVME_DEV:-/dev/nvme0}
JOB_UNITS="snapd.service cron.service"
JOB_TIMERS="anacron apt-daily apt-daily-upgrade fwupd-refresh man-db motd-news"

# ---------------------------------------------------------------- restore ---
if [ "$RESTORE" -eq 1 ]; then
    [ -f "$STATE" ] || { echo "no saved state at $STATE; nothing to restore"; exit 0; }
    echo "restoring the state saved at $(grep '^# saved ' "$STATE" | cut -d' ' -f3-)"
    # shellcheck disable=SC1090
    . "$STATE"
    [ "${DID_CLOCKS:-0}" = 1 ] && { jetson_clocks --restore 2>/dev/null && echo "  clocks restored"; }
    [ "${DID_SWAP:-0}" = 1 ] && { swapon -a 2>/dev/null && echo "  swap re-enabled"; }
    for f in ${IDLE_DISABLED:-}; do echo 0 > "$f" 2>/dev/null; done
    [ -n "${IDLE_DISABLED:-}" ] && echo "  CPU idle states re-enabled"
    if [ -n "${APST_PREV:-}" ]; then
        nvme set-feature "$NVME_DEV" -f 0x0c -v "$APST_PREV" > /dev/null 2>&1 \
            && echo "  NVMe APST restored to $APST_PREV"
    fi
    [ -n "${ASPM_PREV:-}" ] && { echo "$ASPM_PREV" > /sys/module/pcie_aspm/parameters/policy 2>/dev/null \
        && echo "  PCIe ASPM restored to $ASPM_PREV"; }
    for u in ${JOBS_STOPPED:-}; do systemctl start "$u" 2>/dev/null; done
    [ -n "${JOBS_STOPPED:-}" ] && echo "  background jobs restarted:${JOBS_STOPPED}"
    rm -f "$STATE"
    exit 0
fi

# ------------------------------------------------------------------ apply ---
# --level none changes nothing, so it has nothing to record and nothing to
# undo. It reports whatever state the board is already in.
if [ "$LEVEL" = none ]; then
    echo "== applying (level: none) =="
    echo "  nothing changed"
    if [ -s "$STATE" ]; then
        echo "  a state file from $(grep '^# saved ' "$STATE" | cut -d' ' -f3-) is in place (level $(sed -n 's/^LEVEL=//p' "$STATE"))"
    fi
else
# Applying twice would record the already-changed values as the originals, so
# --restore could never put the board back. Refuse instead.
if [ -s "$STATE" ]; then
    echo "a preflight state file already exists at $STATE" >&2
    echo "(saved $(grep '^# saved ' "$STATE" | cut -d' ' -f3-), level $(sed -n 's/^LEVEL=//p' "$STATE"))" >&2
    echo "run 'sudo $0 --restore' first, or delete it if the board was rebooted" >&2
    exit 1
fi
: > "$STATE"
{
    echo "# saved $(date -Is)"
    echo "LEVEL=$LEVEL"
} >> "$STATE"

echo "== applying (level: $LEVEL) =="
fi

if [ "$LEVEL" != none ]; then
    # Fixed clocks avoid frequency-scaling variance during a run.
    if command -v jetson_clocks > /dev/null; then
        jetson_clocks && { echo "DID_CLOCKS=1" >> "$STATE"; echo "  jetson_clocks applied"; }
    else
        echo "  WARNING: jetson_clocks not found"
    fi

    if swapon --show | grep -q .; then
        swapoff -a && { echo "DID_SWAP=1" >> "$STATE"; echo "  swap disabled"; }
    else
        echo "  swap already off"
    fi

    sync && echo 3 > /proc/sys/vm/drop_caches && echo "  page cache dropped"
fi

if [ "$LEVEL" = strict ]; then
    # Deep idle exit latency can affect small reads.
    disabled=""
    for f in /sys/devices/system/cpu/cpu*/cpuidle/state*/; do
        [ "$(cat "$f/latency" 2>/dev/null || echo 0)" -gt 100 ] || continue
        [ "$(cat "$f/disable" 2>/dev/null || echo 1)" = 0 ] || continue
        echo 1 > "$f/disable" 2>/dev/null && disabled="$disabled $f/disable"
    done
    if [ -n "$disabled" ]; then
        echo "IDLE_DISABLED=\"$disabled\"" >> "$STATE"
        echo "  disabled $(echo $disabled | wc -w) deep CPU idle states (>100us exit latency)"
    fi

    # Prevent power-state wake-up latency between phases.
    if command -v nvme > /dev/null && [ -e "$NVME_DEV" ]; then
        prev=$(nvme get-feature "$NVME_DEV" -f 0x0c 2>/dev/null \
               | grep -o "Current value:0x[0-9a-f]*" | cut -d: -f2)
        if [ -n "$prev" ] && nvme set-feature "$NVME_DEV" -f 0x0c -v 0 > /dev/null 2>&1; then
            echo "APST_PREV=$((prev))" >> "$STATE"
            echo "  NVMe autonomous power-state transition disabled (was $prev)"
        else
            echo "  NOTE: could not change NVMe APST; the drive may idle down between phases"
        fi
    fi

    if [ -w /sys/module/pcie_aspm/parameters/policy ]; then
        prev=$(sed -n 's/.*\[\([a-z]*\)\].*/\1/p' /sys/module/pcie_aspm/parameters/policy)
        if echo performance > /sys/module/pcie_aspm/parameters/policy 2>/dev/null; then
            echo "ASPM_PREV=$prev" >> "$STATE"
            echo "  PCIe ASPM set to performance (was $prev)"
        fi
    fi

    # Stop periodic jobs during the sweep.
    stopped=""
    for u in $JOB_UNITS; do
        systemctl is-active --quiet "$u" 2>/dev/null && systemctl stop "$u" 2>/dev/null \
            && stopped="$stopped $u"
    done
    for t in $JOB_TIMERS; do
        systemctl is-active --quiet "$t.timer" 2>/dev/null && systemctl stop "$t.timer" 2>/dev/null \
            && stopped="$stopped $t.timer"
    done
    if [ -n "$stopped" ]; then
        echo "JOBS_STOPPED=\"$stopped\"" >> "$STATE"
        echo "  stopped:$stopped"
    fi
fi

# ------------------------------------------------------------------ state ---
echo
echo "== state =="
# jetson_clocks pins the frequency by setting min = max. On L4T R36 it leaves
# the governor named "schedutil", so the governor alone says nothing.
cpufreq=/sys/devices/system/cpu/cpu0/cpufreq
fmin=$(cat $cpufreq/scaling_min_freq 2>/dev/null || echo 0)
fmax=$(cat $cpufreq/scaling_max_freq 2>/dev/null || echo 1)
printf "  control level   %s\n" "$LEVEL"
if [ "$fmin" = "$fmax" ]; then
    printf "  cpu clock       pinned at %s kHz (governor %s)\n" "$fmax" \
        "$(cat $cpufreq/scaling_governor 2>/dev/null)"
else
    printf "  cpu clock       NOT pinned, %s-%s kHz%s\n" "$fmin" "$fmax" \
        "$([ "$LEVEL" = none ] && echo "" || echo "   <-- jetson_clocks did not take effect")"
fi
printf "  power mode      %s\n" "$(nvpmodel -q 2>/dev/null | grep -i 'power mode' || echo '?')"
printf "  load average    %s\n" "$(cut -d' ' -f1-3 /proc/loadavg)"
printf "  swap            %s\n" "$(swapon --show --noheadings 2>/dev/null | tr '\n' ' ' || echo none)"
printf "  pcie aspm       %s\n" "$(cat /sys/module/pcie_aspm/parameters/policy 2>/dev/null || echo '?')"
printf "  nvme apst       %s\n" "$(nvme get-feature "$NVME_DEV" -f 0x0c 2>/dev/null | grep -o 'Current value:0x[0-9a-f]*' || echo '?')"
printf "  deep idle       %s\n" "$(for f in /sys/devices/system/cpu/cpu0/cpuidle/state*/; do
    printf "%s=%s " "$(cat "$f/name")" "$([ "$(cat "$f/disable")" = 1 ] && echo off || echo on)"; done 2>/dev/null)"
printf "  timers pending  %s\n" "$(systemctl list-timers --no-legend 2>/dev/null | wc -l)"
printf "  fan pwm         %s\n" "$(cat /sys/class/hwmon/hwmon*/pwm1 2>/dev/null | head -1 || echo '?')"

for z in /sys/class/thermal/thermal_zone*/; do
    t=$(cat "$z/temp" 2>/dev/null) || continue
    [ -n "$t" ] && printf "  %-14s  %s C\n" "$(cat "$z/type")" "$((t / 1000))"
done | head -5

if command -v nvme > /dev/null && [ -e "$NVME_DEV" ]; then
    nvme smart-log "$NVME_DEV" 2>/dev/null \
        | grep -iE "^(temperature|percentage_used)" | sed 's/^/  drive /'
fi

echo
echo "== remaining checks =="
if systemctl is-active --quiet gdm3 2>/dev/null || systemctl is-active --quiet lightdm 2>/dev/null; then
    echo "  a desktop session is running:  sudo systemctl stop gdm3"
fi
n=$(who 2>/dev/null | wc -l)
[ "$n" -gt 0 ] && { echo "  $n login session(s) on this board:"; who | sed 's/^/    /'; }
echo "  stop other workloads on this board before measuring"
echo
if [ "$LEVEL" = none ]; then
    echo "nothing was changed, so there is nothing to undo"
else
    echo "state saved to $STATE (undo with: sudo $0 --restore)"
fi
