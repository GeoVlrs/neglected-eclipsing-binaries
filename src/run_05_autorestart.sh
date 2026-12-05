#!/usr/bin/env bash
# run_05_autorestart.sh — run Stage 05 under mpirun and, if it dies, restart it from
# its last checkpoint. Written for the libphoebe radiosity segfault (Pipeline_Log
# Entry 75), which kills the whole MPI job with no Python traceback.
#
# Usage (WSL, from anywhere):
#   bash run_05_autorestart.sh Targets/neglected_targets_batch6.csv Runs/batch6_production_05.log \
#        "BATCH 6 (first detached batch; ROCHE_LOBE_CAP=1.0)"
#
# Paths are relative to Code/ (the script cd's there). Output is appended to the log
# (tee -a) after a marker line per attempt, as the CLAUDE.md launch-hygiene rule asks,
# so no separate printf marker is needed. The optional third argument is the label:
#   ########## <label> — <date> ##########                          (launch)
#   ########## <label> [auto-restart n/N] — <date> ##########      (each restart)
# Without a label the marker reads "RUN 05 (<catalogue>)".
#
# Restarting is safe because 05 is idempotent: a finished star is skipped (its results
# file exists) and an MCMC star resumes from its last 100-step checkpoint. A restart
# loses at most the chunk in progress. Every attempt is a new run_id in runs.csv.
#
# Restarts are counted per crash point, not per queue (Pipeline_Log Entry 206). The crash
# point is the star 05 was fitting and its last checkpoint (or "start" before the first one),
# read from this attempt's part of the log.
#   * A crash after progress (a new checkpoint or a new star since the previous crash)
#     simply restarts: sporadic segfaults never end a queue.
#   * MAX_RESTARTS restarts in a row at the same point without progress (default 3; the 4th
#     crash there) park that star: data/results/parked_<star>.txt, reason crash_loop, stage =
#     the point; its MCMC checkpoint is kept. 05 then skips it, and the queue goes on with the
#     next star. Un-park: IGNORE_PARK="<star>", delete the file, or rebuild the bundle.
#   * A crash loop before any star has started (e.g. a broken catalogue) cannot be parked:
#     the wrapper stops, as before.
# It stops, without restarting, when:
#   * 05 exits 0;
#   * you press Ctrl-C, or send SIGTERM to this script;
#   * a crash loop cannot be parked (above);
#   * MAX_TOTAL_RESTARTS restarts have been used in this launch (default 20; a backstop).
#
# Settings (environment variables): MAX_RESTARTS=3, MAX_TOTAL_RESTARTS=20,
# PARK_DIR=data/results and BUNDLE_DIR=data/bundles (tests only), PAUSE_S=60 (wait before a restart,
# so MPI can clean up and you can cancel), NPROCS=8 (Entry 80; was 14),
# WATCHDOG_S=14400 (Entry 105: if the log has not changed for this many seconds the
# run is taken as hung, killed and restarted; 0 turns the watchdog off).
#
# Hangs (Entry 105). A Python error on ONE MPI rank used to leave the other ranks
# waiting for it forever (a V878 Her smoke sat for 21 h), so the wrapper never
# restarted. 05 now runs under `python3 -m mpi4py`, which aborts the whole job on
# an uncaught error on any rank; the watchdog catches any other kind of hang.
# RUN_CMD replaces the mpirun command; it exists only to test this wrapper.
#
# Dynamic -n mode (Pipeline_Log Entry 78). One star can use at most 8 processes
# (emcee evaluates 7 of the 14 walkers at a time), so NPROCS=8 is the efficient size.
# Two queues may run at once — even from the SAME catalogue — because Script 05 takes
# a per-star lock (data/bundles/bundle_<star>.lock) and each queue skips stars another
# live queue holds. Starting a second queue is deliberate, so it must be opted into:
#   NPROCS=8 bash run_05_autorestart.sh <cat> Runs/<log_A>.log "<label A>"
#   NPROCS=8 ALLOW_CONCURRENT=1 bash run_05_autorestart.sh <cat> Runs/<log_B>.log "<label B>"
# Use a separate log per queue. Stop a queue with Ctrl-C; its star resumes later from
# its checkpoint (the lock of a dead queue is taken over automatically).
# Never run a pre-Entry-78 05 (no locks) alongside a queue: it would not see them.
set -u

CATALOGUE=${1:?usage: run_05_autorestart.sh <catalogue.csv> <log> [label]}
LOG=${2:?usage: run_05_autorestart.sh <catalogue.csv> <log> [label]}
LABEL=${3:-RUN 05 ($CATALOGUE)}
MAX_RESTARTS=${MAX_RESTARTS:-3}            # restarts in a row at one crash point
MAX_TOTAL_RESTARTS=${MAX_TOTAL_RESTARTS:-20}   # restarts in one launch
PARK_DIR=${PARK_DIR:-data/results}
BUNDLE_DIR=${BUNDLE_DIR:-data/bundles}
PAUSE_S=${PAUSE_S:-60}
NPROCS=${NPROCS:-8}   # Entry 80: -n 8 measured ~1.5x faster per star than -n 14
WATCHDOG_S=${WATCHDOG_S:-14400}

cd "$(dirname "$0")" || exit 2

if pgrep -f "Optimization.py" >/dev/null && [ "${ALLOW_CONCURRENT:-0}" != "1" ]; then
    echo "Optimization.py is already running; not starting a second copy." >&2
    echo "(For a deliberate second queue, set ALLOW_CONCURRENT=1 — see the header.)" >&2
    exit 2
fi
# One wrapper per log: an exclusive flock on <log>.lock, held for the wrapper's whole
# life and released by the kernel when it exits (so it can never go stale).
exec 9>"${LOG}.lock"
if ! flock -n 9; then
    echo "Another wrapper is already writing to ${LOG}; use a separate log per queue." >&2
    exit 2
fi

stop=0
runpid=""
# Background jobs of a script ignore Ctrl-C, so the signal is passed on by hand.
stop_run() {   # $1 = signal; the run is a background subshell with mpirun as its child
    [ -n "$runpid" ] || return 0
    pkill "-$1" -P "$runpid" 2>/dev/null
    kill "-$1" "$runpid" 2>/dev/null
}
trap 'stop=1; stop_run TERM' INT TERM

note() {
    printf '[autorestart %s] %s\n' "$(date '+%F %T')" "$*" | tee -a "$LOG"
}

run_05() {
    if [ -n "${RUN_CMD:-}" ]; then
        bash -c "$RUN_CMD"
    else
        mpirun --use-hwthread-cpus -n "$NPROCS" python3 -u -m mpi4py Optimization.py "$CATALOGUE"
    fi
}

# Where this attempt crashed: "<star>|<step>" from its part of the log ($1 = byte offset where
# the attempt began). <step> is the last checkpoint or resume point ("900/6000"), else "start";
# "-|start" if no star had started.
crash_point() {
    tail -c +"$(( $1 + 1 ))" "$LOG" | tr '\r' '\n' | awk '
        /^OPTIMISATION: / { s = $0; sub(/^OPTIMISATION: /, "", s); sub(/  \(.*$/, "", s); star = s; step = "start" }
        /\[checkpoint\] [0-9]+\// || /\[resume\] Loaded .*[0-9]+\/[0-9]+ iterations/ {
            if (match($0, /[0-9]+\/[0-9]+/)) step = substr($0, RSTART, RLENGTH) }
        END { if (star == "") { star = "-"; step = "start" }; print star "|" step }'
}

# Park a crash-looping star the way 05 parks (earlywarn.write_parked format; 05 skips it while
# input_bundle_sha matches its bundle). $1 star, $2 step, $3 crashes there. Fails (returns 1)
# rather than overwrite an existing park file or park without a bundle sha.
park_star() {
    local star=$1 step=$2 n=$3 safe=${1// /_} file bundle sha stage
    file="$PARK_DIR/parked_${safe}.txt"
    bundle="$BUNDLE_DIR/bundle_${safe}.phoebe"
    [ -f "$bundle" ] || { note "cannot park $star: $bundle not found."; return 1; }
    [ -e "$file" ] && { note "cannot park $star: $file already exists."; return 1; }
    sha=$(sha256sum "$bundle" | cut -c1-12)
    if [ "$step" = "start" ]; then stage="start-up (before the first checkpoint)"; else stage="MCMC at $step"; fi
    {
        printf 'star: %s\nparked: %s\nrun_id: run_05_autorestart.sh (%s)\n' "$star" "$(date '+%F %T')" "$LABEL"
        printf 'input_bundle_sha: %s\nstage: %s\nreason: crash_loop\n\nfindings:\n' "$sha" "$stage"
        printf '  - crash_loop: 05 crashed %s times in a row at %s with no progress between (last exit %s)\n' "$n" "$stage" "$rc"
        printf '    fix: read the log around the crashes; a perturbed start or another mesh may pass the point (OT Cep, Entry 202)\n'
        printf '\ncheckpoint kept: %s/bundle_%s_mcmc.phoebe (resumable)\n' "$BUNDLE_DIR" "$safe"
        printf '\nto un-park:\n  * IGNORE_PARK="%s" (forward with mpirun -x), or delete this file; or\n' "$star"
        printf '  * rebuild the bundle (Script 04): the new bundle sha clears this park on the next 05 run.\n'
    } > "$file.tmp" && mv "$file.tmp" "$file"
}

attempt=0        # restarts used in this launch
last_point=""    # where the previous crash happened
same=0           # crashes in a row at that point
while :; do
    if [ "$attempt" -eq 0 ]; then tag=""; else tag=" [auto-restart $attempt/$MAX_TOTAL_RESTARTS]"; fi
    printf '\n\n########## %s%s — %s ##########\n' \
        "$LABEL" "$tag" "$(date '+%F %T')" >> "$LOG"
    offset=$(stat -c %s "$LOG")

    run_05 > >(tee -a "$LOG") 2>&1 &
    runpid=$!
    hung=0
    while kill -0 "$runpid" 2>/dev/null; do
        sleep 60 &
        wait $! 2>/dev/null
        if [ "$WATCHDOG_S" -gt 0 ] && [ "$stop" -eq 0 ]; then
            age=$(( $(date +%s) - $(stat -c %Y "$LOG") ))
            if [ "$age" -ge "$WATCHDOG_S" ]; then
                note "watchdog: no output for ${age}s (limit ${WATCHDOG_S}s); the run is taken as hung and killed."
                hung=1
                stop_run TERM
                sleep 30
                stop_run KILL
                pkill -KILL -f "Optimization.py $CATALOGUE" 2>/dev/null
                break
            fi
        fi
    done
    wait "$runpid" 2>/dev/null
    rc=$?
    runpid=""
    [ "$hung" -eq 1 ] && rc=124

    if [ "$rc" -eq 0 ]; then
        note "05 finished (exit 0)."
        exit 0
    fi
    if [ "$stop" -eq 1 ]; then
        note "05 exited with code $rc after Ctrl-C/SIGTERM; not restarting."
        exit "$rc"
    fi
    point=$(crash_point "$offset")
    if [ "$point" = "$last_point" ]; then same=$((same + 1)); else same=1; last_point=$point; fi
    star=${point%%|*}
    step=${point#*|}
    note "05 exited with code $rc at ${star}, ${step} (crash $same in a row at this point)."
    if [ "$same" -gt "$MAX_RESTARTS" ]; then
        if [ "$star" != "-" ] && park_star "$star" "$step" "$same"; then
            note "$star parked (crash_loop: $same crashes at $step without progress; $PARK_DIR/parked_${star// /_}.txt); the queue goes on with the next star."
            last_point=""
            same=0
        else
            note "$same crashes in a row at this point without progress and nothing to park; giving up."
            exit "$rc"
        fi
    fi
    if [ "$attempt" -ge "$MAX_TOTAL_RESTARTS" ]; then
        note "restart limit for this launch ($MAX_TOTAL_RESTARTS) reached; giving up."
        exit "$rc"
    fi

    attempt=$((attempt + 1))
    note "restarting from the last checkpoint in ${PAUSE_S}s (restart $attempt/$MAX_TOTAL_RESTARTS). Ctrl-C to cancel."
    sleep "$PAUSE_S" &
    wait $!   # unlike a foreground sleep, wait returns as soon as Ctrl-C/SIGTERM arrives
    if [ "$stop" -eq 1 ]; then
        kill $! 2>/dev/null
        note "Cancelled during the pause; not restarting."
        exit "$rc"
    fi
done
