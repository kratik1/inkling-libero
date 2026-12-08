#!/usr/bin/env bash
# Rerun a resumable command until it exits cleanly, waiting between attempts.
#
#   scripts/until_done.sh python -m inkling_libero.libero_train --name pilot
#
# Tinker's SDK already waits out rate-limit throttling inside a request. This
# covers everything else that can end a long free-tier run early: a dropped
# connection, a restarted machine, a pause that outlasts the SDK's patience.
wait_seconds=${RETRY_WAIT_SECONDS:-900}
max_attempts=${RETRY_MAX_ATTEMPTS:-96}

for attempt in $(seq 1 "$max_attempts"); do
    "$@" && exit 0
    echo "attempt $attempt exited with $? at $(date -u +%FT%TZ); retrying in ${wait_seconds}s" >&2
    sleep "$wait_seconds"
done
echo "gave up after $max_attempts attempts" >&2
exit 1
