#!/bin/bash
# Batch script for one GPU run. The console submits it; it takes the console
# directory and the run directory, because the scheduler runs a copy of this
# file from somewhere else.
set -uo pipefail
umask 077
ROOT="${1:?console directory}"; RUN="${2:?run directory}"
[ -f "$ROOT/run.sh" ] && [ -f "$RUN/request.json" ] || { echo "missing $ROOT/run.sh or $RUN/request.json"; exit 2; }
LOCAL="$(mktemp -d /tmp/calm-gpu-XXXXXX)" || exit 3
trap 'rm -rf -- "$LOCAL"' EXIT
# Workers write caches under HOME, and the real home has no room.
mkdir "$LOCAL/home" || exit 3
export HOME="$LOCAL/home" CALM_GUI_CACHE="$LOCAL"
echo "host $(hostname)  start $(date -Is)"
bash "$ROOT/run.sh" --run-plan "$RUN"
rc=$?
echo "exit $rc  end $(date -Is)"
exit $rc
