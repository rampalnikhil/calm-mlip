#!/bin/bash
# Start the console in the background on this node and print its access link.
# Stops only an earlier console of yours on the same port.
#   ./start.sh          port 8795, or CALM_GUI_PORT
#   ./start.sh stop
set -uo pipefail
umask 077
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export CALM_GUI_PORT="${CALM_GUI_PORT:-8795}"
STATE="${CALM_GUI_CACHE:-/tmp/$(id -un)-calm-gui}"; mkdir -p "$STATE"
if [ -z "${CALM_GUI_CACHE:-}" ] && { [ -L "$STATE" ] || [ ! -O "$STATE" ]; }; then
  echo "error: $STATE belongs to someone else. Set CALM_GUI_CACHE to a folder of your own." >&2; exit 1
fi
PIDFILE="$STATE/$CALM_GUI_PORT.pid"; LOG="$STATE/$CALM_GUI_PORT.log"
if [ -s "$PIDFILE" ]; then
  old="$(cat "$PIDFILE")"
  if ps -o args= -p "$old" 2>/dev/null | grep -qF "$HERE/server.py"; then
    kill "$old"; for _ in 1 2 3 4 5 6 7 8 9 10; do kill -0 "$old" 2>/dev/null || break; sleep 1; done
    if kill -0 "$old" 2>/dev/null; then echo "console $old did not stop; nothing was changed"; exit 1; fi
    echo "stopped $old"
  fi
  rm -f "$PIDFILE"
fi
[ "${1:-}" = stop ] && exit 0
old="$(cat "$HERE/.access-url" 2>/dev/null || true)"   # a running console keeps its link if this start is refused
if command -v setsid >/dev/null 2>&1; then setsid nohup "$HERE/run.sh" > "$LOG" 2>&1 < /dev/null &
else nohup "$HERE/run.sh" > "$LOG" 2>&1 < /dev/null & fi     # macOS has no setsid
pid=$!
echo "$pid" > "$PIDFILE"     # now, so that stop works even if the start is slow
for _ in $(seq 1 60); do
  new="$(cat "$HERE/.access-url" 2>/dev/null || true)"; [ -n "$new" ] && [ "$new" != "$old" ] && break
  kill -0 "$pid" 2>/dev/null || { echo "the server exited:"; tail -20 "$LOG"; rm -f "$PIDFILE"; exit 1; }
  sleep 1
done
new="$(cat "$HERE/.access-url" 2>/dev/null || true)"
{ [ -n "$new" ] && [ "$new" != "$old" ]; } || { echo "no answer after 60 s; it may still be starting. See $LOG, or run ./start.sh stop"; exit 1; }
echo "host $(hostname)  port $CALM_GUI_PORT  pid $pid  log $LOG"
echo "from your laptop:  ssh -N -L $CALM_GUI_PORT:127.0.0.1:$CALM_GUI_PORT $(hostname)"
if [ -t 1 ]; then echo "then open:         $(cat "$HERE/.access-url")"; else echo "link in $HERE/.access-url"; fi
