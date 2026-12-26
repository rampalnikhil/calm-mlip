#!/bin/bash
# Launch the CALM Console.
#
# Picks an interpreter that can import CALM, points PYTHONPATH at the checkout,
# and sets the two environment variables CALM needs on this machine. Nothing is
# installed: the server is standard library only.
#
#   ./run.sh                 # serve on 127.0.0.1:8787
#   CALM_GUI_PORT=9001 ./run.sh
#   CALM_GUI_HOST=0.0.0.0 ./run.sh      # only on a trusted network
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# --- where CALM lives -------------------------------------------------------
CHECKOUT="${CALM_CHECKOUT:-}"
if [ -z "$CHECKOUT" ]; then
  for c in "$HERE/.." "/p/lustre5/$USER/calm-workers" "$HERE/../calm-workers" "$PWD"; do
    if [ -f "$c/calm/__init__.py" ]; then CHECKOUT="$(cd "$c" && pwd)"; break; fi
  done
fi
if [ -z "$CHECKOUT" ]; then
  echo "error: no CALM checkout found. Set CALM_CHECKOUT=/path/to/calm" >&2
  exit 1
fi

# --- an interpreter that can import it --------------------------------------
PY="${CALM_PYTHON:-}"
if [ -z "$PY" ]; then
  for p in "/p/lustre5/$USER/calm-envs/calm-v2-test/bin/python" \
           "/p/lustre5/$USER/CALM/envs/calm-v2-test/bin/python" \
           python3 python; do
    if command -v "$p" >/dev/null 2>&1 || [ -x "$p" ]; then
      if PYTHONPATH="$CHECKOUT" "$p" -c 'import calm' >/dev/null 2>&1; then PY="$p"; break; fi
    fi
  done
fi
if [ -z "$PY" ]; then
  echo "error: no interpreter could import calm from $CHECKOUT" >&2
  echo "       set CALM_PYTHON=/path/to/python" >&2
  exit 1
fi

# --- environment CALM expects ----------------------------------------------
export PYTHONPATH="$CHECKOUT${PYTHONPATH:+:$PYTHONPATH}"
export SPGLIB_OLD_ERROR_HANDLING="${SPGLIB_OLD_ERROR_HANDLING:-False}"
export PYTHONNOUSERSITE=1

# A CPU worker otherwise starts one thread per core. That crowds a shared login
# node and is slower: two MnO2 crystals took 14 s on 8 threads and had not
# finished after 6 minutes on about 55 cores.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-$OMP_NUM_THREADS}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-$OMP_NUM_THREADS}"

# Some sites re-sign HTTPS traffic with their own certificate. The system list
# includes it; the one inside a conda environment does not. Checking stays on.
for ca in /etc/pki/tls/certs/ca-bundle.crt /etc/ssl/certs/ca-certificates.crt; do
  [ -z "${SSL_CERT_FILE:-}" ] && [ -r "$ca" ] && export SSL_CERT_FILE="$ca"
done

# Materials Project key: MP_API_KEY, or the older pymatgen name. The server
# takes MP_API_KEY out of its environment, so no worker or job inherits it.
[ -z "${MP_API_KEY:-}" ] && [ -n "${PMG_MAPI_KEY:-}" ] && export MP_API_KEY="$PMG_MAPI_KEY"
unset PMG_MAPI_KEY

# Caches on node-local storage. On a parallel filesystem an MLIP worker import
# cost 412.8 s against 15.5 s here, and every worker spawn pays it again.
CACHE_ROOT="${CALM_GUI_CACHE:-/tmp/$(id -un)-calm-gui}"
mkdir -p "$CACHE_ROOT/tmp" 2>/dev/null || true
if [ -z "${CALM_GUI_CACHE:-}" ] && { [ -L "$CACHE_ROOT" ] || [ ! -O "$CACHE_ROOT" ]; }; then
  echo "error: $CACHE_ROOT belongs to someone else. Set CALM_GUI_CACHE to a folder of your own." >&2; exit 1
fi
export XDG_CACHE_HOME="$CACHE_ROOT/cache"
export TMPDIR="$CACHE_ROOT/tmp"
export MPLCONFIGDIR="$CACHE_ROOT/mpl"
export TORCH_HOME="$CACHE_ROOT/torch"
export HF_HOME="$CACHE_ROOT/hf"

export CALM_GUI_HOST="${CALM_GUI_HOST:-127.0.0.1}"
export CALM_GUI_PORT="${CALM_GUI_PORT:-8787}"

exec "$PY" "$HERE/server.py" "$@"
