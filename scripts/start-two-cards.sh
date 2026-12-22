#!/usr/bin/env bash
# The tuned mode for two 32 GB Arc cards behind an OpenAI-compatible server.
#   NEMO_MODEL=/path/to/NemoChonk-Nano-95B-A7B-Preview scripts/start-two-cards.sh [more nemo_serve flags]
# Environment (default):
#   PORT (8000)  HOST (127.0.0.1)  CTX (131072)  NAME (mistral-5-nano)
#   DEVICES (level_zero:0,1)   the two cards, if other GPUs are visible too
#   MIN_FREE_MB (5000)         the server stops itself when the machine has less free main memory than this
#   ONEAPI (/opt/intel/oneapi) where setvars.sh is
set -u
here=$(cd "$(dirname "$0")/.." && pwd)
: "${NEMO_MODEL:?set NEMO_MODEL to the folder of the model}"
bin=${NEMO_BIN:-$here/build/nemo_serve}
[ -x "$bin" ] || { echo "$bin is missing: build first (see README.md)" >&2; exit 1; }
set +u; source "${ONEAPI:-/opt/intel/oneapi}/setvars.sh" >/dev/null 2>&1; set -u
export UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS=1 ZES_ENABLE_SYSMAN=1 ONEAPI_DEVICE_SELECTOR=${DEVICES:-level_zero:0,1}

# Main memory: if the machine runs out, Linux picks this server before anything else; and it stops itself before that point.
echo 1000 > /proc/self/oom_score_adj
( while kill -0 $$ 2>/dev/null; do
    free=$(awk '/^MemAvailable/{print int($2/1024)}' /proc/meminfo)
    if [ "$free" -lt "${MIN_FREE_MB:-5000}" ]; then
      echo "only $free MB of main memory left: stopping this server" >&2
      kill -TERM $$; sleep 1; kill -KILL $$ 2>/dev/null
      break
    fi
    sleep 0.25
  done ) &

exec "$bin" --model "$NEMO_MODEL" --two-cards --ctx "${CTX:-131072}" --host "${HOST:-127.0.0.1}" --port "${PORT:-8000}" \
  --served-name "${NAME:-mistral-5-nano}" "$@"
