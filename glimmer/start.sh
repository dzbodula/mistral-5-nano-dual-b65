#!/usr/bin/env bash
# Muse Glimmer 1.5 30B on two 32 GB Arc cards: B-Line v1.4.5 with this folder's patch, vision included, behind an OpenAI-compatible server.
#   BLINE=/path/to/b-line MODELS=/path/to/models ./start.sh [more bline-server flags]
# MODELS holds: w4g32 (base pack), qat (Meta's INT4 weights repacked), p8 (draft model), vision-full (made by pack_vision.py). See README.md.
# Environment (default): PORT (8133)  HOST (127.0.0.1)  CTX (131072)  CARDS (0,1)  MIN_FREE_MB (5000): the server stops itself below this much free main memory
#   KEEPCOMP (1)  0 = let the driver store all card memory uncompressed, as it does by itself when it sees two cards (measured with Linux 7.0)
set -u
here=$(cd "$(dirname "$0")" && pwd)
: "${BLINE:?set BLINE to the patched and built B-Line folder}" "${MODELS:?set MODELS to the folder with w4g32, qat, p8 and vision-full}"
set +u; source "${ONEAPI:-/opt/intel/oneapi}/setvars.sh" >/dev/null 2>&1; set -u
export ONEAPI_DEVICE_SELECTOR=level_zero:* ZE_FLAT_DEVICE_HIERARCHY=FLAT ZE_AFFINITY_MASK=${CARDS:-0,1} LD_LIBRARY_PATH=$BLINE/build:${LD_LIBRARY_PATH:-}
export XEN_MUSE_QAT_DIR=$MODELS/qat XEN_MUSE_QAT_FULL=1 XEN_MUSE_QAT_HEAD=1 XEN_MUSE_QAT_ONEDNN=1 XEN_MUSE_WIRE_I8=1 XEN_MUSE_TP2_ROW=0 XEN_MUSE_GRAPHS=1
keep=()
if [ "${KEEPCOMP:-1}" != 0 ]; then
  [ -f "$here/keepcomp.so" ] || gcc -O2 -shared -fPIC "$here/keepcomp.c" -o "$here/keepcomp.so" -ldl || exit 1
  keep=(env "LD_PRELOAD=$here/keepcomp.so" NEOReadDebugKeys=1 ForceZeDeviceCanAccessPerReturnValue=1)
fi
echo 1000 > /proc/self/oom_score_adj  # if the machine runs out of main memory, Linux picks this server before anything else
"${keep[@]}" "$BLINE/build/bline-server" --model "$MODELS/w4g32" --served-model-name muse-glimmer-1.5 --host "${HOST:-127.0.0.1}" --port "${PORT:-8133}" \
  --tp 2 --kv int8 --slots 2 --context "${CTX:-131072}" --prefix-cache-gib 3 --prefill-chunk 2048 --copy-lookup 1 \
  --drafter 1 --drafter-model "$MODELS/p8" --drafter-int4 1 --draft-vocab 0 --drafter-wide 15 --drafter-tree 7 --drafter-tree-wide 15 \
  --vision 1 --vision-model "$MODELS/vision-full" --vision-max-pixels 3211264 "$@" &
pid=$!
trap 'kill $pid 2>/dev/null; wait $pid' TERM INT
while kill -0 $pid 2>/dev/null; do
  free=$(awk '/^MemAvailable/{print int($2/1024)}' /proc/meminfo)
  [ "$free" -ge "${MIN_FREE_MB:-5000}" ] || { echo "only $free MB of main memory left: stopping this server" >&2; kill $pid; }
  sleep 1 & wait $!
done
