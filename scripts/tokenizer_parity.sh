#!/usr/bin/env bash
# Tokenizer parity vs mistral-common, run in a throwaway python container.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HF_HUB="${NEMO_HF_HUB:-${HF_HOME:-$HOME/.cache/huggingface}/hub}"
MODEL="${NEMO_MODEL:-$(ls -td "$HF_HUB"/models--mistralai--NemoChonk-Nano-95B-A7B-Preview/snapshots/*/ 2>/dev/null | head -1)}"
MODEL="${MODEL%/}"
[[ -n "$MODEL" ]] || { echo "set NEMO_MODEL to the model snapshot directory" >&2; exit 1; }
mkdir -p "$ROOT/build"
NEMO_MODEL="$MODEL" "$ROOT/scripts/dev.sh" bash -c "./build/nemo_tokenize --tekken \$NEMO_MODEL/tekken.json --json-in tests/data/tokenizer_corpus.json > build/tok_ours.json"
MNT="$MODEL"; [[ "$MODEL" == "$HF_HUB"/* ]] && MNT="$HF_HUB"  # snapshot links point into the hub's blob store
docker run --rm --memory 8g -v "$ROOT":/work -v "$MNT":"$MNT":ro -w /work python:3.12-slim bash -c \
  "pip install -q --disable-pip-version-check --root-user-action=ignore mistral-common >/dev/null && python3 -I scripts/tokenizer_parity.py $MODEL/tekken.json tests/data/tokenizer_corpus.json build/tok_ours.json"
