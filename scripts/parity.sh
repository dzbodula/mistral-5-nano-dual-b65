#!/usr/bin/env bash
# Teacher-forced parity of the default (W8) engine against BF16 references.
# The first run writes the BF16 references to build/parity/ (nemo_run --bf16 --parity-ref FILE writes
# per-step logits when FILE is missing); later runs teacher-force and print top-1 agreement and KL.
# Usage: scripts/parity.sh [extra nemo_run flags...]
set -euo pipefail
cd "$(dirname "$0")/.."
X="$*"
mkdir -p build/parity
run() {  # name effort n prompt-file
  local name=$1 effort=$2 n=$3 prompt=$4
  if [[ ! -f build/parity/$name.bin ]]; then
    echo "$name: writing BF16 reference"
    scripts/dev.sh bash -c "./build/nemo_run --model \$NEMO_MODEL --bf16 --effort $effort --n $n --parity-ref build/parity/$name.bin --prompt \"\$(cat $prompt)\"" >/dev/null 2>&1
  fi
  scripts/dev.sh bash -c "./build/nemo_run --model \$NEMO_MODEL --effort $effort --n $n $X --parity-ref build/parity/$name.bin --prompt \"\$(cat $prompt)\"" 2>&1 |
    grep -E "^\[parity|rror" | sed "s/^/$name: /"
}
run A high 160 tests/prompts/parity_a.txt
run B low 200 tests/prompts/parity_b.txt
run M low 64 tests/prompts/mid.txt
