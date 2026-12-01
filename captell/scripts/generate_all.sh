#!/bin/bash
# Generate every AI caption set (resumable: re-running continues where it stopped).
# Usage: bash scripts/generate_all.sh [batch_size]     (GPU recommended; ~16-32 on a 16 GB GPU)
cd "$(dirname "$0")/.."
bs=${1:-16}
for job in "florence2 plain" "qwen3vl plain" "qwen3vl style" "smolvlm2 plain" "smolvlm2 style" "internvl3 plain" "internvl3 style"; do
  set -- $job
  .venv/bin/python src/generate.py --model $1 --tier $2 --batch_size $bs 2>&1 | grep -vE "it/s\]|s/it\]"
done
