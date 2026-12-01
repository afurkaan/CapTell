#!/bin/bash
# Generate every AI caption set. Resumable: re-running continues where it stopped.
# Usage: bash scripts/generate_all.sh            (GPU recommended)
# Python: $PYTHON if set (e.g. PYTHON=python on Colab), otherwise the local .venv.
cd "$(dirname "$0")/.."
PY=${PYTHON:-.venv/bin/python}
# model tier batch_size (sizes fit a 16 GB GPU; SmolVLM2 / InternVL3 split images into many tiles)
for job in "florence2 plain 32" "qwen3vl plain 16" "qwen3vl style 16" \
           "smolvlm2 plain 8" "smolvlm2 style 8" "internvl3 plain 8" "internvl3 style 8"; do
  set -- $job
  $PY src/generate.py --model $1 --tier $2 --batch_size ${BS:-$3} 2>&1 | grep -vE "it/s\]|s/it\]"
done
