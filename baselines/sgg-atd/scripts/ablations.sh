#!/bin/bash
# In-domain run + ablations (paper Table 2 and Table 5) for one domain.
# Usage: bash scripts/ablations.sh news|cw|essay
cd "$(dirname "$0")/.."
d=${1:?usage: ablations.sh news|cw|essay}
for cfg in "--tag base" "--no_pred --tag abl_nopred" "--edges cos --tag abl_cos" "--edges dot --tag abl_dot" "--model mlp --tag abl_mlp"; do
  echo "== $d $cfg"
  .venv/bin/python src/train.py --domains $d --log_every 25 $cfg 2>&1 | grep -iE --line-buffered " ep |FINAL|error|traceback"
done
