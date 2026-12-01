#!/bin/bash
# Leave-one-domain-out (paper Table 4). The paper has 4 domains; Vulnerability is not public, so we train on the other 2.
cd "$(dirname "$0")/.."
for split in "news cw|essay" "news essay|cw" "cw essay|news"; do
  tr="${split%|*}"; te="${split#*|}"
  echo "== train $tr -> test $te"
  .venv/bin/python src/train.py --train_domains $tr --test_domains $te --device cpu --log_every 25 --tag ood 2>&1 | grep -iE --line-buffered " ep |FINAL|error|traceback"
done
