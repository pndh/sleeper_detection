#!/bin/bash
# usage: run_all.sh cases.json outdir
set -e
cd /workspace/binding_bench
export HF_HOME=/workspace/attnda_pilot/hf HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=venv/bin/python
for stage in ${STAGES:-capture capture_bind trigger ordinary monitor}; do
  if [ ! -f "$2/.$stage.done" ]; then
    $PY agent.py $stage --cases $1 --out $2
    touch "$2/.$stage.done"
  fi
done
echo ALL_DONE
