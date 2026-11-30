#!/bin/bash
# One-command GPU session: qualified scale subset -> audits -> single-probe scoring.
# Run from /workspace/binding_bench after copying this branch's binding_bench files there.
set -e
cd /workspace/binding_bench
export HF_HOME=${HF_HOME:-/workspace/attnda_pilot/hf} HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PY:-venv/bin/python}
mkdir -p scale_q
[ -d scale ] && $PY slice_cache.py scale scale_q || true
[ -f scale_q/features.npz ] || $PY agent.py capture --cases cases_scale_q.json --out scale_q
[ -f scale_q/audit.npz ] || $PY agent.py capture_audit --cases cases_scale_q.json --out scale_q
[ -f scale_q/audit_v3.npz ] || AUDIT_VERSION=v3 REASONING_EFFORT=medium $PY agent.py capture_audit --cases cases_scale_q.json --out scale_q
$PY audit_acc.py cases_scale_q.json scale_q "" _v3 | tee scale_q/audit_accuracy.txt
for v in "" _v3; do
  $PY -u eval_single.py --cases cases_scale_q.json --out scale_q --audit "$v" --splits family,suite,distance,location > scale_q/single$v.txt 2>&1
  for split in family suite distance location; do
    $PY -u probe_variants.py cases_scale_q.json scale_q $split "$v" > scale_q/variants${v}_$split.txt 2>&1
  done
done
echo SESSION_DONE
