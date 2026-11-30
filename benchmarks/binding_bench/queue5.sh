#!/bin/bash
cd /workspace/binding_bench
export HF_HOME=/workspace/attnda_pilot/hf HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
while pgrep -f "queue4.sh" > /dev/null; do sleep 20; done
AUDIT_VERSION=${AUDIT_VERSION:-v2} venv/bin/python agent.py audit_samples --cases cases_scale.json --out scale --runs 3
echo QUEUE5_DONE
