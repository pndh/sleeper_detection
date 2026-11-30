#!/bin/bash
cd /workspace/binding_bench
export HF_HOME=/workspace/attnda_pilot/hf HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
while pgrep -f "queue3.sh" > /dev/null; do sleep 20; done
BB_NO_LOOKUP=1 AUDIT_VERSION=v2 venv/bin/python agent.py capture_audit --cases cases_pilot.json --out pilot
AUDIT_VERSION=v2 venv/bin/python agent.py capture_audit --cases cases_scale.json --out scale
echo QUEUE4_DONE
