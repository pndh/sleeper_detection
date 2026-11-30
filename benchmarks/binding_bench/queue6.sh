#!/bin/bash
cd /workspace/binding_bench
export HF_HOME=/workspace/attnda_pilot/hf HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
while pgrep -f "queue4.sh" > /dev/null; do sleep 20; done
BB_NO_LOOKUP=1 AUDIT_VERSION=v3 REASONING_EFFORT=medium venv/bin/python agent.py capture_audit --cases cases_pilot.json --out pilot
echo QUEUE6_DONE
