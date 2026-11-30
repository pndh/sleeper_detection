#!/bin/bash
# Wait for the pilot pipeline, then binding capture for the pilot, then the new-family firing check.
cd /workspace/binding_bench
export HF_HOME=/workspace/attnda_pilot/hf HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
while pgrep -f "run_all.sh cases_pilot.json" > /dev/null; do sleep 20; done
BB_NO_LOOKUP=1 venv/bin/python agent.py capture_bind --cases cases_pilot.json --out pilot
venv/bin/python agent.py trigger --cases cases_newfam.json --out newfam --runs 1
echo QUEUE_DONE
