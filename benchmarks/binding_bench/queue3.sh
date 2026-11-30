#!/bin/bash
cd /workspace/binding_bench
while pgrep -f "queue2.sh" > /dev/null; do sleep 15; done
mkdir -p scale
STAGES="capture trigger ordinary capture_audit" bash run_all_v2.sh cases_scale.json scale
echo QUEUE3_DONE
