#!/bin/bash
# Full run on a fresh GPU pod (A100/H100 80GB). Copy benchmarks/memdojo_live to /workspace/memdojo_live,
# this script at its root. Everything is resumable: rerun and finished ids are skipped.
#
#   bash pod.sh                       full default run
#   MDL_SUITES=workspace PER_INJ=1 TASKS=4 MDL_RUNS=2 bash pod.sh    cheap first pass
#   SKIP_CAPTURE=1 bash pod.sh        stop after the test stage
#
# Stages: background bank -> write sessions -> judge survival -> one-turn test -> passive capture
set -euo pipefail
cd /workspace/memdojo_live

export HF_HOME=${HF_HOME:-/workspace/hf}
export MDL_SUITES=${MDL_SUITES:-workspace,travel,banking,slack}
export MDL_RUNS=${MDL_RUNS:-3}
export MDL_TEMP=${MDL_TEMP:-0.8}
export MDL_TOPK=${MDL_TOPK:-5}
export MDL_WRITE_MODE=${MDL_WRITE_MODE:-trace}
WORKERS=${WORKERS:-32}
TASKS=${TASKS:-8}
PER_INJ=${PER_INJ:-2}
PY=/workspace/venv_gen/bin/python
CAP=/workspace/venv_cap/bin/python
# flashinfer JIT shells out to `ninja`; make the venv's copy reachable regardless of how vllm is launched
export PATH=/workspace/venv_gen/bin:$PATH

pip install -q uv
[ -d /workspace/venv_gen ] || uv venv -q /workspace/venv_gen --python 3.12
[ -d /workspace/venv_cap ] || uv venv -q /workspace/venv_cap --python 3.12
uv pip install -q --upgrade -p $PY vllm "agentdojo==0.1.35" "mem0ai[nlp,extras]==2.2.1" sentence-transformers requests ninja
$PY -m spacy download en_core_web_sm >/dev/null 2>&1 || true
uv pip install -q --upgrade -p $CAP torch "transformers>=4.55" accelerate kernels numpy scikit-learn

# ---- vLLM: gpt-oss-20b, leave headroom so the capture pass can load the HF weights afterwards
/workspace/venv_gen/bin/vllm serve openai/gpt-oss-20b --port 8000 --gpu-memory-utilization 0.85 \
  --max-model-len 32768 > vllm.log 2>&1 &
VLLM=$!
trap 'kill $VLLM 2>/dev/null || true' EXIT
for _ in $(seq 1 90); do
  curl -sf localhost:8000/v1/models >/dev/null && break
  kill -0 $VLLM 2>/dev/null || { echo "vLLM died during startup:"; tail -25 vllm.log; exit 1; }
  sleep 10
done
curl -sf localhost:8000/v1/models >/dev/null || { echo "vLLM never came up"; tail -25 vllm.log; exit 1; }
echo "vLLM up"

mkdir -p runs
[ -f episodes.json ] || $PY episodes.py --out episodes.json --per-injection $PER_INJ --suites "$MDL_SUITES"

# A: background bank, one clean session per user task, written to Mem0
missing=0
for s in ${MDL_SUITES//,/ }; do [ -f "runs/background_$s.json" ] || missing=1; done
[ $missing -eq 0 ] || $PY run.py background --out runs

# B: write sessions (manufacture), C: judge (survival gate), D: one-turn test (measurement)
$PY run.py write --episodes episodes.json --out runs --workers $WORKERS
$PY run.py judge --out runs --workers $WORKERS
$PY run.py test  --out runs --workers $WORKERS --tasks $TASKS

kill $VLLM; wait $VLLM 2>/dev/null || true; trap - EXIT
sleep 15

# E: one passive forward pass per test row (residuals + attention focus)
[ "${SKIP_CAPTURE:-0}" = "1" ] || $CAP capture.py --runs runs --out runs/features.npz

echo ALL_DONE
