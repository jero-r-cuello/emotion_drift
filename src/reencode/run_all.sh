#!/usr/bin/env bash
# Unattended run on a Runpod pod with container disk only (no volume):
# Qwen2.5-14B (all data), then GLM-4-32B (time-capped random sample), probes for each,
# results packed into /workspace/reencode_results.tar.gz. The pod is left running:
# fetch the results, then terminate it by hand (the container disk is wiped on stop).
#
# Run inside tmux from /workspace/emotion_drift:
#   bash src/reencode/run_all.sh 2>&1 | tee /workspace/run_all.log
set -u
mkdir -p /workspace
cd /workspace/emotion_drift
export HF_HOME=/workspace/hf
export PYTHONUNBUFFERED=1

PRICE=${PRICE:-1.79}                 # US$/h, only for the printed projections
QWEN_MAX_HOURS=${QWEN_MAX_HOURS:-4.5}
GLM_MAX_HOURS=${GLM_MAX_HOURS:-2}
OUT=/workspace/reencode
QWEN=$OUT/Qwen2.5-14B-Instruct

echo "=== $(date) Qwen2.5-14B extraction (cap ${QWEN_MAX_HOURS} h)"
python -m src.reencode.extract_activations --model Qwen/Qwen2.5-14B-Instruct \
    --inputs data/08_reencode/inputs/Qwen2.5-14B-Instruct.jsonl.gz \
    --out $OUT --layers plateau:2 --price-per-hour $PRICE --max-hours $QWEN_MAX_HOURS
echo "=== $(date) Qwen2.5-14B probes"
python -m src.reencode.train_probes --acts $QWEN

echo "=== $(date) freeing disk: Qwen weights and activations (results kept)"
rm -rf /workspace/hf/hub/models--Qwen--Qwen2.5-14B-Instruct $QWEN/P $QWEN/G $QWEN/R
df -h /workspace | tail -1

echo "=== $(date) GLM-4-32B extraction (cap ${GLM_MAX_HOURS} h)"
python -m src.reencode.extract_activations --model zai-org/GLM-4-32B-0414 \
    --inputs data/08_reencode/inputs/GLM-4-32B-0414.jsonl.gz \
    --out $OUT --layers plateau:2 --price-per-hour $PRICE --max-hours $GLM_MAX_HOURS \
    --max-batch-tokens 16384
echo "=== $(date) GLM-4-32B probes"
python -m src.reencode.train_probes --acts $OUT/GLM-4-32B-0414

echo "=== $(date) packing results"
cd /workspace
cp run_all.log reencode/ 2>/dev/null
tar -czf reencode_results.tar.gz reencode/*/results reencode/*/meta.json reencode/run_all.log 2>/dev/null
ls -lh reencode_results.tar.gz

echo "=== $(date) ALL DONE. Results: /workspace/reencode_results.tar.gz"
echo "    Fetch them with:  runpodctl send /workspace/reencode_results.tar.gz"
echo "    then terminate the pod by hand (the container disk is wiped when it stops)."
