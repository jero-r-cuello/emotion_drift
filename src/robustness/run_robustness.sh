#!/usr/bin/env bash
# Unattended run on a Runpod pod (container disk only): prompt read-out (P) activations for
# Qwen2.5-14B and GLM-4-32B, then the label-noise and class-matched probes for each.
# Results packed into /workspace/robustness_results.tar.gz; the pod is left running.
#
# Run inside tmux from /workspace/emotion_drift:
#   bash src/robustness/run_robustness.sh 2>&1 | tee /workspace/robustness.log
set -u
cd /workspace/emotion_drift
export HF_HOME=/workspace/hf
export PYTHONUNBUFFERED=1
PRICE=${PRICE:-1.79}
OUT=/workspace/robust

echo "=== $(date) Qwen2.5-14B prompt read-out"
python -m src.reencode.extract_activations --model Qwen/Qwen2.5-14B-Instruct \
    --inputs data/08_reencode/inputs/Qwen2.5-14B-Instruct.jsonl.gz \
    --out $OUT --conditions P --layers plateau:2 --price-per-hour $PRICE
echo "=== $(date) Qwen2.5-14B robustness probes"
python -m src.robustness.probe_robustness --acts $OUT/Qwen2.5-14B-Instruct

echo "=== $(date) freeing disk: Qwen weights"
rm -rf /workspace/hf/hub/models--Qwen--Qwen2.5-14B-Instruct
df -h /workspace | tail -1

echo "=== $(date) GLM-4-32B prompt read-out"
python -m src.reencode.extract_activations --model zai-org/GLM-4-32B-0414 \
    --inputs data/08_reencode/inputs/GLM-4-32B-0414.jsonl.gz \
    --out $OUT --conditions P --layers plateau:2 --price-per-hour $PRICE --max-batch-tokens 16384
echo "=== $(date) GLM-4-32B robustness probes"
python -m src.robustness.probe_robustness --acts $OUT/GLM-4-32B-0414

echo "=== $(date) packing results"
cd /workspace
cp robustness.log robust/ 2>/dev/null
tar -czf robustness_results.tar.gz robust/*/robustness robust/*/meta.json robust/robustness.log 2>/dev/null
ls -lh robustness_results.tar.gz
echo "=== $(date) ALL DONE. Fetch with:  runpodctl send /workspace/robustness_results.tar.gz"
