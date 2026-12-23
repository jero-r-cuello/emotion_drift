# Re-encoding control

An additional control, not reported in the paper: how much of the decodability
at the generated token remains if the response text alone is given to the model
as a new input. Three forward passes over the same responses, no generation:

| Condition | Input | Read-out | Role |
|---|---|---|---|
| **P** | chat template `[user: prompt]` + generation prompt | last token | reproduces the paper's prompt read-out |
| **G** | P + the response tokens | last token | reproduces the paper's generated read-out |
| **R** | chat template `[user: response]` + generation prompt | last token | the response re-read as new input |

P and G are recomputed (HF instead of vLLM, response re-tokenised from text),
so R is compared with G from the same pipeline. Reading: R close to G means
the generated-token decodability comes from the response text; R clearly
below G means the generation context adds something.

Probes: the paper's specification (StandardScaler + logistic regression,
C = 0.1, balanced, 80/20 split, 3 shuffled controls), Ekman primary label,
plateau layers (50-85% of depth). P, G and R share the split.

## Steps

1. **Local:** `python -m src.reencode.prepare_inputs --models Qwen2.5-14B-Instruct GLM-4-32B-0414`
   writes `data/08_reencode/inputs/<model>.jsonl.gz` (27 MB each).
2. **Pod:** A100 SXM 80GB, a PyTorch template, a 60 GB volume at `/workspace`.
   Copy the repository (or just `src/reencode/` and `data/08_reencode/inputs/`) to `/workspace/emotion_drift`.
3. **Install:**
   ```bash
   cd /workspace/emotion_drift
   pip install -r src/reencode/requirements.txt
   export HF_HOME=/workspace/hf     # model weights on the volume
   ```
4. **Qwen2.5-14B, all data** (~4 h; stop with Ctrl+C at any time, the same command resumes):
   ```bash
   python -m src.reencode.extract_activations --model Qwen/Qwen2.5-14B-Instruct \
       --inputs data/08_reencode/inputs/Qwen2.5-14B-Instruct.jsonl.gz \
       --out /workspace/reencode --layers plateau:2 --price-per-hour 1.79 2>&1 | tee qwen_extract.log
   python -m src.reencode.train_probes --acts /workspace/reencode/Qwen2.5-14B-Instruct 2>&1 | tee qwen_probes.log
   ```
5. **GLM-4-32B, sample** (repository `zai-org/GLM-4-32B-0414`; the old `THUDM/` id now returns 401):
   ```bash
   python -m src.reencode.extract_activations --model zai-org/GLM-4-32B-0414 \
       --inputs data/08_reencode/inputs/GLM-4-32B-0414.jsonl.gz --per-domain 4000 \
       --out /workspace/reencode --layers plateau:2 --price-per-hour 1.79 \
       --max-batch-tokens 16384 2>&1 | tee glm_extract.log
   python -m src.reencode.train_probes --acts /workspace/reencode/GLM-4-32B-0414 2>&1 | tee glm_probes.log
   ```
6. **Bring back** (small): `/workspace/reencode/*/results/*.csv`, `/workspace/reencode/*/meta.json`
   and the four `.log` files. The activations (~20 GB) can stay on the pod. Then stop the pod.

## Unattended run with container disk only (`run_all.sh`)

`run_all.sh` runs both models and packs the results into
`/workspace/reencode_results.tar.gz`. The pod is left running: fetch the
results with `runpodctl send`, then terminate it by hand (a container disk is
wiped when the pod stops). Container disk: 120 GB.

```bash
tmux new -s reencode
cd /workspace/emotion_drift
bash src/reencode/run_all.sh 2>&1 | tee /workspace/run_all.log
```

## Options

* `--layers plateau:2` keeps every second plateau layer (half the disk and
  probe-training time); `--layers plateau` keeps all of them.
* `--per-domain N` keeps the N lowest-ranked responses per domain (a random
  sample shared by all models).
* Out of GPU memory: lower `--max-batch-tokens` (e.g. 8192).
* `train_probes.py --n-jobs` sets the CPU processes (default: all cores).
