#!/bin/bash
set -euo pipefail

# --- Environment ---
source /gs/bs/tgi-26IBE/sagawa-mio/.venvs/cosmos-reason2/bin/activate
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$LD_LIBRARY_PATH"
cd /gs/bs/tgi-26IBE/sagawa-mio/cosmos-reason2

OUT=outputs/robocasa_annotations

echo "=== Canonicalize ==="
python tools/robocasa_canonicalize.py \
  --chunk-json-dir ${OUT}/chunk_json \
  --chunks-manifest ${OUT}/chunks_manifest.jsonl \
  --manifest ${OUT}/manifest.jsonl \
  --out-dir ${OUT}

echo "=== Extract actions ==="
python tools/robocasa_extract_actions.py \
  --chunks-manifest ${OUT}/chunks_manifest.jsonl \
  --manifest ${OUT}/manifest.jsonl \
  --stats-json /gs/bs/tgi-26IBE/sagawa-mio/datasets/RoboCasa-Cosmos-Policy/success_only/dataset_statistics.json \
  --out-jsonl ${OUT}/chunk_actions.jsonl

echo "=== Build training JSONL ==="
python tools/robocasa_build_training_jsonl.py \
  --episodes-dir ${OUT}/episodes_canonical \
  --actions-jsonl ${OUT}/chunk_actions.jsonl \
  --manifest ${OUT}/manifest.jsonl \
  --out-dir ${OUT}

echo "=== Verify ==="
wc -l ${OUT}/train/*.jsonl
python3 -c "
import json

# Check target_actions
with open('${OUT}/train/action_condition_train.jsonl') as f:
    rows = [json.loads(l) for l in f if l.strip()]
filled = sum(1 for r in rows if r.get('target_actions') is not None)
print(f'target_actions: {filled}/{len(rows)} filled')

# Check subtask_conditioned_prompt
has_prompt = sum(1 for r in rows if r.get('subtask_conditioned_prompt'))
print(f'subtask_conditioned_prompt: {has_prompt}/{len(rows)} filled')

# Sample prompt
sample = next(r for r in rows if r.get('subtask_conditioned_prompt'))
print(f'Sample T5 prompt: {sample[\"subtask_conditioned_prompt\"]}')
"
