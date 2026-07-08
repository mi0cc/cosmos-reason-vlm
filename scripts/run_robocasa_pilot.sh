#!/bin/bash
# set -euo pipefail

# --- Environment ---
# source /gs/bs/tgi-26IBE/sagawa-mio/.venvs/cosmos-reason2/bin/activate
# export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$LD_LIBRARY_PATH"
# cd /gs/bs/tgi-26IBE/sagawa-mio/cosmos-reason2

# Prerequisite: vLLM server must be running in another terminal:
# vllm serve nvidia/Cosmos-Reason2-8B \
#   --allowed-local-media-path "$(pwd)" \
#   --max-model-len 16384 \
#   --media-io-kwargs '{"video": {"num_frames": -1}}' \
#   --reasoning-parser qwen3 --port 8000

OUT=outputs/robocasa_annotations
PROMPT=prompts/robocasa_chunk_state_subtask_json.yaml

echo "=== Stage 1: Chunk videos (5.0s window, 1.0s stride) ==="
python tools/b1k_split_video_chunks.py \
  --manifest ${OUT}/manifest.jsonl \
  --chunk-sec 5.0 \
  --out-dir ${OUT}

echo "=== Stage 2: VLM annotation (online via vLLM on port 8000) ==="
python tools/b1k_run_cosmos_chunk_annotations.py \
  --chunks-manifest ${OUT}/chunks_manifest.jsonl \
  --prompt-template ${PROMPT} \
  --mode online --port 8000 --fps 4 \
  --out-dir ${OUT}

echo "=== Stage 3: Parse ==="
python tools/b1k_parse_cosmos_json.py \
  --raw-dir ${OUT}/chunk_raw \
  --chunks-manifest ${OUT}/chunks_manifest.jsonl \
  --out-dir ${OUT}

echo "=== Summary ==="
TOTAL=$(find ${OUT}/chunk_json -name "*.json" | wc -l)
OK=$(grep -rl '"parse_status": "success"' ${OUT}/chunk_json/ | wc -l)
echo "Parsed: ${OK}/${TOTAL} ($(python3 -c "print(f'{${OK}/${TOTAL}*100:.1f}%')"))"

# Chunk window rationale: RoboCasa episodes average ~13 sec. 2.0s/1.0s stride gives ~12 chunks
# per episode -- finer granularity than 3.0s/1.5s for short manipulation phases.
