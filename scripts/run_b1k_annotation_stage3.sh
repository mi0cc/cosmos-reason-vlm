#!/usr/bin/env bash
set -euo pipefail

OUT_DIR="${OUT_DIR:-outputs/b1k_annotations}"

python tools/b1k_parse_cosmos_json.py \
  --raw-dir "${OUT_DIR}/chunk_raw" \
  --chunks-manifest "${OUT_DIR}/chunks_manifest.jsonl" \
  --out-dir "${OUT_DIR}"

python tools/b1k_consolidate_episode_annotations.py \
  --chunk-json-dir "${OUT_DIR}/chunk_json" \
  --chunks-manifest "${OUT_DIR}/chunks_manifest.jsonl" \
  --out-dir "${OUT_DIR}"

python tools/b1k_build_training_jsonl.py \
  --episodes-dir "${OUT_DIR}/episodes" \
  --manifest "${OUT_DIR}/pilot_manifest.jsonl" \
  --out-dir "${OUT_DIR}"

python tools/b1k_annotation_quality_report.py \
  --chunk-json-dir "${OUT_DIR}/chunk_json" \
  --episodes-dir "${OUT_DIR}/episodes" \
  --train-dir "${OUT_DIR}/train" \
  --out-dir "${OUT_DIR}"
