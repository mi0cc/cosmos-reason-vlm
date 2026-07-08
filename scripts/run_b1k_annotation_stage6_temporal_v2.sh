#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

mkdir -p outputs/b1k_annotations/logs

python tools/b1k_task_aware_canonicalize_temporal.py \
  --chunk-json-dir outputs/b1k_annotations/chunk_json \
  --chunks-manifest outputs/b1k_annotations/chunks_manifest.jsonl \
  --manifest outputs/b1k_annotations/pilot_manifest.jsonl \
  --out-dir outputs/b1k_annotations

python tools/b1k_build_training_jsonl_temporal_v2.py \
  --episodes-temporal-dir outputs/b1k_annotations/episodes_temporal_v2 \
  --out-dir outputs/b1k_annotations

python tools/b1k_temporal_quality_report_v2.py \
  --episodes-temporal-dir outputs/b1k_annotations/episodes_temporal_v2 \
  --out-dir outputs/b1k_annotations
