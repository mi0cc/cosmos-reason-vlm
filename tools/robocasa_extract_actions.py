#!/usr/bin/env python3
"""Extract per-chunk RoboCasa arm actions and proprio states from HDF5 files."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import h5py
import numpy as np


DEFAULT_CHUNKS_MANIFEST = Path("outputs/robocasa_annotations/chunks_manifest.jsonl")
DEFAULT_MANIFEST = Path("outputs/robocasa_annotations/manifest.jsonl")
DEFAULT_STATS_JSON = Path(
    "/gs/bs/tgi-26IBE/sagawa-mio/datasets/RoboCasa-Cosmos-Policy/success_only/dataset_statistics.json",
)
DEFAULT_OUT_JSONL = Path("outputs/robocasa_annotations/chunk_actions.jsonl")
ACTION_FPS = 20.0
ARM_DIMS = 7


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract RoboCasa chunk-level action targets.")
    parser.add_argument("--chunks-manifest", type=Path, default=DEFAULT_CHUNKS_MANIFEST)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--stats-json", type=Path, default=DEFAULT_STATS_JSON)
    parser.add_argument("--out-jsonl", type=Path, default=DEFAULT_OUT_JSONL)
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def chunk_index(row: dict[str, Any]) -> int:
    raw = row.get("chunk_index", row.get("chunk_id"))
    if isinstance(raw, int):
        return raw
    if isinstance(raw, str):
        match = re.search(r"chunk[_-](\d+)", raw)
        if match:
            return int(match.group(1))
        if raw.isdigit():
            return int(raw)
    raise ValueError(f"Cannot infer chunk index from row: {row}")


def stable_chunk_id(row: dict[str, Any]) -> str:
    raw = row.get("chunk_id")
    if isinstance(raw, str) and not raw.isdigit():
        return raw
    return f"{row['episode_id']}_chunk_{chunk_index(row):03d}"


def manifest_key(row: dict[str, Any]) -> tuple[str, str]:
    return (str(row.get("task_name") or row.get("task_dir") or ""), str(row["episode_id"]))


def manifest_lookup(path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    return {manifest_key(row): row for row in read_jsonl(path)}


def load_stats(path: Path) -> tuple[np.ndarray, np.ndarray]:
    stats = json.loads(path.read_text(encoding="utf-8"))
    actions_min = np.asarray(stats["actions_min"][:ARM_DIMS], dtype=np.float32)
    actions_max = np.asarray(stats["actions_max"][:ARM_DIMS], dtype=np.float32)
    if actions_min.shape[0] != ARM_DIMS or actions_max.shape[0] != ARM_DIMS:
        raise ValueError(f"Expected {ARM_DIMS} action stats, got {actions_min.shape} and {actions_max.shape}")
    return actions_min, actions_max


def action_and_proprio_datasets(h5_file: h5py.File, metadata: dict[str, Any]) -> tuple[h5py.Dataset, h5py.Dataset]:
    hdf5_format = metadata.get("hdf5_format")
    if hdf5_format == "aggregate":
        demo_key = metadata.get("hdf5_demo_key")
        if not demo_key:
            raise ValueError(f"Aggregate HDF5 row missing hdf5_demo_key: {metadata}")
        return (
            h5_file[f"/data/{demo_key}/actions"],
            h5_file[f"/data/{demo_key}/robot_states"],
        )
    if hdf5_format == "per_episode":
        return h5_file["/actions"], h5_file["/proprio"]
    raise ValueError(f"Unsupported hdf5_format={hdf5_format!r} for {metadata.get('episode_id')}")


def normalize_actions(actions: np.ndarray, actions_min: np.ndarray, actions_max: np.ndarray) -> np.ndarray:
    denom = actions_max - actions_min
    denom = np.where(denom == 0.0, 1.0, denom)
    return 2.0 * ((actions - actions_min) / denom) - 1.0


def frame_bounds(row: dict[str, Any], num_actions: int) -> tuple[int, int]:
    start_frame = int(round(float(row.get("start_sec") or 0.0) * ACTION_FPS))
    end_frame = int(round(float(row.get("end_sec") or 0.0) * ACTION_FPS))
    start_frame = max(0, min(start_frame, num_actions))
    end_frame = max(start_frame, min(end_frame, num_actions))
    return start_frame, end_frame


def extract_row(
    row: dict[str, Any],
    metadata: dict[str, Any],
    h5_file: h5py.File,
    actions_min: np.ndarray,
    actions_max: np.ndarray,
) -> dict[str, Any]:
    actions_ds, proprio_ds = action_and_proprio_datasets(h5_file, metadata)
    start_frame, end_frame = frame_bounds(row, int(actions_ds.shape[0]))

    actions_raw = np.asarray(actions_ds[start_frame:end_frame, :ARM_DIMS], dtype=np.float32)
    actions_normalized = normalize_actions(actions_raw, actions_min, actions_max)

    proprio_len = int(proprio_ds.shape[0])
    if proprio_len <= 0:
        raise ValueError(f"Empty proprio dataset for {metadata.get('hdf5_path')}")
    current_frame = min(start_frame, proprio_len - 1)
    future_frame = min(end_frame, proprio_len - 1)
    proprio_current = np.asarray(proprio_ds[current_frame], dtype=np.float32)
    proprio_future = np.asarray(proprio_ds[future_frame], dtype=np.float32)

    return {
        "chunk_id": stable_chunk_id(row),
        "episode_id": row.get("episode_id"),
        "start_frame": start_frame,
        "end_frame": end_frame,
        "actions_raw": actions_raw.astype(float).tolist(),
        "actions_normalized": actions_normalized.astype(float).tolist(),
        "proprio_current": proprio_current.astype(float).tolist(),
        "proprio_future": proprio_future.astype(float).tolist(),
    }


def main() -> None:
    args = parse_args()
    chunks_manifest = args.chunks_manifest.expanduser().resolve()
    manifest = args.manifest.expanduser().resolve()
    stats_json = args.stats_json.expanduser().resolve()
    out_jsonl = args.out_jsonl.expanduser().resolve()

    chunk_rows = read_jsonl(chunks_manifest)
    metadata_by_episode = manifest_lookup(manifest)
    actions_min, actions_max = load_stats(stats_json)

    output_rows: list[dict[str, Any]] = []
    open_path: str | None = None
    open_file: h5py.File | None = None
    try:
        for row in chunk_rows:
            key = manifest_key(row)
            if key not in metadata_by_episode:
                raise KeyError(f"No episode manifest row for {key}")
            metadata = metadata_by_episode[key]
            hdf5_path = str(metadata["hdf5_path"])
            if open_path != hdf5_path:
                if open_file is not None:
                    open_file.close()
                open_file = h5py.File(hdf5_path, "r")
                open_path = hdf5_path
            output_rows.append(extract_row(row, metadata, open_file, actions_min, actions_max))
    finally:
        if open_file is not None:
            open_file.close()

    write_jsonl(out_jsonl, output_rows)
    print(f"Chunk action rows: {len(output_rows)}")
    print(f"Wrote chunk actions to: {out_jsonl}")


if __name__ == "__main__":
    main()
