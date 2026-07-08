#!/usr/bin/env python3
"""Verify RoboCasa subtask-grounded training JSONLs."""

from __future__ import annotations

import argparse
import json
import random
import statistics
from pathlib import Path
from typing import Any

import h5py
import numpy as np


ARM_DIMS = 7
ALIGNMENT_TOL = 1e-5
RANGE_TOL = 1e-6


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify RoboCasa training data integrity.")
    parser.add_argument("--train-dir", type=Path, required=True)
    parser.add_argument("--actions-jsonl", type=Path, required=True)
    parser.add_argument("--canonical-dir", type=Path, required=True)
    parser.add_argument("--hdf5-root", type=Path, required=True)
    parser.add_argument("--stats-json", type=Path, required=True)
    parser.add_argument("--sample-n", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def read_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def reservoir_add(sample: list[Any], item: Any, seen: int, sample_n: int, rng: random.Random) -> None:
    if sample_n <= 0:
        return
    if len(sample) < sample_n:
        sample.append(item)
        return
    replace_at = rng.randrange(seen)
    if replace_at < sample_n:
        sample[replace_at] = item


def load_stats(path: Path) -> tuple[np.ndarray, np.ndarray]:
    stats = json.loads(path.read_text(encoding="utf-8"))
    actions_min = np.asarray(stats["actions_min"][:ARM_DIMS], dtype=np.float64)
    actions_max = np.asarray(stats["actions_max"][:ARM_DIMS], dtype=np.float64)
    if actions_min.shape != (ARM_DIMS,) or actions_max.shape != (ARM_DIMS,):
        raise ValueError(f"Expected {ARM_DIMS} action stats in {path}")
    return actions_min, actions_max


def normalize_actions(raw_actions: np.ndarray, actions_min: np.ndarray, actions_max: np.ndarray) -> np.ndarray:
    denom = actions_max - actions_min
    denom = np.where(denom == 0.0, 1.0, denom)
    return 2.0 * ((raw_actions - actions_min) / denom) - 1.0


def get_hdf5_actions(h5_file: h5py.File, hdf5_format: str, demo_key: str | None) -> h5py.Dataset:
    if hdf5_format == "aggregate":
        if not demo_key:
            raise ValueError("aggregate HDF5 row missing hdf5_demo_key")
        return h5_file[f"/data/{demo_key}/actions"]
    if hdf5_format == "per_episode":
        return h5_file["/actions"]
    raise ValueError(f"unsupported hdf5_format={hdf5_format!r}")


def dist(values: list[int]) -> tuple[int | None, float | None, int | None]:
    if not values:
        return None, None, None
    return min(values), float(statistics.median(values)), max(values)


def format_dist(values: list[int]) -> str:
    minimum, median, maximum = dist(values)
    return f"min={minimum}, median={median}, max={maximum}"


def path_under_root(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def scan_action_condition(
    path: Path,
    sample_n: int,
    rng: random.Random,
) -> dict[str, Any]:
    metadata_by_chunk: dict[str, dict[str, Any]] = {}
    chunk_ids: set[str] = set()
    prompt_sample: list[tuple[str, str]] = []
    prompts_seen = 0
    unique_prompts: set[str] = set()
    prompt_lengths: list[int] = []
    missing_task = 0
    missing_current = 0
    empty_prompt = 0

    for row in read_jsonl(path):
        chunk_id = str(row["chunk_id"])
        chunk_ids.add(chunk_id)
        metadata_by_chunk[chunk_id] = {
            "hdf5_path": row.get("hdf5_path"),
            "hdf5_demo_key": row.get("hdf5_demo_key"),
            "hdf5_format": row.get("hdf5_format"),
            "start_frame": row.get("start_frame"),
            "end_frame": row.get("end_frame"),
        }

        prompt = str(row.get("subtask_conditioned_prompt") or "")
        if not prompt:
            empty_prompt += 1
        if "Task:" not in prompt:
            missing_task += 1
        if "Current:" not in prompt:
            # missing_current += 1
            missing_current = sum(1 for p in prompt if "State:" not in p)
        unique_prompts.add(prompt)
        prompt_lengths.append(len(prompt.split()))
        prompts_seen += 1
        reservoir_add(prompt_sample, (chunk_id, prompt), prompts_seen, sample_n, rng)

    return {
        "metadata_by_chunk": metadata_by_chunk,
        "chunk_ids": chunk_ids,
        "prompt_sample": prompt_sample,
        "unique_prompt_count": len(unique_prompts),
        "prompt_lengths": prompt_lengths,
        "missing_task": missing_task,
        "missing_current": missing_current,
        "empty_prompt": empty_prompt,
        "row_count": prompts_seen,
    }


def scan_chunk_actions(
    path: Path,
    sample_n: int,
    rng: random.Random,
) -> dict[str, Any]:
    chunk_ids: set[str] = set()
    sample_rows: list[dict[str, Any]] = []
    rows_seen = 0
    shape_errors: list[str] = []
    empty_action_chunks = 0
    all_zero_chunks = 0
    outlier_values = 0
    total_values = 0
    frame_count = 0
    sum_actions = np.zeros(ARM_DIMS, dtype=np.float64)
    sumsq_actions = np.zeros(ARM_DIMS, dtype=np.float64)

    for row in read_jsonl(path):
        rows_seen += 1
        chunk_id = str(row["chunk_id"])
        chunk_ids.add(chunk_id)
        reservoir_add(sample_rows, row, rows_seen, sample_n, rng)

        actions = np.asarray(row.get("actions_normalized") or [], dtype=np.float64)
        if actions.size == 0:
            empty_action_chunks += 1
            continue
        if actions.ndim != 2 or actions.shape[1] != ARM_DIMS:
            shape_errors.append(chunk_id)
            continue

        frame_count += int(actions.shape[0])
        total_values += int(actions.size)
        sum_actions += actions.sum(axis=0)
        sumsq_actions += np.square(actions).sum(axis=0)
        outlier_values += int(np.count_nonzero((actions < -1.0 - RANGE_TOL) | (actions > 1.0 + RANGE_TOL)))
        if np.allclose(actions, 0.0, atol=1e-12):
            all_zero_chunks += 1

    if frame_count:
        mean = sum_actions / frame_count
        variance = np.maximum((sumsq_actions / frame_count) - np.square(mean), 0.0)
        std = np.sqrt(variance)
    else:
        mean = np.full(ARM_DIMS, np.nan)
        std = np.full(ARM_DIMS, np.nan)

    return {
        "chunk_ids": chunk_ids,
        "sample_rows": sample_rows,
        "row_count": rows_seen,
        "shape_errors": shape_errors,
        "empty_action_chunks": empty_action_chunks,
        "all_zero_chunks": all_zero_chunks,
        "outlier_values": outlier_values,
        "total_values": total_values,
        "frame_count": frame_count,
        "mean": mean,
        "std": std,
    }


def verify_action_alignment(
    sample_rows: list[dict[str, Any]],
    metadata_by_chunk: dict[str, dict[str, Any]],
    actions_min: np.ndarray,
    actions_max: np.ndarray,
    hdf5_root: Path,
) -> dict[str, Any]:
    max_error = 0.0
    sample_reports: list[tuple[str, float]] = []
    failures: list[str] = []
    outside_root = 0

    for row in sample_rows:
        chunk_id = str(row["chunk_id"])
        metadata = metadata_by_chunk.get(chunk_id, {})
        hdf5_path = row.get("hdf5_path") or metadata.get("hdf5_path")
        hdf5_format = row.get("hdf5_format") or metadata.get("hdf5_format")
        demo_key = row.get("hdf5_demo_key") or metadata.get("hdf5_demo_key")
        start_frame = row.get("start_frame", metadata.get("start_frame"))
        end_frame = row.get("end_frame", metadata.get("end_frame"))

        if not hdf5_path or not hdf5_format or start_frame is None or end_frame is None:
            failures.append(f"{chunk_id}: missing HDF5 metadata or frame range")
            continue

        hdf5_path = Path(str(hdf5_path))
        if not path_under_root(hdf5_path, hdf5_root):
            outside_root += 1
        if not hdf5_path.exists():
            failures.append(f"{chunk_id}: missing HDF5 file {hdf5_path}")
            continue

        try:
            with h5py.File(hdf5_path, "r") as h5_file:
                actions_ds = get_hdf5_actions(h5_file, str(hdf5_format), demo_key)
                raw = np.asarray(actions_ds[int(start_frame) : int(end_frame), :ARM_DIMS], dtype=np.float64)
        except Exception as exc:  # noqa: BLE001 - report all data access failures.
            failures.append(f"{chunk_id}: {exc}")
            continue

        expected = np.asarray(row.get("actions_normalized") or [], dtype=np.float64)
        actual = normalize_actions(raw, actions_min, actions_max)
        if actual.shape != expected.shape:
            failures.append(f"{chunk_id}: shape mismatch HDF5 {actual.shape} vs JSONL {expected.shape}")
            continue
        err = float(np.max(np.abs(actual - expected))) if actual.size else 0.0
        max_error = max(max_error, err)
        sample_reports.append((chunk_id, err))

    return {
        "max_error": max_error,
        "sample_reports": sample_reports,
        "failures": failures,
        "outside_root": outside_root,
    }


def verify_canonical_dir(path: Path) -> dict[str, Any]:
    episode_count = 0
    transition_violations = 0
    violation_examples: list[str] = []
    unique_subtasks_per_episode: list[int] = []
    chunks_per_episode: list[int] = []

    for episode_path in sorted(path.glob("*.json")):
        episode_count += 1
        episode = json.loads(episode_path.read_text(encoding="utf-8"))
        timeline = episode.get("timeline") or []
        ids = [
            entry.get("active_subtask_id", entry.get("canonical_subtask_id"))
            for entry in timeline
        ]
        chunks_per_episode.append(len(ids))
        unique_subtasks_per_episode.append(len(set(ids)))
        previous = None
        for current in ids:
            if current is None:
                transition_violations += 1
                if len(violation_examples) < 5:
                    violation_examples.append(f"{episode_path.name}: missing subtask id")
                continue
            current = int(current)
            if previous is not None and current < previous:
                transition_violations += 1
                if len(violation_examples) < 5:
                    violation_examples.append(f"{episode_path.name}: {previous} -> {current}")
            previous = current

    return {
        "episode_count": episode_count,
        "transition_violations": transition_violations,
        "violation_examples": violation_examples,
        "unique_subtasks_per_episode": unique_subtasks_per_episode,
        "chunks_per_episode": chunks_per_episode,
    }


def verify_cross_file_joins(train_dir: Path, action_condition_chunk_ids: set[str], chunk_action_ids: set[str]) -> dict[str, Any]:
    initial_episode_ids = {str(row["episode_id"]) for row in read_jsonl(train_dir / "initial_plan_train.jsonl")}
    plan_update_episode_ids = {str(row["episode_id"]) for row in read_jsonl(train_dir / "plan_update_train.jsonl")}

    initial_without_chunks = sorted(initial_episode_ids - plan_update_episode_ids)
    action_condition_orphans = sorted(action_condition_chunk_ids - chunk_action_ids)
    extra_action_rows = sorted(chunk_action_ids - action_condition_chunk_ids)

    return {
        "initial_episode_count": len(initial_episode_ids),
        "plan_update_episode_count": len(plan_update_episode_ids),
        "initial_without_chunks": initial_without_chunks,
        "action_condition_orphans": action_condition_orphans,
        "extra_action_rows": extra_action_rows,
    }


def print_prompt_samples(samples: list[tuple[str, str]]) -> None:
    for index, (chunk_id, prompt) in enumerate(samples, start=1):
        print(f"  [{index}] {chunk_id}: {prompt}")


def main() -> int:
    args = parse_args()
    rng = random.Random(args.seed)
    train_dir = args.train_dir.expanduser().resolve()
    actions_jsonl = args.actions_jsonl.expanduser().resolve()
    canonical_dir = args.canonical_dir.expanduser().resolve()
    hdf5_root = args.hdf5_root.expanduser().resolve()
    stats_json = args.stats_json.expanduser().resolve()

    failures: list[str] = []
    actions_min, actions_max = load_stats(stats_json)

    action_condition = scan_action_condition(train_dir / "action_condition_train.jsonl", args.sample_n, rng)
    chunk_actions = scan_chunk_actions(actions_jsonl, args.sample_n, rng)
    alignment = verify_action_alignment(
        chunk_actions["sample_rows"],
        action_condition["metadata_by_chunk"],
        actions_min,
        actions_max,
        hdf5_root,
    )
    canonical = verify_canonical_dir(canonical_dir)
    joins = verify_cross_file_joins(train_dir, action_condition["chunk_ids"], chunk_actions["chunk_ids"])

    print("=== RoboCasa Training Data Verification ===")
    print(f"train_dir: {train_dir}")
    print(f"actions_jsonl: {actions_jsonl}")
    print(f"canonical_dir: {canonical_dir}")
    print(f"sample_n: {args.sample_n}")
    print()

    print("## 1. Action alignment spot-check")
    print(f"sampled_rows: {len(chunk_actions['sample_rows'])}")
    print(f"max_abs_error: {alignment['max_error']:.8g}")
    print(f"hdf5_paths_outside_root: {alignment['outside_root']} / {len(chunk_actions['sample_rows'])}")
    for chunk_id, err in alignment["sample_reports"]:
        print(f"  {chunk_id}: max_abs_error={err:.8g}")
    if alignment["failures"]:
        print("alignment_failures:")
        for item in alignment["failures"][:20]:
            print(f"  {item}")
    if alignment["max_error"] >= ALIGNMENT_TOL or alignment["failures"]:
        failures.append("action alignment failed")
    print()

    print("## 2. Subtask prompt quality")
    print(f"rows: {action_condition['row_count']}")
    print(f"unique_prompts: {action_condition['unique_prompt_count']}")
    print(f"prompt_length_words: {format_dist(action_condition['prompt_lengths'])}")
    print(f"empty_prompts: {action_condition['empty_prompt']}")
    print(f"missing_Task_marker: {action_condition['missing_task']}")
    print(f"missing_Current_marker: {action_condition['missing_current']}")
    print("sample_prompts:")
    print_prompt_samples(action_condition["prompt_sample"])
    if action_condition["empty_prompt"] or action_condition["missing_task"] or action_condition["missing_current"]:
        failures.append("prompt marker check failed")
    print()

    print("## 3. Canonical plan consistency")
    print(f"episodes: {canonical['episode_count']}")
    print(f"monotonic_transition_violations: {canonical['transition_violations']}")
    print(f"unique_subtasks_per_episode: {format_dist(canonical['unique_subtasks_per_episode'])}")
    print(f"chunks_per_episode: {format_dist(canonical['chunks_per_episode'])}")
    if canonical["violation_examples"]:
        print("violation_examples:")
        for item in canonical["violation_examples"]:
            print(f"  {item}")
    if canonical["transition_violations"]:
        failures.append("canonical monotonicity failed")
    print()

    print("## 4. Cross-file join integrity")
    print(f"initial_plan episodes: {joins['initial_episode_count']}")
    print(f"plan_update episodes: {joins['plan_update_episode_count']}")
    print(f"initial episodes without plan_update chunks: {len(joins['initial_without_chunks'])}")
    print(f"action_condition chunks missing from chunk_actions: {len(joins['action_condition_orphans'])}")
    print(f"chunk_actions rows not used by action_condition: {len(joins['extra_action_rows'])}")
    for label, values in [
        ("initial_without_chunks", joins["initial_without_chunks"]),
        ("action_condition_orphans", joins["action_condition_orphans"]),
        ("extra_action_rows", joins["extra_action_rows"]),
    ]:
        if values:
            print(f"{label}_examples:")
            for item in values[:20]:
                print(f"  {item}")
    if joins["initial_without_chunks"] or joins["action_condition_orphans"]:
        failures.append("cross-file join integrity failed")
    print()

    print("## 5. Action statistics sanity")
    outlier_pct = 100.0 * chunk_actions["outlier_values"] / chunk_actions["total_values"] if chunk_actions["total_values"] else 0.0
    print(f"chunk_action_rows: {chunk_actions['row_count']}")
    print(f"total_action_frames: {chunk_actions['frame_count']}")
    print(f"mean_by_dim: {[round(float(x), 6) for x in chunk_actions['mean']]}")
    print(f"std_by_dim: {[round(float(x), 6) for x in chunk_actions['std']]}")
    print(f"normalized_outlier_values: {chunk_actions['outlier_values']} / {chunk_actions['total_values']} ({outlier_pct:.6f}%)")
    print(f"empty_action_chunks: {chunk_actions['empty_action_chunks']}")
    print(f"all_zero_action_chunks: {chunk_actions['all_zero_chunks']}")
    print(f"shape_errors: {len(chunk_actions['shape_errors'])}")
    if chunk_actions["shape_errors"]:
        print("shape_error_examples:")
        for item in chunk_actions["shape_errors"][:20]:
            print(f"  {item}")
    if (
        chunk_actions["outlier_values"]
        or chunk_actions["empty_action_chunks"]
        or chunk_actions["shape_errors"]
    ):
        failures.append("action statistics sanity failed")
    print()

    if failures:
        print("=== RESULT: FAIL ===")
        for item in failures:
            print(f"- {item}")
        return 1

    print("=== RESULT: PASS ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
