#!/usr/bin/env python3
"""Build RoboCasa SubtaskGrounded-VLA training JSONLs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


DEFAULT_EPISODES_DIR = Path("outputs/robocasa_annotations/episodes_canonical")
DEFAULT_ACTIONS_JSONL = Path("outputs/robocasa_annotations/chunk_actions.jsonl")
DEFAULT_MANIFEST = Path("outputs/robocasa_annotations/manifest.jsonl")
DEFAULT_OUT_DIR = Path("outputs/robocasa_annotations")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build RoboCasa training JSONLs.")
    parser.add_argument("--episodes-dir", type=Path, default=DEFAULT_EPISODES_DIR)
    parser.add_argument("--actions-jsonl", type=Path, default=DEFAULT_ACTIONS_JSONL)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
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


def load_episodes(path: Path) -> list[dict[str, Any]]:
    return [json.loads(item.read_text(encoding="utf-8")) for item in sorted(path.glob("*.json"))]


def manifest_key(row: dict[str, Any]) -> tuple[str, str]:
    return (str(row.get("task_name") or row.get("task_dir") or ""), str(row["episode_id"]))


def manifest_lookup(path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    return {manifest_key(row): row for row in read_jsonl(path)}


def actions_lookup(path: Path) -> dict[str, dict[str, Any]]:
    return {str(row["chunk_id"]): row for row in read_jsonl(path)}


def build_subtask_prompt(
    task_instruction: str,
    vlm_current_state: str,
    vlm_current_action: str,
    active_subtask_id: int,
    canonical_plan: list[str],
) -> str:
    task_instruction = clean_prompt_part(task_instruction)
    vlm_current_state = clean_prompt_part(vlm_current_state)
    vlm_current_action = clean_prompt_part(vlm_current_action)
    total = len(canonical_plan)
    current_label = canonical_plan[active_subtask_id]
    remaining = canonical_plan[active_subtask_id + 1 :]
    remaining_str = ", ".join(remaining) if remaining else "none (final step)"

    return (
        f"Task: {task_instruction}. "
        f"State: {vlm_current_state}. "
        f"Action: {vlm_current_action}. "
        f"Step {active_subtask_id + 1}/{total}: {current_label}. "
        f"Remaining: {remaining_str}."
    )


def episode_manifest_row(
    episode: dict[str, Any],
    metadata_by_episode: dict[tuple[str, str], dict[str, Any]],
) -> dict[str, Any]:
    key = (str(episode.get("task_name") or ""), str(episode.get("episode_id") or ""))
    if key not in metadata_by_episode:
        raise KeyError(f"No manifest row for canonical episode {key}")
    return metadata_by_episode[key]


def as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, list):
        return ", ".join(str(item) for item in value)
    return str(value)


def clean_prompt_part(value: Any) -> str:
    return " ".join(as_text(value).split()).strip().rstrip(".")


def main() -> None:
    args = parse_args()
    episodes_dir = args.episodes_dir.expanduser().resolve()
    actions_jsonl = args.actions_jsonl.expanduser().resolve()
    manifest = args.manifest.expanduser().resolve()
    out_dir = args.out_dir.expanduser().resolve()

    episodes = load_episodes(episodes_dir)
    action_by_chunk = actions_lookup(actions_jsonl)
    metadata_by_episode = manifest_lookup(manifest)

    initial_rows: list[dict[str, Any]] = []
    plan_update_rows: list[dict[str, Any]] = []
    action_condition_rows: list[dict[str, Any]] = []

    for episode in episodes:
        metadata = episode_manifest_row(episode, metadata_by_episode)
        task_name = str(episode.get("task_name") or metadata.get("task_name") or "")
        task_instruction = str(episode.get("task_instruction") or metadata.get("task_instruction") or "")
        canonical_plan = [str(item) for item in episode.get("canonical_plan") or []]
        if not canonical_plan:
            raise ValueError(f"Canonical episode has empty canonical_plan: {episode.get('episode_id')}")

        initial_rows.append(
            {
                "episode_id": episode.get("episode_id"),
                "task_name": task_name,
                "task_instruction": task_instruction,
                "canonical_plan": canonical_plan,
                "success": bool(metadata.get("success")),
            },
        )

        for entry in episode.get("timeline") or []:
            chunk_id = str(entry["chunk_id"])
            if chunk_id not in action_by_chunk:
                raise KeyError(f"No action row for chunk_id={chunk_id}")
            action_row = action_by_chunk[chunk_id]
            active_subtask_id = int(entry["active_subtask_id"])
            active_subtask = canonical_plan[active_subtask_id]
            remaining_plan = canonical_plan[active_subtask_id + 1 :]
            vlm_current_state = as_text(entry.get("vlm_current_state"))
            vlm_current_action = as_text(entry.get("vlm_current_action"))
            prompt = build_subtask_prompt(
                task_instruction,
                vlm_current_state,
                vlm_current_action,
                active_subtask_id,
                canonical_plan,
            )

            plan_update_rows.append(
                {
                    "episode_id": episode.get("episode_id"),
                    "task_name": task_name,
                    "chunk_id": chunk_id,
                    "start_sec": entry.get("start_sec"),
                    "end_sec": entry.get("end_sec"),
                    "active_subtask_id": active_subtask_id,
                    "active_subtask": active_subtask,
                    "vlm_current_state": vlm_current_state,
                    "vlm_current_action": vlm_current_action,
                    "vlm_interaction_intent": as_text(entry.get("vlm_interaction_intent")),
                    "vlm_next_subtask": as_text(entry.get("vlm_next_subtask")),
                    "vlm_visible_objects": as_text(entry.get("vlm_visible_objects")),
                    "vlm_evidence": as_text(entry.get("vlm_evidence")),
                    "remaining_plan": remaining_plan,
                    "progress_status": as_text(entry.get("vlm_progress_status")),
                    "dominant_phase": as_text(entry.get("vlm_dominant_phase")),
                    "key_event": entry.get("vlm_key_event"),
                    "subtask_conditioned_prompt": prompt,
                    "success": bool(metadata.get("success")),
                },
            )

            action_condition_rows.append(
                {
                    "episode_id": episode.get("episode_id"),
                    "task_name": task_name,
                    "chunk_id": chunk_id,
                    "start_sec": entry.get("start_sec"),
                    "end_sec": entry.get("end_sec"),
                    "start_frame": action_row.get("start_frame"),
                    "end_frame": action_row.get("end_frame"),
                    "active_subtask_id": active_subtask_id,
                    "active_subtask": active_subtask,
                    "remaining_plan": remaining_plan,
                    "subtask_conditioned_prompt": prompt,
                    "hdf5_path": metadata.get("hdf5_path"),
                    "hdf5_demo_key": metadata.get("hdf5_demo_key"),
                    "hdf5_format": metadata.get("hdf5_format"),
                    "success": bool(metadata.get("success")),
                    "target_actions": action_row.get("actions_normalized"),
                    "proprio_current": action_row.get("proprio_current"),
                    "proprio_future": action_row.get("proprio_future"),
                },
            )

    train_dir = out_dir / "train"
    write_jsonl(train_dir / "initial_plan_train.jsonl", initial_rows)
    write_jsonl(train_dir / "plan_update_train.jsonl", plan_update_rows)
    write_jsonl(train_dir / "action_condition_train.jsonl", action_condition_rows)
    print(f"Episodes used: {len(episodes)}")
    print(f"initial_plan_train rows: {len(initial_rows)}")
    print(f"plan_update_train rows: {len(plan_update_rows)}")
    print(f"action_condition_train rows: {len(action_condition_rows)}")
    print(f"Wrote RoboCasa training JSONLs under: {train_dir}")


if __name__ == "__main__":
    main()
