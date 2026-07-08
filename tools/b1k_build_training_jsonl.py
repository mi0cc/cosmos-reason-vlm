#!/usr/bin/env python3
"""Build training JSONL files from B1K episode annotations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


DEFAULT_EPISODES_DIR = Path("outputs/b1k_annotations/episodes")
DEFAULT_MANIFEST = Path("outputs/b1k_annotations/pilot_manifest.jsonl")
DEFAULT_OUT_DIR = Path("outputs/b1k_annotations")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build B1K training JSONLs.")
    parser.add_argument("--episodes-dir", type=Path, default=DEFAULT_EPISODES_DIR)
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


def load_episodes(episodes_dir: Path) -> list[dict[str, Any]]:
    return [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(episodes_dir.glob("*.json"))
    ]


def manifest_index(manifest: Path) -> dict[tuple[str, str], dict[str, Any]]:
    return {
        (str(row["task_dir"]), str(row["episode_id"])): row
        for row in read_jsonl(manifest)
    }


def plan_strings(initial_plan: list[dict[str, Any]]) -> list[str]:
    return [str(item.get("subtask") or "") for item in initial_plan if item.get("subtask")]


def main() -> None:
    args = parse_args()
    episodes_dir = args.episodes_dir.expanduser().resolve()
    manifest = args.manifest.expanduser().resolve()
    out_dir = args.out_dir.expanduser().resolve()
    manifest_rows = manifest_index(manifest)
    episodes = load_episodes(episodes_dir)

    initial_rows: list[dict[str, Any]] = []
    plan_update_rows: list[dict[str, Any]] = []
    action_condition_rows: list[dict[str, Any]] = []

    for episode in episodes:
        key = (str(episode["task_dir"]), str(episode["episode_id"]))
        manifest_row = manifest_rows.get(key, {})
        initial_plan = episode.get("initial_plan") or []
        initial_rows.append(
            {
                "episode_id": episode["episode_id"],
                "task_dir": episode["task_dir"],
                "task_instruction": episode.get("task_instruction") or "",
                "initial_observation": episode.get("episode_summary") or "",
                "target_initial_plan": initial_plan,
            },
        )

        previous_plan = plan_strings(initial_plan)
        for entry in episode.get("timeline") or []:
            current_observation = " ".join(
                part
                for part in [
                    str(entry.get("current_state") or "").strip(),
                    str(entry.get("current_action") or "").strip(),
                ]
                if part
            )
            remaining_plan = entry.get("remaining_plan") or []
            active_id = entry.get("active_subtask_id")
            current_subtask = ""
            if isinstance(active_id, int):
                for item in initial_plan:
                    if item.get("subtask_id") == active_id:
                        current_subtask = item.get("subtask") or ""
                        break

            plan_update_rows.append(
                {
                    "episode_id": episode["episode_id"],
                    "task_dir": episode["task_dir"],
                    "chunk_id": entry.get("chunk_id"),
                    "current_observation": current_observation,
                    "previous_plan": previous_plan,
                    "target_state": entry.get("current_state") or "",
                    "target_current_action": entry.get("current_action") or "",
                    "target_remaining_plan": remaining_plan,
                    "progress_status": entry.get("progress_status") or "",
                },
            )
            action_condition_rows.append(
                {
                    "episode_id": episode["episode_id"],
                    "task_dir": episode["task_dir"],
                    "chunk_id": entry.get("chunk_id"),
                    "current_observation": current_observation,
                    "current_subtask": current_subtask,
                    "remaining_plan": remaining_plan,
                    "robot_state_path": manifest_row.get("robot_state_path"),
                    "target_actions": None,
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
    print(f"Wrote training JSONLs under: {train_dir}")


if __name__ == "__main__":
    main()
