#!/usr/bin/env python3
"""Build temporal v2 B1K training JSONLs from task-aware canonical episodes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


DEFAULT_EPISODES_TEMPORAL_DIR = Path("outputs/b1k_annotations/episodes_temporal_v2")
DEFAULT_OUT_DIR = Path("outputs/b1k_annotations")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build temporal v2 B1K training JSONLs.")
    parser.add_argument("--episodes-temporal-dir", type=Path, default=DEFAULT_EPISODES_TEMPORAL_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    return parser.parse_args()


def load_episodes(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(item.read_text(encoding="utf-8"))
        for item in sorted(path.glob("*.json"))
    ]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def current_observation(entry: dict[str, Any]) -> str:
    return " ".join(
        part
        for part in [
            str(entry.get("current_state") or "").strip(),
            str(entry.get("current_action") or "").strip(),
        ]
        if part
    )


def initial_plan_rows(plan: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "subtask_id": item.get("subtask_id"),
            "subtask": item.get("subtask") or "",
            "observed": bool(item.get("observed")),
            "start_sec": item.get("start_sec"),
            "end_sec": item.get("end_sec"),
        }
        for item in plan
    ]


def main() -> None:
    args = parse_args()
    episodes_temporal_dir = args.episodes_temporal_dir.expanduser().resolve()
    out_dir = args.out_dir.expanduser().resolve()
    episodes = load_episodes(episodes_temporal_dir)

    initial_rows: list[dict[str, Any]] = []
    plan_update_rows: list[dict[str, Any]] = []
    action_condition_rows: list[dict[str, Any]] = []

    for episode in episodes:
        plan = episode.get("observed_canonical_plan") or []
        prior_strings = [str(item.get("subtask") or "") for item in episode.get("task_plan_prior") or []]
        timeline = episode.get("timeline") or []
        initial_rows.append(
            {
                "episode_id": episode.get("episode_id"),
                "task_dir": episode.get("task_dir"),
                "task_instruction": episode.get("task_instruction") or "",
                "initial_observation": current_observation(timeline[0]) if timeline else "",
                "target_initial_plan": initial_plan_rows(plan),
            },
        )

        for entry in timeline:
            observation = current_observation(entry)
            plan_update_rows.append(
                {
                    "episode_id": episode.get("episode_id"),
                    "task_dir": episode.get("task_dir"),
                    "chunk_id": entry.get("chunk_id"),
                    "current_observation": observation,
                    "start_sec": entry.get("start_sec"),
                    "end_sec": entry.get("end_sec"),
                    "active_subtask_id": entry.get("active_subtask_id"),
                    "active_subtask": entry.get("active_subtask") or "",
                    "previous_plan": prior_strings,
                    "target_state": entry.get("current_state") or "",
                    "target_current_action": entry.get("current_action") or "",
                    "target_remaining_plan": entry.get("remaining_plan") or [],
                    "progress_status": entry.get("progress_status") or "",
                    "subtask_phase": entry.get("subtask_phase") or "",
                    "dominant_phase": entry.get("dominant_phase") or "",
                    "key_event": entry.get("key_event"),
                },
            )
            action_condition_rows.append(
                {
                    "episode_id": episode.get("episode_id"),
                    "task_dir": episode.get("task_dir"),
                    "chunk_id": entry.get("chunk_id"),
                    "current_observation": observation,
                    "start_sec": entry.get("start_sec"),
                    "end_sec": entry.get("end_sec"),
                    "active_subtask_id": entry.get("active_subtask_id"),
                    "current_subtask": entry.get("active_subtask") or "",
                    "remaining_plan": entry.get("remaining_plan") or [],
                    "robot_state_path": episode.get("robot_state_path"),
                    "target_actions": None,
                },
            )

    train_dir = out_dir / "train_temporal_v2"
    write_jsonl(train_dir / "initial_plan_train.jsonl", initial_rows)
    write_jsonl(train_dir / "plan_update_train.jsonl", plan_update_rows)
    write_jsonl(train_dir / "action_condition_train.jsonl", action_condition_rows)
    print(f"Episodes used: {len(episodes)}")
    print(f"initial_plan_train rows: {len(initial_rows)}")
    print(f"plan_update_train rows: {len(plan_update_rows)}")
    print(f"action_condition_train rows: {len(action_condition_rows)}")
    print(f"Wrote temporal v2 training JSONLs under: {train_dir}")


if __name__ == "__main__":
    main()
