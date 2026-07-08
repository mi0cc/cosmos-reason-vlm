#!/usr/bin/env python3
"""Consolidate parsed chunk annotations into episode-level plans."""

from __future__ import annotations

import argparse
import difflib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


DEFAULT_CHUNK_JSON_DIR = Path("outputs/b1k_annotations/chunk_json")
DEFAULT_CHUNKS_MANIFEST = Path("outputs/b1k_annotations/chunks_manifest.jsonl")
DEFAULT_OUT_DIR = Path("outputs/b1k_annotations")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Consolidate B1K chunk annotations.")
    parser.add_argument("--chunk-json-dir", type=Path, default=DEFAULT_CHUNK_JSON_DIR)
    parser.add_argument("--chunks-manifest", type=Path, default=DEFAULT_CHUNKS_MANIFEST)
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


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def normalize_text(text: Any) -> str:
    if not isinstance(text, str):
        return ""
    text = text.strip().lower()
    text = re.sub(r"[^a-z0-9 ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def is_uncertain_or_empty(text: Any) -> bool:
    normalized = normalize_text(text)
    return not normalized or normalized in {"none", "null", "uncertain", "unknown", "n a"}


def similar(a: str, b: str) -> bool:
    if not a or not b:
        return False
    norm_a = normalize_text(a)
    norm_b = normalize_text(b)
    if norm_a == norm_b:
        return True
    return difflib.SequenceMatcher(None, norm_a, norm_b).ratio() >= 0.78


def chunk_json_path(chunk_json_dir: Path, row: dict[str, Any]) -> Path:
    episode_key = f"{row['task_dir']}_{row['episode_id']}"
    return (
        chunk_json_dir
        / episode_key
        / f"chunk_{int(row['chunk_id']):03d}.json"
    )


def build_plan(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    plan: list[dict[str, Any]] = []
    for chunk in chunks:
        if chunk.get("parse_status") != "success":
            continue
        subtask = chunk.get("next_subtask")
        if is_uncertain_or_empty(subtask):
            continue
        subtask = str(subtask).strip()
        if plan and similar(plan[-1]["subtask"], subtask):
            if not plan[-1].get("success_condition") and chunk.get("success_condition"):
                plan[-1]["success_condition"] = str(chunk["success_condition"]).strip()
            continue
        plan.append(
            {
                "subtask_id": len(plan) + 1,
                "subtask": subtask,
                "success_condition": str(chunk.get("success_condition") or "").strip(),
            },
        )
    return plan


def active_subtask_id(plan: list[dict[str, Any]], subtask: Any) -> int | None:
    if is_uncertain_or_empty(subtask):
        return plan[0]["subtask_id"] if plan else None
    for item in plan:
        if similar(item["subtask"], str(subtask)):
            return int(item["subtask_id"])
    return plan[0]["subtask_id"] if plan else None


def make_timeline(chunks: list[dict[str, Any]], plan: list[dict[str, Any]]) -> list[dict[str, Any]]:
    timeline: list[dict[str, Any]] = []
    for chunk in chunks:
        active_id = active_subtask_id(plan, chunk.get("next_subtask"))
        remaining = [
            item["subtask"]
            for item in plan
            if active_id is None or int(item["subtask_id"]) >= active_id
        ]
        timeline.append(
            {
                "chunk_id": chunk.get("chunk_id"),
                "start_sec": chunk.get("start_sec"),
                "end_sec": chunk.get("end_sec"),
                "active_subtask_id": active_id,
                "current_state": chunk.get("current_state") or "",
                "current_action": chunk.get("current_action") or "",
                "remaining_plan": remaining,
                "progress_status": chunk.get("progress_status") or "",
                "dominant_phase": chunk.get("dominant_phase") or "",
                "key_event": chunk.get("key_event"),
            },
        )
    return timeline


def quality_flags(chunks: list[dict[str, Any]], plan: list[dict[str, Any]]) -> list[str]:
    flags: list[str] = []
    if any(chunk.get("parse_status") != "success" for chunk in chunks):
        flags.append("failed_parse")
    if any(chunk.get("missing_fields") for chunk in chunks):
        flags.append("missing_required_fields")
    confidences = [
        float(chunk["confidence"])
        for chunk in chunks
        if isinstance(chunk.get("confidence"), int | float)
    ]
    if any(value < 0.5 for value in confidences):
        flags.append("low_confidence")
    uncertain_count = sum(
        1 for chunk in chunks if chunk.get("progress_status") == "uncertain"
    )
    if chunks and uncertain_count / len(chunks) >= 0.33:
        flags.append("many_uncertain_chunks")
    if not plan:
        flags.append("empty_initial_plan")
    return flags


def episode_summary(chunks: list[dict[str, Any]], plan: list[dict[str, Any]]) -> str:
    if not plan:
        return "No reliable subtask plan could be consolidated from the chunk annotations."
    task = chunks[0].get("task_instruction") or chunks[0].get("task_name") or "the task"
    return f"For {task}, the consolidated plan contains {len(plan)} subtasks from {len(chunks)} chunks."


def main() -> None:
    args = parse_args()
    chunk_json_dir = args.chunk_json_dir.expanduser().resolve()
    chunks_manifest = args.chunks_manifest.expanduser().resolve()
    out_dir = args.out_dir.expanduser().resolve()

    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in read_jsonl(chunks_manifest):
        path = chunk_json_path(chunk_json_dir, row)
        if path.exists():
            chunk = read_json(path)
        else:
            chunk = dict(row)
            chunk["parse_status"] = "failed"
            chunk["parse_error"] = f"Parsed chunk JSON not found: {path}"
            chunk["missing_fields"] = ["parsed_chunk_json"]
        groups[(str(row["task_dir"]), str(row["episode_id"]))].append(chunk)

    output_dir = out_dir / "episodes"
    output_dir.mkdir(parents=True, exist_ok=True)
    subtasks_per_episode: Counter[int] = Counter()
    for (task_dir, episode_id), chunks in sorted(groups.items()):
        chunks.sort(key=lambda item: (float(item.get("start_sec") or 0), int(item.get("chunk_id") or 0)))
        plan = build_plan(chunks)
        subtasks_per_episode[len(plan)] += 1
        episode = {
            "episode_id": episode_id,
            "task_dir": task_dir,
            "task_name": chunks[0].get("task_name") or "",
            "task_instruction": chunks[0].get("task_instruction") or "",
            "episode_summary": episode_summary(chunks, plan),
            "initial_plan": plan,
            "timeline": make_timeline(chunks, plan),
            "quality_flags": quality_flags(chunks, plan),
        }
        target = output_dir / f"{task_dir}_{episode_id}.json"
        target.write_text(
            json.dumps(episode, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    print(f"Episodes consolidated: {len(groups)}")
    print(f"Wrote episodes under: {output_dir}")
    print(f"Subtasks per episode distribution: {dict(sorted(subtasks_per_episode.items()))}")


if __name__ == "__main__":
    main()
