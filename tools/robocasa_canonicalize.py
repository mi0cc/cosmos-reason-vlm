#!/usr/bin/env python3
"""Canonicalize RoboCasa parsed chunks into task-level temporal subtasks."""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any


DEFAULT_CHUNK_JSON_DIR = Path("outputs/robocasa_annotations/chunk_json")
DEFAULT_CHUNKS_MANIFEST = Path("outputs/robocasa_annotations/chunks_manifest.jsonl")
DEFAULT_MANIFEST = Path("outputs/robocasa_annotations/manifest.jsonl")
DEFAULT_OUT_DIR = Path("outputs/robocasa_annotations")

TASK_PRIORS: dict[str, list[str]] = {
    "PnPCounterToSink": ["approach object", "grasp object", "transport to sink", "place in sink"],
    "PnPCounterToStove": ["approach object", "grasp object", "transport to stove", "place on stove"],
    "PnPCounterToMicrowave": ["approach object", "grasp object", "transport to microwave", "place in microwave"],
    "PnPCounterToCab": ["approach object", "grasp object", "transport to cabinet", "place in cabinet"],
    "PnPCabToCounter": ["approach cabinet", "grasp object from cabinet", "transport to counter", "place on counter"],
    "PnPMicrowaveToCounter": ["approach microwave", "grasp object from microwave", "transport to counter", "place on counter"],
    "PnPSinkToCounter": ["approach sink", "grasp object from sink", "transport to counter", "place on counter"],
    "PnPStoveToCounter": ["approach stove", "grasp object from stove", "transport to counter", "place on counter"],
    "TurnOnStove": ["approach stove knob", "grasp knob", "turn knob on"],
    "TurnOffStove": ["approach stove knob", "grasp knob", "turn knob off"],
    "TurnOnSinkFaucet": ["approach faucet", "grasp faucet handle", "turn on faucet"],
    "TurnOffSinkFaucet": ["approach faucet", "grasp faucet handle", "turn off faucet"],
    "TurnSinkSpout": ["approach spout", "grasp spout", "rotate spout"],
    "TurnOnMicrowave": ["approach microwave", "interact with control", "turn on microwave"],
    "TurnOffMicrowave": ["approach microwave", "interact with control", "turn off microwave"],
    "OpenDrawer": ["approach drawer handle", "grasp handle", "pull drawer open"],
    "CloseDrawer": ["approach drawer", "contact drawer", "push drawer closed"],
    "OpenSingleDoor": ["approach door handle", "grasp handle", "pull door open"],
    "CloseSingleDoor": ["approach door", "contact door", "push door closed"],
    "OpenDoubleDoor": ["approach door handle", "grasp handle", "pull door open"],
    "CloseDoubleDoor": ["approach door", "contact door", "push door closed"],
    "CoffeePressButton": ["approach coffee machine", "locate button", "press button"],
    "CoffeeServeMug": ["approach mug", "grasp mug", "transport mug", "place mug"],
    "CoffeeSetupMug": ["approach mug", "grasp mug", "transport to coffee machine", "place under dispenser"],
}

STOPWORDS = {
    "a",
    "an",
    "and",
    "from",
    "into",
    "of",
    "the",
    "to",
    "under",
    "with",
}

KEYWORD_ALIASES: dict[str, set[str]] = {
    "approach": {"approach", "move", "reach", "toward", "towards", "near", "position", "align"},
    "cabinet": {"cabinet", "cab", "door", "shelf"},
    "close": {"close", "closed", "closing", "shut", "push"},
    "closed": {"close", "closed", "closing", "shut", "push"},
    "coffee": {"coffee", "machine", "dispenser"},
    "contact": {"contact", "touch", "push", "press"},
    "control": {"control", "button", "switch", "panel"},
    "counter": {"counter", "plate", "surface"},
    "dispenser": {"dispenser", "spout", "coffee"},
    "drawer": {"drawer", "handle"},
    "faucet": {"faucet", "tap", "handle", "sink"},
    "grasp": {"grasp", "grab", "pick", "pick up", "pickup", "hold", "secure", "close gripper", "closing gripper"},
    "handle": {"handle", "grip", "grasp", "pull"},
    "interact": {"interact", "press", "touch", "activate", "toggle"},
    "knob": {"knob", "dial", "handle"},
    "locate": {"locate", "find", "identify", "align", "position"},
    "microwave": {"microwave", "door", "control", "button"},
    "mug": {"mug", "cup"},
    "object": {"object", "item", "food", "fruit", "vegetable", "apple", "lime", "mug", "cup"},
    "off": {"off", "deactivate", "turn off", "turned off", "switch off", "stop", "disable"},
    "on": {"on", "activate", "turn on", "turned on", "switch on", "start", "enable"},
    "open": {"open", "opened", "opening", "pull"},
    "place": {"place", "put", "release", "drop", "deposit", "set", "insert", "load"},
    "press": {"press", "push", "activate", "button"},
    "pull": {"pull", "open", "draw"},
    "push": {"push", "close", "shut", "press"},
    "rotate": {"rotate", "turn", "twist", "swing"},
    "sink": {"sink", "basin"},
    "spout": {"spout", "faucet", "tap"},
    "stove": {"stove", "burner", "knob"},
    "transport": {"transport", "move", "carry", "transfer", "bring", "lift", "toward", "towards"},
    "turn": {"turn", "rotate", "twist", "toggle", "switch", "activate", "deactivate"},
}

VLM_FIELDS = [
    "current_state",
    "current_action",
    "interaction_intent",
    "next_subtask",
    "success_condition",
    "progress_status",
    "dominant_phase",
    "key_event",
    "subtask_boundary",
    "visible_objects",
    "evidence",
    "confidence",
    "parse_status",
    "missing_fields",
    "parse_error",
    "raw_log_path",
    "time_range",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Canonicalize RoboCasa chunk annotations.")
    parser.add_argument("--chunk-json-dir", type=Path, default=DEFAULT_CHUNK_JSON_DIR)
    parser.add_argument("--chunks-manifest", type=Path, default=DEFAULT_CHUNKS_MANIFEST)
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


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def normalize(text: Any) -> str:
    if not isinstance(text, str):
        if isinstance(text, list):
            text = " ".join(str(item) for item in text)
        else:
            return ""
    text = text.lower().replace("'", "'")
    text = re.sub(r"[^a-z0-9' ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def tokens(text: str) -> list[str]:
    return [token for token in normalize(text).split() if token and token not in STOPWORDS]


def contains_phrase(text: str, phrase: str) -> bool:
    phrase = normalize(phrase)
    if not phrase:
        return False
    if " " not in phrase:
        return phrase in text.split()
    return f" {phrase} " in f" {text} "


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


def episode_output_name(episode_id: str) -> str:
    return f"{episode_id}.json"


def load_chunk_json(chunk_json_dir: Path, row: dict[str, Any]) -> dict[str, Any]:
    index = chunk_index(row)
    task_name = str(row.get("task_name") or row.get("task_dir") or "")
    episode_id = str(row["episode_id"])
    candidates = [
        chunk_json_dir / episode_id / f"chunk_{index:03d}.json",
        chunk_json_dir / f"{task_name}_{episode_id}" / f"chunk_{index:03d}.json",
    ]
    for path in candidates:
        if path.exists():
            return read_json(path)
    return {
        "parse_status": "failed",
        "missing_fields": ["parsed_chunk_json"],
        "parse_error": f"Missing parsed chunk JSON: {candidates[0]}",
    }


def label_keyword_groups(label: str) -> list[set[str]]:
    groups: list[set[str]] = []
    for token in tokens(label):
        groups.append(KEYWORD_ALIASES.get(token, {token}))
    return groups


def weighted_chunk_text(chunk: dict[str, Any]) -> tuple[str, str]:
    primary = " ".join(
        normalize(chunk.get(field))
        for field in ("current_action", "interaction_intent")
    )
    secondary = normalize(chunk.get("next_subtask"))
    return primary, secondary


def score_text_against_label(text: str, label: str) -> float:
    groups = label_keyword_groups(label)
    if not groups:
        return 0.0
    hits = 0.0
    for group in groups:
        if any(contains_phrase(text, keyword) for keyword in group):
            hits += 1.0
    phrase_bonus = 0.25 if contains_phrase(text, label) else 0.0
    return (hits / len(groups)) + phrase_bonus


def score_chunk_for_subtask(chunk: dict[str, Any], label: str) -> float:
    primary, secondary = weighted_chunk_text(chunk)
    raw_score = 0.75 * score_text_against_label(primary, label)
    raw_score += 0.25 * score_text_against_label(secondary, label)
    return min(raw_score, 1.0)


def score_candidates(chunk: dict[str, Any], canonical_plan: list[str]) -> list[float]:
    return [score_chunk_for_subtask(chunk, label) for label in canonical_plan]


def monotonic_assignments(score_rows: list[list[float]]) -> list[int]:
    assignments: list[int] = []
    previous = 0
    for scores in score_rows:
        if not scores:
            assignments.append(previous)
            continue
        if not assignments:
            assignments.append(0)
            continue
        start = previous
        candidate_ids = range(start, len(scores))
        best_id = max(candidate_ids, key=lambda idx: (scores[idx], -idx))
        if scores[best_id] <= 0.0:
            best_id = previous
        if best_id > previous + 1:
            best_id = previous + 1
        previous = best_id
        assignments.append(best_id)
    return assignments


def vlm_value(chunk: dict[str, Any], field: str) -> Any:
    if field in chunk:
        return chunk[field]
    if field in {"visible_objects", "missing_fields"}:
        return []
    if field == "key_event":
        return None
    return ""


def build_timeline_entry(
    row: dict[str, Any],
    chunk: dict[str, Any],
    active_subtask_id: int,
    active_subtask: str,
    score: float,
) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "chunk_id": stable_chunk_id(row),
        "chunk_index": chunk_index(row),
        "video_path": row.get("chunk_path") or row.get("video_path"),
        "start_sec": row.get("start_sec"),
        "end_sec": row.get("end_sec"),
        "active_subtask_id": active_subtask_id,
        "active_subtask": active_subtask,
        "score": round(score, 6),
    }
    for field in VLM_FIELDS:
        entry[f"vlm_{field}"] = vlm_value(chunk, field)
    return entry


def group_chunks(rows: list[dict[str, Any]]) -> dict[tuple[str, str], list[dict[str, Any]]]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[manifest_key(row)].append(row)
    for group_rows in groups.values():
        group_rows.sort(key=lambda row: (float(row.get("start_sec") or 0.0), chunk_index(row)))
    return groups


def manifest_lookup(rows: list[dict[str, Any]]) -> dict[tuple[str, str], dict[str, Any]]:
    return {manifest_key(row): row for row in rows}


def build_episode(
    key: tuple[str, str],
    rows: list[dict[str, Any]],
    metadata: dict[str, Any],
    chunk_json_dir: Path,
) -> dict[str, Any]:
    task_name, episode_id = key
    if task_name not in TASK_PRIORS:
        raise KeyError(f"No RoboCasa task prior for task_name={task_name!r}")
    canonical_plan = TASK_PRIORS[task_name]
    chunks = [load_chunk_json(chunk_json_dir, row) for row in rows]
    score_rows = [score_candidates(chunk, canonical_plan) for chunk in chunks]
    assignments = monotonic_assignments(score_rows)
    timeline = [
        build_timeline_entry(
            row,
            chunk,
            active_id,
            canonical_plan[active_id],
            score_rows[index][active_id] if score_rows[index] else 0.0,
        )
        for index, (row, chunk, active_id) in enumerate(zip(rows, chunks, assignments, strict=True))
    ]
    return {
        "episode_id": episode_id,
        "task_name": task_name,
        "task_instruction": metadata.get("task_instruction") or rows[0].get("task_instruction") or "",
        "canonical_plan": canonical_plan,
        "timeline": timeline,
    }


def main() -> None:
    args = parse_args()
    chunk_json_dir = args.chunk_json_dir.expanduser().resolve()
    chunks_manifest = args.chunks_manifest.expanduser().resolve()
    manifest = args.manifest.expanduser().resolve()
    out_dir = args.out_dir.expanduser().resolve()
    output_dir = out_dir / "episodes_canonical"
    output_dir.mkdir(parents=True, exist_ok=True)

    chunk_groups = group_chunks(read_jsonl(chunks_manifest))
    metadata_by_episode = manifest_lookup(read_jsonl(manifest))

    written = 0
    total_chunks = 0
    for key, rows in sorted(chunk_groups.items()):
        episode = build_episode(key, rows, metadata_by_episode.get(key, {}), chunk_json_dir)
        _, episode_id = key
        write_json(output_dir / episode_output_name(episode_id), episode)
        written += 1
        total_chunks += len(rows)

    print(f"Episodes canonicalized: {written}")
    print(f"Chunks canonicalized: {total_chunks}")
    print(f"Wrote canonical episodes under: {output_dir}")


if __name__ == "__main__":
    main()
