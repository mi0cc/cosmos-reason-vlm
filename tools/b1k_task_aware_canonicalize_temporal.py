#!/usr/bin/env python3
"""Build task-aware temporal canonical annotations directly from parsed chunks."""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any


DEFAULT_CHUNK_JSON_DIR = Path("outputs/b1k_annotations/chunk_json")
DEFAULT_CHUNKS_MANIFEST = Path("outputs/b1k_annotations/chunks_manifest.jsonl")
DEFAULT_MANIFEST = Path("outputs/b1k_annotations/pilot_manifest.jsonl")
DEFAULT_OUT_DIR = Path("outputs/b1k_annotations")

ACTION_KEYWORDS = {
    "approach": {"approach", "move", "reach", "toward", "towards", "position", "align", "near"},
    "search": {"search", "locate", "identify", "look", "find", "scan", "approach", "move"},
    "grasp": {"grasp", "pick", "pickup", "pick up", "hold", "lift", "grab", "secure", "close gripper"},
    "place": {"place", "put", "release", "drop", "deposit", "insert", "load"},
    "activate": {"press", "toggle", "turn on", "activate", "start", "button", "switch", "control"},
    "close": {"close", "shut"},
    "open": {"open", "pull"},
    "align": {"align", "position", "adjust", "orient"},
    "attach": {"attach", "mount", "secure", "fasten", "connect"},
    "verify": {"verify", "check", "confirm", "stable", "attached", "secured"},
    "cut": {"cut", "chop", "slice", "dice", "press down"},
}


TASK_PRIORS: dict[str, list[dict[str, Any]]] = {
    "task-0000": [
        {"subtask_id": 1, "subtask": "approach radio", "actions": {"approach"}, "objects": {"radio", "red and white object", "device"}},
        {"subtask_id": 2, "subtask": "grasp or contact radio", "actions": {"grasp"}, "objects": {"radio", "red and white object", "device"}},
        {"subtask_id": 3, "subtask": "turn on radio", "actions": {"activate"}, "objects": {"radio", "button", "switch", "light", "device"}},
    ],
    "task-0001": [
        {"subtask_id": 1, "subtask": "prepare or grasp trash bin", "actions": {"grasp", "approach"}, "objects": {"bin", "bucket", "trash can", "container"}},
        {"subtask_id": 2, "subtask": "search for first trash item", "actions": {"search", "approach"}, "objects": {"trash", "cup", "can", "bottle", "object"}},
        {"subtask_id": 3, "subtask": "pick up first trash item", "actions": {"grasp"}, "objects": {"trash", "cup", "can", "bottle", "object"}},
        {"subtask_id": 4, "subtask": "place first trash item into bin", "actions": {"place"}, "objects": {"bin", "bucket", "trash can", "container"}},
        {"subtask_id": 5, "subtask": "search for second trash item", "actions": {"search", "approach"}, "objects": {"trash", "cup", "can", "bottle", "object"}},
        {"subtask_id": 6, "subtask": "pick up second trash item", "actions": {"grasp"}, "objects": {"trash", "cup", "can", "bottle", "object"}},
        {"subtask_id": 7, "subtask": "place second trash item into bin", "actions": {"place"}, "objects": {"bin", "bucket", "trash can", "container"}},
        {"subtask_id": 8, "subtask": "search for third trash item", "actions": {"search", "approach"}, "objects": {"trash", "cup", "can", "bottle", "object"}},
        {"subtask_id": 9, "subtask": "pick up third trash item", "actions": {"grasp"}, "objects": {"trash", "cup", "can", "bottle", "object"}},
        {"subtask_id": 10, "subtask": "place third trash item into bin", "actions": {"place"}, "objects": {"bin", "bucket", "trash can", "container"}},
    ],
    "task-0032": [
        {"subtask_id": 1, "subtask": "approach baseball cap", "actions": {"approach"}, "objects": {"baseball cap", "cap"}},
        {"subtask_id": 2, "subtask": "grasp baseball cap", "actions": {"grasp"}, "objects": {"baseball cap", "cap"}},
        {"subtask_id": 3, "subtask": "open washing machine door", "actions": {"open"}, "objects": {"washing machine", "door", "drum"}},
        {"subtask_id": 4, "subtask": "place baseball cap in washing machine", "actions": {"place"}, "objects": {"baseball cap", "cap", "washing machine", "drum"}},
        {"subtask_id": 5, "subtask": "close washing machine door if visible", "actions": {"close"}, "objects": {"washing machine", "door"}},
        {"subtask_id": 6, "subtask": "start washing machine", "actions": {"activate"}, "objects": {"washing machine", "button", "control", "cycle"}},
    ],
    "task-0035": [
        {"subtask_id": 1, "subtask": "approach camera", "actions": {"approach"}, "objects": {"camera"}},
        {"subtask_id": 2, "subtask": "grasp camera", "actions": {"grasp"}, "objects": {"camera"}},
        {"subtask_id": 3, "subtask": "approach tripod", "actions": {"approach"}, "objects": {"tripod", "mounting head", "mount"}},
        {"subtask_id": 4, "subtask": "align camera with tripod", "actions": {"align"}, "objects": {"camera", "tripod", "mounting head", "mount"}},
        {"subtask_id": 5, "subtask": "attach camera to tripod", "actions": {"attach"}, "objects": {"camera", "tripod", "mount"}},
        {"subtask_id": 6, "subtask": "verify attachment", "actions": {"verify"}, "objects": {"camera", "tripod", "attached", "secure"}},
    ],
    "task-0042": [
        {"subtask_id": 1, "subtask": "grasp knife", "actions": {"grasp"}, "objects": {"knife"}},
        {"subtask_id": 2, "subtask": "grasp onion", "actions": {"grasp"}, "objects": {"onion", "pink object"}},
        {"subtask_id": 3, "subtask": "place onion on cutting board", "actions": {"place"}, "objects": {"onion", "cutting board", "board"}},
        {"subtask_id": 4, "subtask": "position knife over onion", "actions": {"approach", "align"}, "objects": {"knife", "onion", "cutting board", "board"}},
        {"subtask_id": 5, "subtask": "chop onion", "actions": {"cut"}, "objects": {"knife", "onion", "cut", "chop", "slice"}},
    ],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build task-aware temporal canonical B1K annotations.")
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
        return ""
    text = text.lower().replace("’", "'")
    text = re.sub(r"[^a-z0-9' ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def contains_phrase(text: str, phrase: str) -> bool:
    phrase = normalize(phrase)
    return bool(phrase) and phrase in text


def keyword_hits(text: str, keywords: set[str]) -> int:
    return sum(1 for keyword in keywords if contains_phrase(text, keyword))


def weighted_text(chunk: dict[str, Any]) -> tuple[str, str]:
    evidence = " ".join(
        normalize(chunk.get(field))
        for field in ("current_state", "current_action", "interaction_intent", "dominant_phase")
    )
    speculative = " ".join(
        normalize(chunk.get(field))
        for field in ("next_subtask", "success_condition", "evidence")
    )
    return evidence, speculative


def action_score(text: str, actions: set[str]) -> float:
    score = 0.0
    for action in actions:
        score += 1.0 * keyword_hits(text, ACTION_KEYWORDS.get(action, {action}))
    return score


def score_chunk_for_prior(chunk: dict[str, Any], prior_item: dict[str, Any]) -> float:
    evidence, speculative = weighted_text(chunk)
    score = 0.0
    score += 2.0 * action_score(evidence, set(prior_item["actions"]))
    score += 1.0 * keyword_hits(evidence, set(prior_item["objects"]))
    score += 0.75 * action_score(speculative, set(prior_item["actions"]))
    score += 0.35 * keyword_hits(speculative, set(prior_item["objects"]))

    label = normalize(prior_item["subtask"])
    label_tokens = set(label.split())
    evidence_tokens = set(evidence.split())
    speculative_tokens = set(speculative.split())
    if label_tokens:
        score += 0.5 * len(label_tokens & evidence_tokens) / len(label_tokens)
        score += 0.2 * len(label_tokens & speculative_tokens) / len(label_tokens)

    phase = normalize(chunk.get("dominant_phase"))
    if phase == "approach" and "approach" in prior_item["actions"]:
        score += 1.0
    if phase == "manipulation" and prior_item["actions"] & {"grasp", "place", "activate", "attach", "cut"}:
        score += 0.8
    if phase == "placement" and "place" in prior_item["actions"]:
        score += 1.0
    if phase == "verification" and "verify" in prior_item["actions"]:
        score += 1.0
    return score


def score_candidates(chunk: dict[str, Any], prior: list[dict[str, Any]]) -> list[tuple[int, float]]:
    return [
        (int(item["subtask_id"]), score_chunk_for_prior(chunk, item))
        for item in prior
    ]


def best_candidate(
    chunk: dict[str, Any],
    prior: list[dict[str, Any]],
    previous_id: int | None,
) -> int | None:
    if chunk.get("parse_status") != "success":
        return previous_id
    scores = score_candidates(chunk, prior)
    if not scores:
        return previous_id
    scores.sort(key=lambda pair: pair[1], reverse=True)
    best_id, best_score = scores[0]
    if best_score <= 0:
        return previous_id
    if previous_id is None:
        return best_id

    if best_id < previous_id:
        boundary = normalize(chunk.get("subtask_boundary"))
        strong_backward = chunk.get("key_event") is True and boundary == "start" and best_score >= 5.0
        return best_id if strong_backward else previous_id
    if best_id > previous_id + 1:
        return previous_id + 1
    return best_id


def enforce_progress_for_repeated_trash(assignments: list[int | None], chunks: list[dict[str, Any]]) -> list[int | None]:
    """Spread trash chunks across repeated search/pick/place phases when evidence supports it."""
    repaired: list[int | None] = []
    current_cycle_start = 2
    current = 1
    for assignment, chunk in zip(assignments, chunks, strict=True):
        text = " ".join(weighted_text(chunk))
        is_place = action_score(text, {"place"}) > 0 or any(word in text for word in ("bin", "bucket", "trash can"))
        is_pick = action_score(text, {"grasp"}) > 0
        is_search = action_score(text, {"search", "approach"}) > 0
        if current < 2 and (is_search or is_pick):
            current = 2
        if is_place and current in {2, 3}:
            current = current_cycle_start + 2
        elif is_pick and current in {2, 4, 5, 7, 8}:
            current = current_cycle_start + 1
        elif is_search and current in {4, 7}:
            current_cycle_start = min(8, current + 1)
            current = current_cycle_start
        elif assignment is not None and assignment > current:
            current = min(assignment, current + 1)
            if current in {2, 5, 8}:
                current_cycle_start = current
        repaired.append(current)
    return repaired


def score_matrix(chunks: list[dict[str, Any]], prior: list[dict[str, Any]]) -> list[list[float]]:
    return [
        [score_chunk_for_prior(chunk, item) for item in prior]
        for chunk in chunks
    ]


def anchor_for_subtask(
    matrix: list[list[float]],
    subtask_index: int,
    previous_anchor: int,
    total_subtasks: int,
) -> tuple[int, bool]:
    total_chunks = len(matrix)
    expected = round(subtask_index * total_chunks / total_subtasks)
    min_span = max(1, total_chunks // max(1, total_subtasks * 4))
    search_start = max(previous_anchor + 1, expected - min_span)
    threshold = 2.5
    best_index: int | None = None
    best_margin = -999.0
    for index in range(search_start, total_chunks):
        target_score = matrix[index][subtask_index]
        previous_score = matrix[index][subtask_index - 1] if subtask_index > 0 else 0.0
        margin = target_score - previous_score
        if target_score >= threshold and margin >= -0.25:
            best_index = index
            break
        if target_score >= 1.5 and margin > best_margin:
            best_index = index
            best_margin = margin
    if best_index is not None:
        return best_index, False
    return min(max(previous_anchor + 1, expected), total_chunks - 1), True


def map_chunks_to_prior(
    task_dir: str,
    chunks: list[dict[str, Any]],
    prior: list[dict[str, Any]],
) -> tuple[list[int | None], bool]:
    if not chunks or not prior:
        return [], False
    matrix = score_matrix(chunks, prior)
    anchors = [0]
    fallback_used = False
    for subtask_index in range(1, len(prior)):
        anchor, used_fallback = anchor_for_subtask(
            matrix,
            subtask_index,
            anchors[-1],
            len(prior),
        )
        fallback_used = fallback_used or used_fallback
        if anchor <= anchors[-1]:
            anchor = min(len(chunks) - 1, anchors[-1] + 1)
            fallback_used = True
        anchors.append(anchor)

    assignments: list[int | None] = []
    current_subtask_index = 0
    for index in range(len(chunks)):
        while (
            current_subtask_index + 1 < len(anchors)
            and index >= anchors[current_subtask_index + 1]
        ):
            current_subtask_index += 1
        assignments.append(int(prior[current_subtask_index]["subtask_id"]))
    return assignments, fallback_used


def phase_for_assignment(index: int, assignments: list[int | None], chunk: dict[str, Any]) -> str:
    boundary = normalize(chunk.get("subtask_boundary"))
    if boundary in {"start", "middle", "end", "uncertain"}:
        return boundary
    subtask_id = assignments[index]
    if subtask_id is None:
        return "uncertain"
    same = [idx for idx, value in enumerate(assignments) if value == subtask_id]
    if not same:
        return "uncertain"
    if index == same[0]:
        return "start"
    if index == same[-1]:
        return "end"
    return "middle"


def remaining_plan(prior: list[dict[str, Any]], active_subtask_id: int | None) -> list[str]:
    return [
        str(item["subtask"])
        for item in prior
        if active_subtask_id is None or int(item["subtask_id"]) >= active_subtask_id
    ]


def build_observed_plan(
    prior: list[dict[str, Any]],
    manifest_rows: list[dict[str, Any]],
    assignments: list[int | None],
) -> list[dict[str, Any]]:
    observed_plan: list[dict[str, Any]] = []
    for item in prior:
        subtask_id = int(item["subtask_id"])
        rows = [
            row
            for row, assignment in zip(manifest_rows, assignments, strict=True)
            if assignment == subtask_id
        ]
        if rows:
            start_row = min(rows, key=lambda row: (float(row.get("start_sec") or 0), int(row.get("chunk_id") or 0)))
            end_row = max(rows, key=lambda row: (float(row.get("end_sec") or 0), int(row.get("chunk_id") or 0)))
            observed_plan.append(
                {
                    "subtask_id": subtask_id,
                    "subtask": item["subtask"],
                    "observed": True,
                    "start_sec": start_row.get("start_sec"),
                    "end_sec": end_row.get("end_sec"),
                    "start_chunk_id": start_row.get("chunk_id"),
                    "end_chunk_id": end_row.get("chunk_id"),
                    "supporting_chunks": [row.get("chunk_id") for row in rows],
                },
            )
        else:
            observed_plan.append(
                {
                    "subtask_id": subtask_id,
                    "subtask": item["subtask"],
                    "observed": False,
                    "start_sec": None,
                    "end_sec": None,
                    "start_chunk_id": None,
                    "end_chunk_id": None,
                    "supporting_chunks": [],
                },
            )
    return observed_plan


def build_timeline(
    prior: list[dict[str, Any]],
    manifest_rows: list[dict[str, Any]],
    chunks: list[dict[str, Any]],
    assignments: list[int | None],
) -> list[dict[str, Any]]:
    label_by_id = {int(item["subtask_id"]): str(item["subtask"]) for item in prior}
    timeline: list[dict[str, Any]] = []
    for index, (manifest_row, chunk, active_id) in enumerate(zip(manifest_rows, chunks, assignments, strict=True)):
        timeline.append(
            {
                "chunk_id": manifest_row.get("chunk_id"),
                "chunk_path": manifest_row.get("chunk_path"),
                "start_sec": manifest_row.get("start_sec"),
                "end_sec": manifest_row.get("end_sec"),
                "active_subtask_id": active_id,
                "active_subtask": label_by_id.get(active_id, "") if active_id is not None else "",
                "subtask_phase": phase_for_assignment(index, assignments, chunk),
                "current_state": chunk.get("current_state") or "",
                "current_action": chunk.get("current_action") or "",
                "interaction_intent": chunk.get("interaction_intent") or "",
                "raw_next_subtask": chunk.get("next_subtask") or "",
                "success_condition": chunk.get("success_condition") or "",
                "progress_status": chunk.get("progress_status") or "",
                "dominant_phase": chunk.get("dominant_phase") or "",
                "key_event": chunk.get("key_event"),
                "subtask_boundary": chunk.get("subtask_boundary") or "",
                "confidence": chunk.get("confidence"),
                "parse_status": chunk.get("parse_status") or "failed",
                "missing_fields": chunk.get("missing_fields") or [],
                "remaining_plan": remaining_plan(prior, active_id),
            },
        )
    return timeline


def as_float(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return None
    return None


def quality_flags(task_dir: str, observed_plan: list[dict[str, Any]], timeline: list[dict[str, Any]]) -> list[str]:
    flags: list[str] = []
    if any(row.get("parse_status") == "failed" for row in timeline):
        flags.append("failed_parse_chunks_preserved")
    if any(row.get("active_subtask_id") is None for row in timeline):
        flags.append("null_active_subtask_id")
    observed_ids = [int(item["subtask_id"]) for item in observed_plan if item.get("observed")]
    if any(curr < prev for prev, curr in zip(observed_ids, observed_ids[1:])):
        flags.append("observed_plan_order_violation")
    if len(observed_ids) <= 1:
        flags.append("only_1_observed_canonical_subtask")
    low_conf = [
        row
        for row in timeline
        if as_float(row.get("confidence")) is not None and as_float(row.get("confidence")) < 0.5
    ]
    if timeline and len(low_conf) / len(timeline) >= 0.2:
        flags.append("many_low_confidence_chunks")
    failed = [row for row in timeline if row.get("parse_status") == "failed"]
    if timeline and len(failed) / len(timeline) >= 0.2:
        flags.append("many_failed_parse_chunks")
    if task_dir == "task-0001":
        observed_places = {4, 7, 10} & set(observed_ids)
        if len(observed_places) < 3:
            flags.append("trash_item_count_uncertain")
    return flags


def chunk_groups(path: Path) -> dict[tuple[str, str], list[dict[str, Any]]]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in read_jsonl(path):
        groups[(str(row["task_dir"]), str(row["episode_id"]))].append(row)
    for rows in groups.values():
        rows.sort(key=lambda row: (float(row.get("start_sec") or 0), int(row.get("chunk_id") or 0)))
    return groups


def pilot_manifest(path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    return {
        (str(row["task_dir"]), str(row["episode_id"])): row
        for row in read_jsonl(path)
    }


def load_chunk(chunk_json_dir: Path, row: dict[str, Any]) -> dict[str, Any]:
    episode_key = f"{row['task_dir']}_{row['episode_id']}"
    path = chunk_json_dir / episode_key / f"chunk_{int(row['chunk_id']):03d}.json"
    if path.exists():
        return read_json(path)
    return {
        "parse_status": "failed",
        "missing_fields": ["parsed_chunk_json"],
        "parse_error": f"Missing parsed chunk JSON: {path}",
    }


def build_episode(
    task_dir: str,
    episode_id: str,
    rows: list[dict[str, Any]],
    metadata: dict[str, Any],
    chunk_json_dir: Path,
) -> dict[str, Any]:
    prior = TASK_PRIORS[task_dir]
    chunks = [load_chunk(chunk_json_dir, row) for row in rows]
    assignments, fallback_used = map_chunks_to_prior(task_dir, chunks, prior)
    observed_plan = build_observed_plan(prior, rows, assignments)
    timeline = build_timeline(prior, rows, chunks, assignments)
    flags = quality_flags(task_dir, observed_plan, timeline)
    if fallback_used and "temporal_prior_fallback_used" not in flags:
        flags.append("temporal_prior_fallback_used")
    return {
        "episode_id": episode_id,
        "task_dir": task_dir,
        "task_name": metadata.get("task_name") or rows[0].get("task_name") or "",
        "task_instruction": metadata.get("task_instruction") or rows[0].get("task_instruction") or "",
        "video_path": metadata.get("video_path") or rows[0].get("video_path"),
        "robot_state_path": metadata.get("robot_state_path"),
        "canonicalization_design": "task_plan_prior is fixed per pilot task; observed_canonical_plan includes all prior subtasks with observed=false when no chunk maps to that subtask.",
        "task_plan_prior": [
            {"subtask_id": int(item["subtask_id"]), "subtask": str(item["subtask"])}
            for item in prior
        ],
        "observed_canonical_plan": observed_plan,
        "timeline": timeline,
        "temporal_quality_flags": flags,
    }


def main() -> None:
    args = parse_args()
    chunk_json_dir = args.chunk_json_dir.expanduser().resolve()
    chunks_manifest = args.chunks_manifest.expanduser().resolve()
    manifest = args.manifest.expanduser().resolve()
    out_dir = args.out_dir.expanduser().resolve()
    output_dir = out_dir / "episodes_temporal_v2"
    output_dir.mkdir(parents=True, exist_ok=True)

    groups = chunk_groups(chunks_manifest)
    metadata = pilot_manifest(manifest)
    written = 0
    total_chunks = 0
    for (task_dir, episode_id), rows in sorted(groups.items()):
        if task_dir not in TASK_PRIORS:
            continue
        episode = build_episode(task_dir, episode_id, rows, metadata.get((task_dir, episode_id), {}), chunk_json_dir)
        write_json(output_dir / f"{task_dir}_{episode_id}.json", episode)
        written += 1
        total_chunks += len(rows)

    print(f"Episodes temporalized v2: {written}")
    print(f"Chunks preserved: {total_chunks}")
    print(f"Wrote temporal v2 episodes under: {output_dir}")


if __name__ == "__main__":
    main()
