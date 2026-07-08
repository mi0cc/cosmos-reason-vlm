#!/usr/bin/env python3
"""Parse Cosmos chunk logs into normalized JSON records."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any


DEFAULT_RAW_DIR = Path("outputs/b1k_annotations/chunk_raw")
DEFAULT_CHUNKS_MANIFEST = Path("outputs/b1k_annotations/chunks_manifest.jsonl")
DEFAULT_OUT_DIR = Path("outputs/b1k_annotations")

REQUIRED_FIELDS = [
    "task_instruction",
    "task_name",
    "task_dir",
    "episode_id",
    "chunk_id",
    "time_range",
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
]

ANSI_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.IGNORECASE | re.DOTALL)
FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.IGNORECASE | re.DOTALL)
OPEN_FENCE_RE = re.compile(r"```(?:json)?\s*(.*)", re.IGNORECASE | re.DOTALL)
FIELD_START_RE = re.compile(r'^\s*"[^"]+"\s*:', re.MULTILINE)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Parse Cosmos raw logs into JSON.")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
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


def strip_log_noise(text: str) -> str:
    return ANSI_RE.sub("", text).replace("\r", "\n")


def trim_to_json_text(text: str) -> str:
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return text.strip()
    return text[start : end + 1].strip()


def trim_to_balanced_json_text(text: str) -> str | None:
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    in_string = False
    escape = False
    for index, char in enumerate(text[start:], start=start):
        if in_string:
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start : index + 1].strip()
    return None


def object_candidates(text: str) -> list[str]:
    candidates: list[str] = []
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", text):
        start = match.start()
        try:
            _, end = decoder.raw_decode(text[start:])
        except json.JSONDecodeError:
            continue
        candidates.append(text[start : start + end])
    return candidates


def extract_candidate_texts(raw_text: str) -> list[str]:
    text = strip_log_noise(raw_text)
    assistant_index = text.rfind("Assistant:")
    if assistant_index != -1:
        segments = [text[assistant_index + len("Assistant:") :]]
    else:
        segments = [text]

    candidates: list[str] = []
    for segment in segments:
        candidates.extend(ANSWER_RE.findall(segment))
        candidates.extend(FENCE_RE.findall(segment))
        candidates.extend(OPEN_FENCE_RE.findall(segment))
        balanced = trim_to_balanced_json_text(segment)
        if balanced:
            candidates.append(balanced)
        candidates.append(trim_to_json_text(segment))
        candidates.extend(object_candidates(segment))
    return candidates


def escape_control_chars_inside_strings(text: str) -> str:
    repaired: list[str] = []
    in_string = False
    escape = False
    for char in text:
        if in_string:
            if escape:
                repaired.append(char)
                escape = False
            elif char == "\\":
                repaired.append(char)
                escape = True
            elif char == '"':
                repaired.append(char)
                in_string = False
            elif char == "\n":
                repaired.append("\\n")
            elif char == "\r":
                repaired.append("\\r")
            elif char == "\t":
                repaired.append("\\t")
            elif ord(char) < 32:
                repaired.append(f"\\u{ord(char):04x}")
            else:
                repaired.append(char)
        else:
            repaired.append(char)
            if char == '"':
                in_string = True
    return "".join(repaired)


def remove_trailing_commas(text: str) -> str:
    return re.sub(r",(\s*[}\]])", r"\1", text)


def insert_missing_field_commas(text: str) -> str:
    lines = text.splitlines()
    repaired: list[str] = []
    for index, line in enumerate(lines):
        current = line.rstrip()
        next_line = lines[index + 1] if index + 1 < len(lines) else ""
        stripped = current.strip()
        if (
            stripped
            and FIELD_START_RE.match(next_line)
            and not stripped.endswith((",", "{", "["))
            and re.search(r'("|\]|\}|-?\d+(?:\.\d+)?|true|false|null)$', stripped)
        ):
            current += ","
        repaired.append(current)
    return "\n".join(repaired)


def replace_python_literals(text: str) -> str:
    repaired: list[str] = []
    in_string = False
    escape = False
    index = 0
    mapping = {"True": "true", "False": "false", "None": "null"}
    while index < len(text):
        char = text[index]
        if in_string:
            repaired.append(char)
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == '"':
                in_string = False
            index += 1
            continue
        if char == '"':
            in_string = True
            repaired.append(char)
            index += 1
            continue
        matched = False
        for source, target in mapping.items():
            if text.startswith(source, index):
                before = text[index - 1] if index > 0 else ""
                after_index = index + len(source)
                after = text[after_index] if after_index < len(text) else ""
                if not (before.isalnum() or before == "_") and not (
                    after.isalnum() or after == "_"
                ):
                    repaired.append(target)
                    index += len(source)
                    matched = True
                    break
        if not matched:
            repaired.append(char)
            index += 1
    return "".join(repaired)


def repair_json_texts(candidate: str) -> list[str]:
    variants = [candidate]
    for repair in (
        remove_trailing_commas,
        insert_missing_field_commas,
        replace_python_literals,
    ):
        for text in list(variants):
            repaired = repair(text)
            if repaired != text:
                variants.append(repaired)
    combined = insert_missing_field_commas(remove_trailing_commas(candidate))
    combined = replace_python_literals(combined)
    if combined not in variants:
        variants.append(combined)
    escaped_variants: list[str] = []
    for text in variants:
        escaped = escape_control_chars_inside_strings(text)
        escaped_variants.append(text)
        if escaped != text:
            escaped_variants.append(escaped)
    deduped: list[str] = []
    seen: set[str] = set()
    for text in escaped_variants:
        if text not in seen:
            seen.add(text)
            deduped.append(text)
    return deduped


def load_candidate(candidate: str) -> tuple[dict[str, Any] | None, str | None]:
    errors: list[str] = []
    for text in repair_json_texts(candidate):
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            errors.append(str(exc))
            continue
        if isinstance(parsed, dict):
            return parsed, None
        errors.append(f"Parsed JSON is {type(parsed).__name__}, not object")
    return None, "; ".join(errors)


def schema_score(parsed: dict[str, Any]) -> int:
    return sum(1 for field in REQUIRED_FIELDS if field in parsed)


def parse_json_from_log(raw_text: str) -> tuple[dict[str, Any] | None, str | None]:
    errors: list[str] = []
    seen: set[str] = set()
    parsed_candidates: list[tuple[int, dict[str, Any]]] = []
    for candidate in extract_candidate_texts(raw_text):
        candidate = trim_to_json_text(candidate)
        if not candidate or candidate in seen:
            continue
        seen.add(candidate)
        parsed, error = load_candidate(candidate)
        if parsed is None:
            if error:
                errors.append(error)
            continue
        parsed_candidates.append((schema_score(parsed), parsed))
    if parsed_candidates:
        parsed_candidates.sort(key=lambda item: item[0], reverse=True)
        best_score, best = parsed_candidates[0]
        if best_score > 0:
            return best, None
        errors.append("Found JSON object, but it did not contain requested schema fields")
    return None, "; ".join(errors[-3:]) if errors else "No JSON object found"


def manifest_by_chunk(chunks_manifest: Path) -> dict[tuple[str, str, int], dict[str, Any]]:
    rows = read_jsonl(chunks_manifest)
    return {
        (str(row["task_dir"]), str(row["episode_id"]), int(row["chunk_id"])): row
        for row in rows
    }


def normalize_record(
    parsed: dict[str, Any] | None,
    manifest_row: dict[str, Any],
    raw_log_path: Path,
    parse_error: str | None,
) -> dict[str, Any]:
    record = dict(parsed or {})
    original_keys = set(record.keys())
    missing_fields = [field for field in REQUIRED_FIELDS if field not in original_keys]

    metadata_defaults = {
        "task_instruction": manifest_row.get("task_instruction"),
        "task_name": manifest_row.get("task_name"),
        "task_dir": manifest_row.get("task_dir"),
        "episode_id": manifest_row.get("episode_id"),
        "chunk_id": manifest_row.get("chunk_id"),
        "time_range": {
            "start_sec": manifest_row.get("start_sec"),
            "end_sec": manifest_row.get("end_sec"),
        },
    }
    default_values = {
        "current_state": "",
        "current_action": "",
        "interaction_intent": "",
        "next_subtask": "",
        "success_condition": "",
        "progress_status": "",
        "dominant_phase": "",
        "key_event": None,
        "subtask_boundary": "",
        "visible_objects": [],
        "evidence": "",
        "confidence": None,
    }
    for field, value in metadata_defaults.items():
        record.setdefault(field, value)
    for field, value in default_values.items():
        record.setdefault(field, value)

    if not isinstance(record.get("time_range"), dict):
        record["time_range"] = metadata_defaults["time_range"]
        if "time_range" not in missing_fields:
            missing_fields.append("time_range")
    else:
        record["time_range"].setdefault("start_sec", manifest_row.get("start_sec"))
        record["time_range"].setdefault("end_sec", manifest_row.get("end_sec"))

    if not isinstance(record.get("visible_objects"), list):
        record["visible_objects"] = []
        if "visible_objects" not in missing_fields:
            missing_fields.append("visible_objects")

    record["start_sec"] = manifest_row.get("start_sec")
    record["end_sec"] = manifest_row.get("end_sec")
    record["chunk_path"] = manifest_row.get("chunk_path")
    record["raw_log_path"] = str(raw_log_path)
    record["parse_status"] = "success" if parsed is not None else "failed"
    record["parse_error"] = parse_error
    record["missing_fields"] = sorted(set(missing_fields))
    return record


def output_path(out_dir: Path, manifest_row: dict[str, Any]) -> Path:
    episode_key = f"{manifest_row['task_dir']}_{manifest_row['episode_id']}"
    return (
        out_dir
        / "chunk_json"
        / episode_key
        / f"chunk_{int(manifest_row['chunk_id']):03d}.json"
    )


def raw_log_path(raw_dir: Path, manifest_row: dict[str, Any]) -> Path:
    episode_key = f"{manifest_row['task_dir']}_{manifest_row['episode_id']}"
    return raw_dir / episode_key / f"chunk_{int(manifest_row['chunk_id']):03d}.log"


def main() -> None:
    args = parse_args()
    raw_dir = args.raw_dir.expanduser().resolve()
    chunks_manifest = args.chunks_manifest.expanduser().resolve()
    out_dir = args.out_dir.expanduser().resolve()

    rows = read_jsonl(chunks_manifest)
    successes = 0
    failures = 0
    for row in rows:
        log_path = raw_log_path(raw_dir, row)
        parsed = None
        parse_error = None
        if log_path.exists():
            raw_text = log_path.read_text(encoding="utf-8", errors="replace")
            parsed, parse_error = parse_json_from_log(raw_text)
        else:
            parse_error = f"Raw log not found: {log_path}"
        record = normalize_record(parsed, row, log_path, parse_error)
        target = output_path(out_dir, row)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(record, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        if record["parse_status"] == "success":
            successes += 1
        else:
            failures += 1

    print(f"Chunks parsed: {len(rows)}")
    print(f"Parse successes: {successes}")
    print(f"Parse failures: {failures}")
    print(f"Wrote parsed JSON under: {out_dir / 'chunk_json'}")


if __name__ == "__main__":
    main()
