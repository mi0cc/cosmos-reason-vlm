#!/usr/bin/env python3
"""Generate quality reports for B1K parsed annotations and training data."""

from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
from collections import Counter
from pathlib import Path
from typing import Any


DEFAULT_CHUNK_JSON_DIR = Path("outputs/b1k_annotations/chunk_json")
DEFAULT_EPISODES_DIR = Path("outputs/b1k_annotations/episodes")
DEFAULT_TRAIN_DIR = Path("outputs/b1k_annotations/train")
DEFAULT_OUT_DIR = Path("outputs/b1k_annotations")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build B1K annotation quality report.")
    parser.add_argument("--chunk-json-dir", type=Path, default=DEFAULT_CHUNK_JSON_DIR)
    parser.add_argument("--episodes-dir", type=Path, default=DEFAULT_EPISODES_DIR)
    parser.add_argument("--train-dir", type=Path, default=DEFAULT_TRAIN_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--sample-size", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1234)
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_jsons(root: Path) -> list[dict[str, Any]]:
    return [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(root.glob("**/*.json"))
    ]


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


def summarize(chunk_rows: list[dict[str, Any]], episode_rows: list[dict[str, Any]], train_dir: Path) -> dict[str, Any]:
    total_chunks = len(chunk_rows)
    successful = [row for row in chunk_rows if row.get("parse_status") == "success"]
    missing_counter: Counter[str] = Counter()
    for row in chunk_rows:
        missing_counter.update(row.get("missing_fields") or [])
    progress = Counter(str(row.get("progress_status") or "") for row in chunk_rows)
    phases = Counter(str(row.get("dominant_phase") or "") for row in chunk_rows)
    key_event_count = sum(1 for row in chunk_rows if row.get("key_event") is True)
    confidences = [
        value
        for value in (as_float(row.get("confidence")) for row in chunk_rows)
        if value is not None
    ]
    subtask_counter: Counter[str] = Counter()
    for episode in episode_rows:
        for item in episode.get("initial_plan") or []:
            subtask = item.get("subtask")
            if subtask:
                subtask_counter[str(subtask)] += 1
    train_counts = {
        "initial_plan_train": len(read_jsonl(train_dir / "initial_plan_train.jsonl")),
        "plan_update_train": len(read_jsonl(train_dir / "plan_update_train.jsonl")),
        "action_condition_train": len(read_jsonl(train_dir / "action_condition_train.jsonl")),
    }
    low_confidence_keys = {
        (row.get("task_dir"), row.get("episode_id"), row.get("chunk_id"))
        for row in chunk_rows
        if (
            as_float(row.get("confidence")) is not None
            and as_float(row.get("confidence")) < 0.5
        )
    }
    uncertain_failed_keys = {
        (row.get("task_dir"), row.get("episode_id"), row.get("chunk_id"))
        for row in chunk_rows
        if row.get("progress_status") in {"uncertain", "failed"}
        or row.get("parse_status") == "failed"
    }
    return {
        "parsed_chunks": total_chunks,
        "parse_successes": len(successful),
        "parse_failures": total_chunks - len(successful),
        "parse_success_rate": (len(successful) / total_chunks) if total_chunks else 0.0,
        "missing_field_counts": dict(sorted(missing_counter.items())),
        "missing_field_rate_by_field": {
            field: count / total_chunks for field, count in sorted(missing_counter.items())
        }
        if total_chunks
        else {},
        "progress_status_distribution": dict(sorted(progress.items())),
        "dominant_phase_distribution": dict(sorted(phases.items())),
        "key_event_ratio": key_event_count / total_chunks if total_chunks else 0.0,
        "confidence_mean": statistics.mean(confidences) if confidences else None,
        "confidence_median": statistics.median(confidences) if confidences else None,
        "episodes": len(episode_rows),
        "average_subtasks_per_episode": (
            statistics.mean(len(ep.get("initial_plan") or []) for ep in episode_rows)
            if episode_rows
            else 0.0
        ),
        "top_frequent_subtasks": subtask_counter.most_common(20),
        "uncertain_failed_low_confidence_chunks": len(
            uncertain_failed_keys | low_confidence_keys,
        ),
        "failed_parse_log_paths": [
            row.get("raw_log_path")
            for row in chunk_rows
            if row.get("parse_status") == "failed"
        ],
        "training_row_counts": train_counts,
    }


def write_markdown(summary: dict[str, Any], path: Path) -> None:
    lines = [
        "# B1K Annotation Quality Summary",
        "",
        f"- Parsed chunks: {summary['parsed_chunks']}",
        f"- Parse success rate: {summary['parse_success_rate']:.3f}",
        f"- Parse failures: {summary['parse_failures']}",
        f"- Episodes: {summary['episodes']}",
        f"- Average subtasks per episode: {summary['average_subtasks_per_episode']:.2f}",
        f"- Key event ratio: {summary['key_event_ratio']:.3f}",
        f"- Confidence mean: {summary['confidence_mean']}",
        f"- Confidence median: {summary['confidence_median']}",
        "",
        "## Missing Field Counts",
    ]
    missing = summary["missing_field_counts"]
    if missing:
        lines.extend(f"- {field}: {count}" for field, count in missing.items())
    else:
        lines.append("- none")
    lines.append("")
    lines.append("## Progress Status Distribution")
    lines.extend(
        f"- {key or '<empty>'}: {value}"
        for key, value in summary["progress_status_distribution"].items()
    )
    lines.append("")
    lines.append("## Dominant Phase Distribution")
    lines.extend(
        f"- {key or '<empty>'}: {value}"
        for key, value in summary["dominant_phase_distribution"].items()
    )
    lines.append("")
    lines.append("## Top Frequent Subtasks")
    if summary["top_frequent_subtasks"]:
        lines.extend(
            f"- {subtask}: {count}"
            for subtask, count in summary["top_frequent_subtasks"]
        )
    else:
        lines.append("- none")
    lines.append("")
    lines.append("## Training Row Counts")
    lines.extend(
        f"- {name}: {count}"
        for name, count in summary["training_row_counts"].items()
    )
    lines.append("")
    lines.append("## Failed Parse Log Paths")
    failed = summary["failed_parse_log_paths"]
    if failed:
        lines.extend(f"- {path}" for path in failed)
    else:
        lines.append("- none")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_review_sample(rows: list[dict[str, Any]], path: Path, sample_size: int, seed: int) -> None:
    if len(rows) <= sample_size:
        sample = rows
    else:
        rng = random.Random(seed)
        sample = rng.sample(rows, sample_size)
    fieldnames = [
        "task_dir",
        "episode_id",
        "chunk_id",
        "start_sec",
        "end_sec",
        "parse_status",
        "progress_status",
        "dominant_phase",
        "key_event",
        "confidence",
        "next_subtask",
        "current_state",
        "current_action",
        "missing_fields",
        "raw_log_path",
        "chunk_path",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in sample:
            writer.writerow(
                {
                    field: json.dumps(row.get(field), ensure_ascii=False)
                    if field == "missing_fields"
                    else row.get(field)
                    for field in fieldnames
                },
            )


def main() -> None:
    args = parse_args()
    chunk_json_dir = args.chunk_json_dir.expanduser().resolve()
    episodes_dir = args.episodes_dir.expanduser().resolve()
    train_dir = args.train_dir.expanduser().resolve()
    reports_dir = args.out_dir.expanduser().resolve() / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    chunk_rows = load_jsons(chunk_json_dir)
    episode_rows = load_jsons(episodes_dir)
    summary = summarize(chunk_rows, episode_rows, train_dir)
    (reports_dir / "quality_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    write_markdown(summary, reports_dir / "quality_summary.md")
    write_review_sample(
        chunk_rows,
        reports_dir / "manual_review_sample.csv",
        args.sample_size,
        args.seed,
    )
    print(f"Wrote quality reports under: {reports_dir}")
    print(f"Parse success rate: {summary['parse_success_rate']:.3f}")
    print(f"Parsed chunks: {summary['parsed_chunks']}")


if __name__ == "__main__":
    main()
