#!/usr/bin/env python3
"""Generate task-balanced quality reports for temporal v2 B1K annotations."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


DEFAULT_EPISODES_TEMPORAL_DIR = Path("outputs/b1k_annotations/episodes_temporal_v2")
DEFAULT_OUT_DIR = Path("outputs/b1k_annotations")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build temporal v2 B1K quality report.")
    parser.add_argument("--episodes-temporal-dir", type=Path, default=DEFAULT_EPISODES_TEMPORAL_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--manual-sample-per-task", type=int, default=20)
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def load_episodes(path: Path) -> list[dict[str, Any]]:
    return [read_json(item) for item in sorted(path.glob("*.json"))]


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


def duration(item: dict[str, Any]) -> float | None:
    start = as_float(item.get("start_sec"))
    end = as_float(item.get("end_sec"))
    if start is None or end is None:
        return None
    return end - start


def duration_summary(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"count": 0, "min": None, "max": None, "mean": None, "median": None, "buckets": {}}
    buckets = Counter()
    for value in values:
        if value < 1:
            buckets["<1s"] += 1
        elif value < 5:
            buckets["1-5s"] += 1
        elif value < 15:
            buckets["5-15s"] += 1
        elif value < 30:
            buckets["15-30s"] += 1
        elif value < 80:
            buckets["30-80s"] += 1
        else:
            buckets[">80s"] += 1
    return {
        "count": len(values),
        "min": min(values),
        "max": max(values),
        "mean": statistics.mean(values),
        "median": statistics.median(values),
        "buckets": dict(sorted(buckets.items())),
    }


def observed_plan(episode: dict[str, Any]) -> list[dict[str, Any]]:
    return [item for item in episode.get("observed_canonical_plan") or [] if item.get("observed")]


def has_timeline_backward_jump(episode: dict[str, Any]) -> bool:
    ids = [entry.get("active_subtask_id") for entry in episode.get("timeline") or []]
    return any(
        isinstance(prev, int) and isinstance(curr, int) and curr < prev
        for prev, curr in zip(ids, ids[1:])
    )


def observed_order_violation(episode: dict[str, Any]) -> bool:
    ids = [int(item["subtask_id"]) for item in observed_plan(episode)]
    return any(curr < prev for prev, curr in zip(ids, ids[1:]))


def suspicious_reasons(episode: dict[str, Any]) -> list[str]:
    reasons: list[str] = []
    plan = observed_plan(episode)
    timeline = episode.get("timeline") or []
    durations = [value for value in (duration(item) for item in plan) if value is not None]
    failed = [entry for entry in timeline if entry.get("parse_status") == "failed"]
    low_conf = [
        entry
        for entry in timeline
        if as_float(entry.get("confidence")) is not None and as_float(entry.get("confidence")) < 0.5
    ]
    if len(plan) <= 1:
        reasons.append("only_1_observed_canonical_subtask")
    if observed_order_violation(episode) or has_timeline_backward_jump(episode):
        reasons.append("observed_plan_violates_task_prior_order")
    if any(value > 80 for value in durations):
        reasons.append("very_long_subtask_duration_gt_80_sec")
    if any(value < 1 for value in durations):
        reasons.append("very_short_subtask_duration_lt_1_sec")
    if timeline and len(failed) / len(timeline) >= 0.2:
        reasons.append("many_failed_parse_chunks")
    if timeline and len(low_conf) / len(timeline) >= 0.2:
        reasons.append("many_low_confidence_chunks")
    for flag in episode.get("temporal_quality_flags") or []:
        if flag == "failed_parse_chunks_preserved":
            continue
        if flag not in reasons:
            reasons.append(str(flag))
    return reasons


def task_summary(task_dir: str, episodes: list[dict[str, Any]]) -> dict[str, Any]:
    timelines = [entry for episode in episodes for entry in episode.get("timeline") or []]
    plans = [item for episode in episodes for item in observed_plan(episode)]
    suspicious = [episode for episode in episodes if suspicious_reasons(episode)]
    return {
        "task_dir": task_dir,
        "num_episodes": len(episodes),
        "num_chunks": len(timelines),
        "average_observed_subtasks_per_episode": statistics.mean(len(observed_plan(ep)) for ep in episodes) if episodes else 0.0,
        "average_chunks_per_subtask": len(timelines) / len(plans) if plans else 0.0,
        "failed_parse_chunks": sum(1 for entry in timelines if entry.get("parse_status") == "failed"),
        "suspicious_episode_count": len(suspicious),
    }


def representative_episode(episode: dict[str, Any]) -> dict[str, Any]:
    return {
        "task_dir": episode.get("task_dir"),
        "episode_id": episode.get("episode_id"),
        "task_instruction": episode.get("task_instruction") or "",
        "observed_canonical_plan": [
            {
                "subtask_id": item.get("subtask_id"),
                "subtask": item.get("subtask"),
                "observed": item.get("observed"),
                "start_sec": item.get("start_sec"),
                "end_sec": item.get("end_sec"),
                "start_chunk_id": item.get("start_chunk_id"),
                "end_chunk_id": item.get("end_chunk_id"),
            }
            for item in episode.get("observed_canonical_plan") or []
        ],
        "timeline_head": [
            {
                "chunk_id": entry.get("chunk_id"),
                "start_sec": entry.get("start_sec"),
                "end_sec": entry.get("end_sec"),
                "active_subtask_id": entry.get("active_subtask_id"),
                "active_subtask": entry.get("active_subtask"),
                "subtask_phase": entry.get("subtask_phase"),
                "progress_status": entry.get("progress_status"),
                "dominant_phase": entry.get("dominant_phase"),
                "key_event": entry.get("key_event"),
                "parse_status": entry.get("parse_status"),
            }
            for entry in (episode.get("timeline") or [])[:10]
        ],
    }


def summarize(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    timelines = [entry for episode in episodes for entry in episode.get("timeline") or []]
    plans = [item for episode in episodes for item in observed_plan(episode)]
    parse_successes = sum(1 for entry in timelines if entry.get("parse_status") == "success")
    durations = [value for value in (duration(item) for item in plans) if value is not None]
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for episode in episodes:
        by_task[str(episode.get("task_dir"))].append(episode)
    representatives = [
        representative_episode(sorted(task_episodes, key=lambda ep: ep.get("episode_id") or "")[0])
        for _, task_episodes in sorted(by_task.items())
    ]
    suspicious = [
        {
            "task_dir": episode.get("task_dir"),
            "episode_id": episode.get("episode_id"),
            "task_instruction": episode.get("task_instruction") or "",
            "reasons": suspicious_reasons(episode),
        }
        for episode in episodes
        if suspicious_reasons(episode)
    ]
    return {
        "episodes": len(episodes),
        "chunks": len(timelines),
        "parse_successes": parse_successes,
        "parse_failures": len(timelines) - parse_successes,
        "parse_success_rate": parse_successes / len(timelines) if timelines else 0.0,
        "failed_parse_chunks_preserved": sum(1 for entry in timelines if entry.get("parse_status") == "failed"),
        "average_observed_canonical_subtasks_per_episode": statistics.mean(len(observed_plan(ep)) for ep in episodes) if episodes else 0.0,
        "average_chunks_per_observed_subtask": len(timelines) / len(plans) if plans else 0.0,
        "chunks_with_null_active_subtask_id": sum(1 for entry in timelines if entry.get("active_subtask_id") is None),
        "subtask_duration_summary": duration_summary(durations),
        "per_task_summary": [task_summary(task_dir, task_episodes) for task_dir, task_episodes in sorted(by_task.items())],
        "representative_episodes_by_task": representatives,
        "suspicious_plans": suspicious,
    }


def write_markdown(summary: dict[str, Any], path: Path) -> None:
    duration = summary["subtask_duration_summary"]
    lines = [
        "# B1K Temporal V2 Quality Summary",
        "",
        "## Global Summary",
        f"- Episodes: {summary['episodes']}",
        f"- Chunks: {summary['chunks']}",
        f"- Parse success rate: {summary['parse_success_rate']:.3f}",
        f"- Failed parse chunks preserved: {summary['failed_parse_chunks_preserved']}",
        f"- Average observed canonical subtasks per episode: {summary['average_observed_canonical_subtasks_per_episode']:.2f}",
        f"- Average chunks per observed subtask: {summary['average_chunks_per_observed_subtask']:.2f}",
        f"- Chunks with null active_subtask_id: {summary['chunks_with_null_active_subtask_id']}",
        "",
        "## Subtask Duration Summary",
        f"- Count: {duration['count']}",
        f"- Min: {duration['min']}",
        f"- Max: {duration['max']}",
        f"- Mean: {duration['mean']}",
        f"- Median: {duration['median']}",
        "- Buckets:",
    ]
    lines.extend(f"  - {bucket}: {count}" for bucket, count in duration["buckets"].items())
    lines.extend(["", "## Per-Task Summary"])
    lines.append("| task_dir | episodes | chunks | avg observed subtasks | avg chunks/subtask | failed parses | suspicious episodes |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for row in summary["per_task_summary"]:
        lines.append(
            f"| {row['task_dir']} | {row['num_episodes']} | {row['num_chunks']} | "
            f"{row['average_observed_subtasks_per_episode']:.2f} | {row['average_chunks_per_subtask']:.2f} | "
            f"{row['failed_parse_chunks']} | {row['suspicious_episode_count']} |",
        )
    lines.extend(["", "## Representative Episodes By Task"])
    for episode in summary["representative_episodes_by_task"]:
        lines.extend(
            [
                "",
                f"### {episode['task_dir']}_{episode['episode_id']} ({episode['task_instruction']})",
                "- Observed canonical plan:",
            ],
        )
        for item in episode["observed_canonical_plan"]:
            observed = "observed" if item["observed"] else "unobserved"
            lines.append(
                f"  - {item['subtask_id']}. {item['subtask']} ({observed}) "
                f"[{item['start_sec']} - {item['end_sec']}] chunks {item['start_chunk_id']} - {item['end_chunk_id']}",
            )
        lines.append("- First 10 timeline rows:")
        for row in episode["timeline_head"]:
            lines.append(
                f"  - chunk {row['chunk_id']} [{row['start_sec']} - {row['end_sec']}]: "
                f"{row['active_subtask_id']} {row['active_subtask']} phase={row['subtask_phase']} "
                f"progress={row['progress_status']} dominant_phase={row['dominant_phase']} "
                f"key_event={row['key_event']} parse={row['parse_status']}",
            )
    lines.extend(["", "## Suspicious Plans"])
    if summary["suspicious_plans"]:
        lines.extend(
            f"- {item['task_dir']}_{item['episode_id']} ({item['task_instruction']}): {', '.join(item['reasons'])}"
            for item in summary["suspicious_plans"]
        )
    else:
        lines.append("- none")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def evenly_sample(rows: list[dict[str, Any]], count: int) -> list[dict[str, Any]]:
    if len(rows) <= count:
        return rows
    if count <= 1:
        return [rows[0]]
    indices = sorted({round(i * (len(rows) - 1) / (count - 1)) for i in range(count)})
    return [rows[index] for index in indices]


def write_manual_review_csv(episodes: list[dict[str, Any]], path: Path, sample_per_task: int) -> None:
    rows_by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for episode in episodes:
        for entry in episode.get("timeline") or []:
            rows_by_task[str(episode.get("task_dir"))].append(
                {
                    "task_dir": episode.get("task_dir"),
                    "episode_id": episode.get("episode_id"),
                    "chunk_id": entry.get("chunk_id"),
                    "start_sec": entry.get("start_sec"),
                    "end_sec": entry.get("end_sec"),
                    "chunk_path": entry.get("chunk_path"),
                    "active_subtask": entry.get("active_subtask"),
                    "subtask_phase": entry.get("subtask_phase"),
                    "progress_status": entry.get("progress_status"),
                    "current_state": entry.get("current_state"),
                    "current_action": entry.get("current_action"),
                    "raw_next_subtask": entry.get("raw_next_subtask"),
                    "confidence": entry.get("confidence"),
                    "parse_status": entry.get("parse_status"),
                    "reviewer_score": "",
                    "reviewer_note": "",
                },
            )
    fieldnames = [
        "task_dir",
        "episode_id",
        "chunk_id",
        "start_sec",
        "end_sec",
        "chunk_path",
        "active_subtask",
        "subtask_phase",
        "progress_status",
        "current_state",
        "current_action",
        "raw_next_subtask",
        "confidence",
        "parse_status",
        "reviewer_score",
        "reviewer_note",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for task_dir in sorted(rows_by_task):
            rows = sorted(rows_by_task[task_dir], key=lambda row: (str(row["episode_id"]), int(row["chunk_id"])))
            writer.writerows(evenly_sample(rows, sample_per_task))


def main() -> None:
    args = parse_args()
    episodes_temporal_dir = args.episodes_temporal_dir.expanduser().resolve()
    out_dir = args.out_dir.expanduser().resolve()
    reports_dir = out_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    episodes = load_episodes(episodes_temporal_dir)
    summary = summarize(episodes)
    write_json(reports_dir / "quality_summary_temporal_v2.json", summary)
    write_markdown(summary, reports_dir / "quality_summary_temporal_v2.md")
    write_manual_review_csv(episodes, reports_dir / "manual_review_by_task_v2.csv", args.manual_sample_per_task)
    print(f"Wrote temporal v2 quality reports under: {reports_dir}")
    print(f"Episodes: {summary['episodes']}")
    print(f"Chunks: {summary['chunks']}")
    print(f"Chunks with null active_subtask_id: {summary['chunks_with_null_active_subtask_id']}")
    print(f"Average chunks per observed subtask: {summary['average_chunks_per_observed_subtask']:.2f}")


if __name__ == "__main__":
    main()
