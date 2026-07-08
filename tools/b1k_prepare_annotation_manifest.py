#!/usr/bin/env python3
"""Build a manifest for the local BEHAVIOR-1K pilot annotation subset."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any


DEFAULT_DATA_ROOT = Path("/gs/bs/tgi-26IBE/sagawa-mio/b1k_pilot_5tasks")
DEFAULT_OUTPUT = Path("outputs/b1k_annotations/pilot_manifest.jsonl")
VIDEO_REL_DIR = Path("observation.images.rgb.head")


@dataclass(frozen=True)
class SelectedEpisode:
    task_dir: str
    episode_id: str
    task_name: str


class CompactReader:
    """Small TCompactProtocol reader for Parquet footer metadata."""

    def __init__(self, data: bytes) -> None:
        self.data = data
        self.pos = 0
        self.field_stack: list[int] = [0]

    def read_byte(self) -> int:
        value = self.data[self.pos]
        self.pos += 1
        return value

    def read_varint(self) -> int:
        shift = 0
        result = 0
        while True:
            byte = self.read_byte()
            result |= (byte & 0x7F) << shift
            if not byte & 0x80:
                return result
            shift += 7

    def read_zigzag(self) -> int:
        value = self.read_varint()
        return (value >> 1) ^ -(value & 1)

    def read_binary(self) -> bytes:
        size = self.read_varint()
        value = self.data[self.pos : self.pos + size]
        self.pos += size
        return value

    def read_field_begin(self) -> tuple[int, int] | None:
        header = self.read_byte()
        field_type = header & 0x0F
        if field_type == 0:
            return None
        delta = header >> 4
        if delta:
            field_id = self.field_stack[-1] + delta
        else:
            field_id = self.read_zigzag()
        self.field_stack[-1] = field_id
        return field_id, field_type

    def read_list_begin(self) -> tuple[int, int]:
        header = self.read_byte()
        size = header >> 4
        elem_type = header & 0x0F
        if size == 15:
            size = self.read_varint()
        return elem_type, size

    def skip(self, field_type: int) -> None:
        if field_type in (1, 2):
            return
        if field_type == 3:
            self.read_byte()
        elif field_type in (4, 5, 6):
            self.read_zigzag()
        elif field_type == 7:
            self.pos += 8
        elif field_type == 8:
            self.read_binary()
        elif field_type in (9, 10):
            elem_type, size = self.read_list_begin()
            for _ in range(size):
                self.skip(elem_type)
        elif field_type == 11:
            size = self.read_varint()
            if size == 0:
                return
            header = self.read_byte()
            key_type = header >> 4
            value_type = header & 0x0F
            for _ in range(size):
                self.skip(key_type)
                self.skip(value_type)
        elif field_type == 12:
            self.skip_struct()
        else:
            raise ValueError(f"Unsupported compact thrift type: {field_type}")

    def skip_struct(self) -> None:
        self.field_stack.append(0)
        while True:
            field = self.read_field_begin()
            if field is None:
                break
            _, field_type = field
            self.skip(field_type)
        self.field_stack.pop()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a JSONL manifest for the local B1K pilot subset.",
    )
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--schema-samples",
        type=int,
        default=2,
        help="Number of parquet files to summarize.",
    )
    parser.add_argument(
        "--video-samples",
        type=int,
        default=2,
        help="Number of videos to summarize when PyAV is available.",
    )
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        with path.open("r", encoding="utf-8") as f:
            value = json.load(f)
    except (OSError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def read_selected_episodes(data_root: Path) -> list[SelectedEpisode]:
    selected_path = data_root / "pilot_selected_episodes.tsv"
    if selected_path.exists():
        with selected_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f, delimiter="\t")
            return [
                SelectedEpisode(
                    task_dir=row["task_dir"],
                    episode_id=row["episode_id"],
                    task_name=row.get("task_name", ""),
                )
                for row in reader
            ]

    episodes: list[SelectedEpisode] = []
    for path in sorted((data_root / "annotations").glob("task-*/episode_*.json")):
        task_dir = path.parent.name
        episode_id = path.stem.removeprefix("episode_")
        annotation = load_json(path) or {}
        task_name = str(annotation.get("task_name") or task_dir)
        episodes.append(SelectedEpisode(task_dir, episode_id, task_name))
    return episodes


def find_text_value(data: Any, keys: tuple[str, ...]) -> str | None:
    if isinstance(data, dict):
        for key, value in data.items():
            if key.lower() in keys and isinstance(value, str) and value.strip():
                return value.strip()
        for value in data.values():
            found = find_text_value(value, keys)
            if found:
                return found
    elif isinstance(data, list):
        for item in data:
            found = find_text_value(item, keys)
            if found:
                return found
    return None


def infer_task_instruction(
    annotation: dict[str, Any] | None,
    meta_episode: dict[str, Any] | None,
    task_name: str,
) -> str:
    instruction_keys = (
        "task_instruction",
        "instruction",
        "language_instruction",
        "goal",
        "goal_instruction",
    )
    for data in (annotation, meta_episode):
        found = find_text_value(data, instruction_keys)
        if found:
            return found
    if annotation and isinstance(annotation.get("task_name"), str):
        return annotation["task_name"].strip()
    return task_name


def make_paths(data_root: Path, selected: SelectedEpisode) -> dict[str, Path]:
    stem = f"episode_{selected.episode_id}"
    return {
        "annotation": data_root / "annotations" / selected.task_dir / f"{stem}.json",
        "meta_episode": data_root / "meta" / "episodes" / selected.task_dir / f"{stem}.json",
        "robot_state": data_root / "data" / selected.task_dir / f"{stem}.parquet",
        "video": data_root
        / "videos"
        / selected.task_dir
        / VIDEO_REL_DIR
        / f"{stem}.mp4",
    }


def build_manifest(data_root: Path) -> tuple[list[dict[str, Any]], Counter[str]]:
    rows: list[dict[str, Any]] = []
    missing: Counter[str] = Counter()

    for selected in read_selected_episodes(data_root):
        paths = make_paths(data_root, selected)
        for key, path in paths.items():
            if not path.exists():
                missing[key] += 1

        annotation = load_json(paths["annotation"])
        meta_episode = load_json(paths["meta_episode"])
        task_name = selected.task_name
        if annotation and isinstance(annotation.get("task_name"), str):
            task_name = annotation["task_name"].strip()

        rows.append(
            {
                "episode_id": selected.episode_id,
                "task_dir": selected.task_dir,
                "task_name": task_name,
                "task_instruction": infer_task_instruction(
                    annotation,
                    meta_episode,
                    task_name,
                ),
                "video_path": str(paths["video"]) if paths["video"].exists() else None,
                "annotation_path": str(paths["annotation"])
                if paths["annotation"].exists()
                else None,
                "meta_episode_path": str(paths["meta_episode"])
                if paths["meta_episode"].exists()
                else None,
                "robot_state_path": str(paths["robot_state"])
                if paths["robot_state"].exists()
                else None,
                "source": "demo",
                "success": True,
            },
        )

    return rows, missing


def write_jsonl(rows: list[dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def parquet_footer(path: Path) -> bytes:
    with path.open("rb") as f:
        f.seek(-8, 2)
        footer_size = int.from_bytes(f.read(4), "little")
        magic = f.read(4)
        if magic != b"PAR1":
            raise ValueError(f"{path} is not a parquet file")
        f.seek(-(footer_size + 8), 2)
        return f.read(footer_size)


def read_schema_element(reader: CompactReader) -> dict[str, Any]:
    values: dict[str, Any] = {}
    reader.field_stack.append(0)
    while True:
        field = reader.read_field_begin()
        if field is None:
            break
        field_id, field_type = field
        if field_id == 4 and field_type == 8:
            values["name"] = reader.read_binary().decode("utf-8", errors="replace")
        elif field_id == 5 and field_type in (4, 5, 6):
            values["num_children"] = reader.read_zigzag()
        else:
            reader.skip(field_type)
    reader.field_stack.pop()
    return values


def schema_leaves(elements: list[dict[str, Any]]) -> list[str]:
    leaves: list[str] = []

    def walk(index: int, prefix: tuple[str, ...]) -> int:
        element = elements[index]
        name = element.get("name", "")
        children = int(element.get("num_children") or 0)
        next_index = index + 1
        if children == 0:
            leaves.append(".".join((*prefix, name)) if prefix else name)
            return next_index
        child_prefix = prefix if index == 0 else (*prefix, name)
        for _ in range(children):
            next_index = walk(next_index, child_prefix)
        return next_index

    if elements:
        walk(0, ())
    return leaves


def read_parquet_schema(path: Path) -> dict[str, Any]:
    try:
        import pyarrow.parquet as pq  # type: ignore[import-not-found]

        parquet_file = pq.ParquetFile(path)
        columns = list(parquet_file.schema_arrow.names)
        return {
            "path": str(path),
            "rows": parquet_file.metadata.num_rows,
            "columns": columns,
            "reader": "pyarrow",
        }
    except ImportError:
        pass

    metadata = parquet_footer(path)
    reader = CompactReader(metadata)
    schema: list[dict[str, Any]] = []
    rows: int | None = None
    reader.field_stack.append(0)
    while True:
        field = reader.read_field_begin()
        if field is None:
            break
        field_id, field_type = field
        if field_id == 2 and field_type == 9:
            elem_type, size = reader.read_list_begin()
            if elem_type != 12:
                raise ValueError("Unexpected parquet schema element type")
            schema = [read_schema_element(reader) for _ in range(size)]
        elif field_id == 3 and field_type in (4, 5, 6):
            rows = reader.read_zigzag()
        else:
            reader.skip(field_type)
    reader.field_stack.pop()

    columns = schema_leaves(schema)
    return {"path": str(path), "rows": rows, "columns": columns, "reader": "footer"}


def parquet_summaries(rows: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    for row in rows:
        path_value = row.get("robot_state_path")
        if not path_value:
            continue
        try:
            summary = read_parquet_schema(Path(path_value))
        except (OSError, ValueError) as exc:
            summary = {"path": path_value, "error": str(exc)}
        columns = summary.get("columns") or []
        if isinstance(columns, list):
            lower_columns = [str(column).lower() for column in columns]
            summary["num_columns"] = len(columns)
            summary["action_like_columns"] = [
                column for column in columns if "action" in str(column).lower()
            ]
            summary["state_like_columns"] = [
                column
                for column, lower in zip(columns, lower_columns, strict=True)
                if any(
                    token in lower
                    for token in ("state", "proprio", "qpos", "qvel", "robot")
                )
            ]
        summaries.append(summary)
        if len(summaries) >= limit:
            break
    return summaries


def video_summaries(rows: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    try:
        import av  # type: ignore[import-not-found]
    except ImportError:
        return []

    summaries: list[dict[str, Any]] = []
    for row in rows:
        path_value = row.get("video_path")
        if not path_value:
            continue
        summary: dict[str, Any] = {"path": path_value}
        try:
            container = av.open(path_value)
            stream = container.streams.video[0]
            summary["frames"] = stream.frames
            summary["fps"] = float(stream.average_rate) if stream.average_rate else None
            if stream.duration is not None:
                summary["duration_sec"] = float(stream.duration * stream.time_base)
            elif container.duration is not None:
                summary["duration_sec"] = float(container.duration / 1_000_000)
            else:
                summary["duration_sec"] = None
            container.close()
        except Exception as exc:
            summary["error"] = str(exc)
        summaries.append(summary)
        if len(summaries) >= limit:
            break
    return summaries


def print_summary(
    rows: list[dict[str, Any]],
    missing: Counter[str],
    parquet: list[dict[str, Any]],
    videos: list[dict[str, Any]],
    output_path: Path,
) -> None:
    print(f"Wrote manifest: {output_path}")
    print(f"Episodes: {len(rows)}")
    print("Counts by task:")
    for task_dir, count in sorted(Counter(row["task_dir"] for row in rows).items()):
        print(f"  {task_dir}: {count}")
    print("Missing files:")
    if missing:
        for key, count in sorted(missing.items()):
            print(f"  {key}: {count}")
    else:
        print("  none")
    print("Parquet schema samples:")
    for summary in parquet:
        print(f"  {summary['path']}")
        if "error" in summary:
            print(f"    error: {summary['error']}")
            continue
        print(
            "    "
            f"reader={summary.get('reader')} "
            f"rows={summary.get('rows')} "
            f"columns={summary.get('num_columns')}",
        )
        print(f"    action_like={summary.get('action_like_columns')}")
        print(f"    state_like={summary.get('state_like_columns')}")
        print(f"    column_names={summary.get('columns')}")
    if videos:
        print("Video samples:")
        for summary in videos:
            print(f"  {summary}")


def main() -> None:
    args = parse_args()
    data_root = args.data_root.expanduser().resolve()
    output_path = args.output.expanduser()

    rows, missing = build_manifest(data_root)
    write_jsonl(rows, output_path)
    parquet = parquet_summaries(rows, args.schema_samples)
    videos = video_summaries(rows, args.video_samples)
    print_summary(rows, missing, parquet, videos, output_path)


if __name__ == "__main__":
    main()
