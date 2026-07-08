#!/usr/bin/env python3
"""Split B1K pilot videos into overlapping fixed-window chunks."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any


DEFAULT_MANIFEST = Path("outputs/b1k_annotations/pilot_manifest.jsonl")
DEFAULT_OUT_DIR = Path("outputs/b1k_annotations")
VIDEO_CODEC_ARGS = (
    "-map",
    "0:v:0",
    "-an",
    "-c:v",
    "libx264",
    "-preset",
    "veryfast",
    "-crf",
    "18",
    "-pix_fmt",
    "yuv420p",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Split B1K pilot success-demo videos into overlapping chunks.",
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--chunk-sec", type=float, default=3.0)
    parser.add_argument("--stride-sec", type=float, default=None)
    parser.add_argument("--max-episodes", type=int, default=None)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def ffprobe_duration_sec(video_path: Path) -> float:
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        raise RuntimeError("ffprobe was not found; cannot measure video duration")
    command = [
        ffprobe,
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(video_path),
    ]
    result = subprocess.run(command, check=True, capture_output=True, text=True)
    return float(result.stdout.strip())


def format_time_for_name(seconds: float) -> str:
    return f"{seconds:05.1f}"


def rounded_time(seconds: float) -> float:
    return round(seconds + 0.0, 3)


def chunk_windows(
    duration_sec: float,
    chunk_sec: float,
    stride_sec: float,
) -> list[tuple[float, float]]:
    if duration_sec <= 0:
        return []
    windows: list[tuple[float, float]] = []
    min_tail_sec = min(chunk_sec, stride_sec)
    chunk_id = 0
    while True:
        start = rounded_time(chunk_id * stride_sec)
        if start >= duration_sec:
            break
        end = rounded_time(min(start + chunk_sec, duration_sec))
        if end - start + 1e-6 < min_tail_sec and windows:
            break
        windows.append((start, end))
        if end >= duration_sec:
            break
        chunk_id += 1
    return windows


def run_ffmpeg_chunk(
    ffmpeg: str,
    source: Path,
    target: Path,
    start_sec: float,
    end_sec: float,
    overwrite: bool,
) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    temp_target = target.with_suffix(".tmp.mp4")
    if temp_target.exists():
        temp_target.unlink()
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-ss",
        f"{start_sec:.3f}",
        "-i",
        str(source),
        "-t",
        f"{end_sec - start_sec:.3f}",
        *VIDEO_CODEC_ARGS,
        str(temp_target),
    ]
    subprocess.run(command, check=True)
    if target.exists() and overwrite:
        target.unlink()
    temp_target.replace(target)


def main() -> None:
    args = parse_args()
    if args.chunk_sec <= 0:
        raise ValueError("--chunk-sec must be positive")
    stride_sec = args.stride_sec if args.stride_sec is not None else args.chunk_sec / 2
    if stride_sec <= 0:
        raise ValueError("--stride-sec must be positive")

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg was not found; cannot split videos")

    manifest_path = args.manifest.expanduser().resolve()
    out_dir = args.out_dir.expanduser().resolve()
    episodes = read_jsonl(manifest_path)
    if args.max_episodes is not None:
        episodes = episodes[: args.max_episodes]

    chunk_rows: list[dict[str, Any]] = []
    created = 0
    skipped_existing = 0
    for episode in episodes:
        video_path = Path(episode["video_path"]).expanduser().resolve()
        duration_sec = ffprobe_duration_sec(video_path)
        episode_key = f"{episode['task_dir']}_{episode['episode_id']}"
        episode_chunk_dir = out_dir / "chunks" / episode_key
        for chunk_id, (start_sec, end_sec) in enumerate(
            chunk_windows(duration_sec, args.chunk_sec, stride_sec),
        ):
            chunk_name = (
                f"chunk_{chunk_id:03d}_"
                f"s{format_time_for_name(start_sec)}_"
                f"e{format_time_for_name(end_sec)}.mp4"
            )
            chunk_path = episode_chunk_dir / chunk_name
            if chunk_path.exists() and not args.overwrite:
                skipped_existing += 1
            else:
                run_ffmpeg_chunk(
                    ffmpeg,
                    video_path,
                    chunk_path,
                    start_sec,
                    end_sec,
                    args.overwrite,
                )
                created += 1
            chunk_rows.append(
                {
                    "episode_id": episode["episode_id"],
                    "task_dir": episode["task_dir"],
                    "task_name": episode["task_name"],
                    "task_instruction": episode["task_instruction"],
                    "video_path": str(video_path),
                    "chunk_path": str(chunk_path),
                    "start_sec": start_sec,
                    "end_sec": end_sec,
                    "chunk_id": chunk_id,
                },
            )

    chunks_manifest = out_dir / "chunks_manifest.jsonl"
    write_jsonl(chunk_rows, chunks_manifest)
    print(f"Episodes processed: {len(episodes)}")
    print(f"Chunks in manifest: {len(chunk_rows)}")
    print(f"Chunks created: {created}")
    print(f"Chunks skipped existing: {skipped_existing}")
    print(f"Wrote chunks manifest: {chunks_manifest}")


if __name__ == "__main__":
    main()
