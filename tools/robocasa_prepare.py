#!/usr/bin/env python3
"""Render RoboCasa HDF5 demos to MP4 and build a VLM annotation manifest."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np


Hdf5Format = Literal["aggregate", "per_episode"]

CAMERA_MAP = {
    "primary": {
        "aggregate": "robot0_agentview_left_rgb",
        "per_episode": "primary_images_jpeg",
        "manifest": "robot0_agentview_left_rgb",
    },
    "secondary": {
        "aggregate": "robot0_agentview_right_rgb",
        "per_episode": "secondary_images_jpeg",
        "manifest": "robot0_agentview_right_rgb",
    },
    "wrist": {
        "aggregate": "robot0_eye_in_hand_rgb",
        "per_episode": "wrist_images_jpeg",
        "manifest": "robot0_eye_in_hand_rgb",
    },
}

AGGREGATE_CAMERA_KEYS = {
    values["aggregate"]: name for name, values in CAMERA_MAP.items()
}
PER_EPISODE_CAMERA_KEYS = {
    values["per_episode"]: name for name, values in CAMERA_MAP.items()
}


@dataclass(frozen=True)
class EpisodeRecord:
    episode_id: str
    task_name: str
    task_instruction: str
    video_path: Path
    hdf5_path: Path
    hdf5_demo_key: str | None
    hdf5_format: Hdf5Format
    success: bool | None
    num_timesteps: int
    duration_sec: float
    fps: float
    camera_key: str

    def to_manifest_row(self) -> dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "task_dir": self.task_name,
            "task_name": self.task_name,
            "task_instruction": self.task_instruction,
            "video_path": str(self.video_path.resolve()),
            "hdf5_path": str(self.hdf5_path.resolve()),
            "hdf5_demo_key": self.hdf5_demo_key,
            "hdf5_format": self.hdf5_format,
            "success": self.success,
            "num_timesteps": self.num_timesteps,
            "duration_sec": self.duration_sec,
            "fps": self.fps,
            "camera_key": self.camera_key,
        }


def import_h5py() -> Any:
    try:
        import h5py
    except ImportError as exc:
        raise RuntimeError(
            "h5py is required to read RoboCasa HDF5 files. Install it in the "
            "active environment, for example: pip install h5py",
        ) from exc
    return h5py


def decode_attr(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def parse_tasks(tasks_arg: str | None) -> set[str] | None:
    if not tasks_arg:
        return None
    tasks = {item.strip() for item in tasks_arg.split(",") if item.strip()}
    return tasks or None


def resolve_camera(camera: str, hdf5_format: Hdf5Format) -> str:
    if camera in CAMERA_MAP:
        return CAMERA_MAP[camera][hdf5_format]
    if hdf5_format == "aggregate" and camera in AGGREGATE_CAMERA_KEYS:
        return camera
    if hdf5_format == "per_episode" and camera in PER_EPISODE_CAMERA_KEYS:
        return camera
    valid = sorted(
        set(CAMERA_MAP)
        | set(AGGREGATE_CAMERA_KEYS)
        | set(PER_EPISODE_CAMERA_KEYS),
    )
    raise ValueError(f"Unknown camera {camera!r}. Valid values: {', '.join(valid)}")


def manifest_camera_key(camera: str) -> str:
    if camera in CAMERA_MAP:
        return CAMERA_MAP[camera]["manifest"]
    if camera in AGGREGATE_CAMERA_KEYS:
        return camera
    if camera in PER_EPISODE_CAMERA_KEYS:
        shorthand = PER_EPISODE_CAMERA_KEYS[camera]
        return CAMERA_MAP[shorthand]["manifest"]
    return camera


def detect_format(hdf5_path: Path | str) -> Hdf5Format:
    """Detect whether a RoboCasa file is aggregate or per-episode format."""
    h5py = import_h5py()
    path = Path(hdf5_path)
    with h5py.File(path, "r") as f:
        data = f.get("data")
        if data is not None:
            for key, value in data.items():
                if key.startswith("demo_") and hasattr(value, "keys"):
                    return "aggregate"
        if "actions" in f or "primary_images_jpeg" in f:
            return "per_episode"
    raise ValueError(f"Could not detect RoboCasa HDF5 format for {path}")


def jpeg_blob_to_bytes(blob: Any) -> bytes:
    if isinstance(blob, bytes):
        return blob
    if isinstance(blob, np.void):
        return bytes(blob)
    if isinstance(blob, np.ndarray):
        return blob.tobytes()
    return bytes(blob)


def decode_jpeg(blob: Any) -> np.ndarray:
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError(
            "cv2 is required to decode RoboCasa JPEG byte streams. Install "
            "opencv-python in the active environment.",
        ) from exc
    encoded = np.frombuffer(jpeg_blob_to_bytes(blob), dtype=np.uint8)
    image_bgr = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise ValueError("Failed to decode JPEG frame")
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def read_frames(hdf5_file: Any, demo_group_or_root: Any, camera: str) -> np.ndarray:
    """Read camera frames as a `(T, H, W, 3)` uint8 RGB array."""
    if "obs" in demo_group_or_root:
        camera_key = resolve_camera(camera, "aggregate")
        dataset_path = f"obs/{camera_key}"
        if dataset_path not in demo_group_or_root:
            raise KeyError(f"Missing aggregate camera dataset: {dataset_path}")
        frames = demo_group_or_root[dataset_path][:]
    else:
        camera_key = resolve_camera(camera, "per_episode")
        if camera_key not in hdf5_file:
            raise KeyError(f"Missing per-episode camera dataset: {camera_key}")
        frames = np.stack([decode_jpeg(blob) for blob in hdf5_file[camera_key]], axis=0)

    if frames.dtype != np.uint8:
        frames = frames.astype(np.uint8)
    if frames.ndim != 4 or frames.shape[-1] != 3:
        raise ValueError(f"Expected frames shaped (T, H, W, 3), got {frames.shape}")
    return frames


def find_hdf5_files(data_dirs: list[Path]) -> list[Path]:
    files: list[Path] = []
    for data_dir in data_dirs:
        root = data_dir.expanduser().resolve()
        if root.is_file() and root.suffix == ".hdf5":
            files.append(root)
        elif root.is_dir():
            files.extend(sorted(root.rglob("*.hdf5")))
        else:
            raise FileNotFoundError(f"Data path does not exist: {root}")
    return sorted(set(files))


def task_name_from_path(hdf5_path: Path) -> str:
    if len(hdf5_path.parents) < 2:
        raise ValueError(f"Cannot infer task name from path: {hdf5_path}")
    return hdf5_path.parent.parent.name


def parse_success_from_filename(path: Path) -> bool | None:
    match = re.search(r"--success=(True|False)--", path.name)
    if not match:
        match = re.search(r"success=(True|False)", path.name)
    if not match:
        return None
    return match.group(1) == "True"


def parse_episode_id_from_filename(path: Path, task_name: str) -> str:
    match = re.search(r"--ep=(\d+)--", path.name)
    if not match:
        match = re.search(r"ep=(\d+)", path.name)
    if match:
        return f"{task_name}_ep{match.group(1)}"
    return f"{task_name}_{path.stem}"


def read_success_attr(value: Any) -> bool | None:
    if value is None:
        return None
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, bool):
        return value
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "1", "yes"}:
            return True
        if lowered in {"false", "0", "no"}:
            return False
    return bool(value)


def aggregate_demo_sort_key(key: str) -> tuple[int, str]:
    match = re.fullmatch(r"demo_(\d+)", key)
    if match:
        return int(match.group(1)), key
    return 10**9, key


def episode_sort_key(record: EpisodeRecord) -> tuple[str, int, str]:
    match = re.search(r"(?:_ep|_demo_)(\d+)$", record.episode_id)
    if match:
        return record.task_name, int(match.group(1)), record.episode_id
    return record.task_name, 10**9, record.episode_id


def collect_episode_records(
    data_dirs: list[Path],
    out_dir: Path,
    camera: str,
    fps: float,
    tasks: set[str] | None = None,
) -> list[EpisodeRecord]:
    h5py = import_h5py()
    records: list[EpisodeRecord] = []
    video_root = out_dir.expanduser().resolve() / "videos"
    camera_key = manifest_camera_key(camera)

    for hdf5_path in find_hdf5_files(data_dirs):
        hdf5_format = detect_format(hdf5_path)
        task_name = task_name_from_path(hdf5_path)
        if tasks is not None and task_name not in tasks:
            continue

        with h5py.File(hdf5_path, "r") as f:
            if hdf5_format == "aggregate":
                demo_keys = sorted(
                    (key for key in f["data"].keys() if key.startswith("demo_")),
                    key=aggregate_demo_sort_key,
                )
                for demo_key in demo_keys:
                    group = f["data"][demo_key]
                    task_instruction = decode_attr(
                        group.attrs.get("task_description", task_name),
                    )
                    num_timesteps = int(group["actions"].shape[0])
                    episode_id = f"{task_name}_{demo_key}"
                    records.append(
                        EpisodeRecord(
                            episode_id=episode_id,
                            task_name=task_name,
                            task_instruction=task_instruction,
                            video_path=video_root / task_name / f"{episode_id}.mp4",
                            hdf5_path=hdf5_path,
                            hdf5_demo_key=demo_key,
                            hdf5_format=hdf5_format,
                            success=True,
                            num_timesteps=num_timesteps,
                            duration_sec=num_timesteps / fps,
                            fps=fps,
                            camera_key=camera_key,
                        ),
                    )
            else:
                task_instruction = decode_attr(
                    f.attrs.get("task_description", task_name),
                )
                success = read_success_attr(f.attrs.get("success"))
                if success is None:
                    success = parse_success_from_filename(hdf5_path)
                num_timesteps = int(f["actions"].shape[0])
                episode_id = parse_episode_id_from_filename(hdf5_path, task_name)
                records.append(
                    EpisodeRecord(
                        episode_id=episode_id,
                        task_name=task_name,
                        task_instruction=task_instruction,
                        video_path=video_root / task_name / f"{episode_id}.mp4",
                        hdf5_path=hdf5_path,
                        hdf5_demo_key=None,
                        hdf5_format=hdf5_format,
                        success=success,
                        num_timesteps=num_timesteps,
                        duration_sec=num_timesteps / fps,
                        fps=fps,
                        camera_key=camera_key,
                    ),
                )
    return deduplicate_records(records)


def deduplicate_records(records: list[EpisodeRecord]) -> list[EpisodeRecord]:
    """Prefer per-episode records over aggregate records when both are present."""
    per_episode_tasks = {
        record.task_name for record in records if record.hdf5_format == "per_episode"
    }
    filtered = [
        record
        for record in records
        if record.hdf5_format == "per_episode"
        or record.task_name not in per_episode_tasks
    ]

    by_episode_id: dict[str, EpisodeRecord] = {}
    for record in filtered:
        existing = by_episode_id.get(record.episode_id)
        if existing is None or (
            existing.hdf5_format == "aggregate"
            and record.hdf5_format == "per_episode"
        ):
            by_episode_id[record.episode_id] = record
    return sorted(by_episode_id.values(), key=episode_sort_key)


def limit_records_per_task(
    records: list[EpisodeRecord],
    max_demos_per_task: int | None,
) -> list[EpisodeRecord]:
    if max_demos_per_task is None:
        return records
    if max_demos_per_task <= 0:
        raise ValueError("--max-demos-per-task must be positive")

    counts: dict[str, int] = {}
    limited: list[EpisodeRecord] = []
    for record in records:
        count = counts.get(record.task_name, 0)
        if count >= max_demos_per_task:
            continue
        limited.append(record)
        counts[record.task_name] = count + 1
    return limited


def write_mp4_h264(frames: np.ndarray, output_path: Path, fps: float) -> None:
    try:
        import imageio_ffmpeg
    except ImportError as exc:
        raise RuntimeError(
            "imageio-ffmpeg is required to write MP4 files. Install it in the "
            "active environment: pip install imageio-ffmpeg",
        ) from exc

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_suffix(".tmp.mp4")
    if temp_path.exists():
        temp_path.unlink()

    height, width = frames.shape[1], frames.shape[2]
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-s",
        f"{width}x{height}",
        "-pix_fmt",
        "rgb24",
        "-r",
        f"{fps:g}",
        "-i",
        "-",
        "-an",
        "-vcodec",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "23",
        "-pix_fmt",
        "yuv420p",
        str(temp_path),
    ]
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    assert process.stdin is not None
    try:
        process.stdin.write(np.ascontiguousarray(frames).tobytes())
        process.stdin.close()
        return_code = process.wait()
    except Exception:
        process.kill()
        raise
    if return_code != 0:
        if temp_path.exists():
            temp_path.unlink()
        raise RuntimeError(f"ffmpeg failed with exit code {return_code}: {output_path}")
    temp_path.replace(output_path)


def render_videos(
    data_dirs: list[Path],
    out_dir: Path,
    camera: str,
    fps: float,
    tasks: set[str] | None = None,
    max_demos_per_task: int | None = None,
) -> list[EpisodeRecord]:
    h5py = import_h5py()
    records = limit_records_per_task(
        collect_episode_records(data_dirs, out_dir, camera, fps, tasks),
        max_demos_per_task,
    )

    rendered = 0
    skipped = 0
    for record in records:
        if record.video_path.exists():
            skipped += 1
            continue
        with h5py.File(record.hdf5_path, "r") as f:
            if record.hdf5_format == "aggregate":
                assert record.hdf5_demo_key is not None
                group_or_root = f["data"][record.hdf5_demo_key]
            else:
                group_or_root = f
            frames = read_frames(f, group_or_root, camera)
        write_mp4_h264(frames, record.video_path, fps)
        rendered += 1

    print(f"Episodes selected: {len(records)}")
    print(f"Videos rendered: {rendered}")
    print(f"Videos skipped existing: {skipped}")
    return records


def write_jsonl(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def build_manifest(
    data_dirs: list[Path],
    out_dir: Path,
    camera: str,
    fps: float,
    tasks: set[str] | None = None,
    max_demos_per_task: int | None = None,
) -> Path:
    records = limit_records_per_task(
        collect_episode_records(data_dirs, out_dir, camera, fps, tasks),
        max_demos_per_task,
    )
    rows = [record.to_manifest_row() for record in records]
    manifest_path = out_dir.expanduser().resolve() / "manifest.jsonl"
    write_jsonl(rows, manifest_path)
    print(f"Manifest rows: {len(rows)}")
    print(f"Wrote manifest: {manifest_path}")
    return manifest_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render RoboCasa HDF5 episodes to MP4 and build manifest.jsonl.",
    )
    parser.add_argument(
        "--data-dirs",
        type=Path,
        nargs="+",
        required=True,
        help="One or more RoboCasa HDF5 roots or files.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("outputs/robocasa_annotations"),
    )
    parser.add_argument(
        "--camera",
        default="primary",
        help="Camera shorthand or concrete key: primary, secondary, wrist.",
    )
    parser.add_argument("--fps", type=float, default=20.0)
    parser.add_argument(
        "--tasks",
        default=None,
        help="Optional comma-separated task names, e.g. PnPCounterToSink,TurnOnStove.",
    )
    parser.add_argument(
        "--max-demos-per-task",
        type=int,
        default=None,
        help="Optional cap after deduplication and task filtering.",
    )
    parser.add_argument(
        "--manifest-only",
        action="store_true",
        help="Write manifest.jsonl without rendering missing MP4 files.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.fps <= 0:
        raise ValueError("--fps must be positive")
    tasks = parse_tasks(args.tasks)
    out_dir = args.out_dir.expanduser().resolve()

    if not args.manifest_only:
        render_videos(
            data_dirs=args.data_dirs,
            out_dir=out_dir,
            camera=args.camera,
            fps=args.fps,
            tasks=tasks,
            max_demos_per_task=args.max_demos_per_task,
        )
    build_manifest(
        data_dirs=args.data_dirs,
        out_dir=out_dir,
        camera=args.camera,
        fps=args.fps,
        tasks=tasks,
        max_demos_per_task=args.max_demos_per_task,
    )


if __name__ == "__main__":
    main()
