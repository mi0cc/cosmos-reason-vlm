#!/usr/bin/env python3
"""Visualize and diagnose Cosmos-Reason2 bbox grounding logs."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont


CSV_COLUMNS = [
    "frame_id",
    "image_path",
    "bbox_x1",
    "bbox_y1",
    "bbox_x2",
    "bbox_y2",
    "center_x",
    "center_y",
    "area_ratio",
    "valid",
    "parse_ok",
    "warning",
]


@dataclass
class BboxRecord:
    frame_id: int
    image_path: Path
    log_path: Path
    bbox: list[float] | None
    center: tuple[float, float] | None
    area_ratio: float | None
    valid: bool
    parse_ok: bool
    warnings: list[str]


def frame_id_from_path(path: Path) -> int:
    numbers = re.findall(r"\d+", path.stem)
    if not numbers:
        raise ValueError(f"Cannot infer frame id from {path}")
    return int(numbers[-1])


def find_image_for_log(log_path: Path, image_dir: Path) -> Path:
    frame_id = frame_id_from_path(log_path)
    candidates = [
        image_dir / f"{frame_id}.png",
        image_dir / f"{frame_id:04d}.png",
        image_dir / f"frame_{frame_id:04d}.png",
        image_dir / f"frame_{frame_id}.png",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"No image found for {log_path.name}; tried: "
        + ", ".join(str(c) for c in candidates)
    )


def extract_json_text(text: str) -> str | None:
    answer = re.search(r"<answer>\s*(.*?)\s*</answer>", text, re.S)
    if answer:
        text = answer.group(1)

    fenced_blocks = re.findall(r"```(?:json)?\s*(.*?)\s*```", text, re.S)
    search_texts = fenced_blocks or [text]

    for block in search_texts:
        starts = [i for i in (block.find("{"), block.find("[")) if i != -1]
        if not starts:
            continue
        start = min(starts)
        end = max(block.rfind("}"), block.rfind("]"))
        if end > start:
            return block[start : end + 1].strip()
    return None


def parse_prediction(log_path: Path) -> tuple[dict[str, Any] | None, bool, list[str]]:
    text = log_path.read_text(errors="replace")
    json_text = extract_json_text(text)
    warnings: list[str] = []
    if json_text is None:
        return None, False, ["missing_json"]

    try:
        parsed = json.loads(json_text)
        if isinstance(parsed, dict):
            return parsed, True, warnings
        warnings.append("json_not_object")
        return None, False, warnings
    except json.JSONDecodeError as exc:
        warnings.append(f"json_parse_failed:{exc.msg}")

    # Keep strict parse_ok=false, but salvage bbox when possible so invalid model
    # outputs can still be visually inspected.
    bbox_match = re.search(r'"bbox_xyxy"\s*:\s*\[([^\]]+)\]', json_text)
    if not bbox_match:
        return None, False, warnings

    try:
        bbox = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", bbox_match.group(1))]
    except ValueError:
        return None, False, warnings + ["bbox_salvage_failed"]
    if len(bbox) != 4:
        return None, False, warnings + ["bbox_salvage_wrong_length"]
    warnings.append("bbox_salvaged_from_invalid_json")
    return {"bbox_xyxy": bbox}, False, warnings


def as_bbox(value: Any) -> list[float] | None:
    if not isinstance(value, list) or len(value) != 4:
        return None
    try:
        return [float(v) for v in value]
    except (TypeError, ValueError):
        return None


def validate_bbox(
    bbox: list[float] | None, width: int, height: int, warnings: list[str]
) -> tuple[bool, tuple[float, float] | None, float | None]:
    if bbox is None:
        warnings.append("missing_bbox")
        return False, None, None

    x1, y1, x2, y2 = bbox
    valid = True
    if not all(math.isfinite(v) for v in bbox):
        warnings.append("non_finite_coordinate")
        valid = False
    if not x1 < x2:
        warnings.append("x1_not_less_than_x2")
        valid = False
    if not y1 < y2:
        warnings.append("y1_not_less_than_y2")
        valid = False
    if x1 < 0 or y1 < 0 or x2 > width or y2 > height:
        warnings.append("coordinates_outside_image_bounds")
        valid = False

    if x1 < x2 and y1 < y2:
        center = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
        area_ratio = ((x2 - x1) * (y2 - y1)) / float(width * height)
    else:
        center = None
        area_ratio = None
    return valid, center, area_ratio


def draw_overlay(
    image_path: Path,
    output_path: Path,
    record: BboxRecord,
    image_size: tuple[int, int],
) -> None:
    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    width, height = image_size

    color = (0, 220, 80) if record.valid and record.parse_ok else (255, 70, 40)
    if record.bbox is not None:
        x1, y1, x2, y2 = record.bbox
        clipped = [
            max(0, min(width - 1, x1)),
            max(0, min(height - 1, y1)),
            max(0, min(width - 1, x2)),
            max(0, min(height - 1, y2)),
        ]
        if clipped[0] < clipped[2] and clipped[1] < clipped[3]:
            draw.rectangle(clipped, outline=color, width=3)

    if record.center is not None:
        cx, cy = record.center
        r = 5
        draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(60, 160, 255))

    label = f"frame={record.frame_id} valid={record.valid} parse_ok={record.parse_ok}"
    if record.area_ratio is not None:
        label += f" area={record.area_ratio:.4f}"
    if record.warnings:
        label += " " + ";".join(record.warnings[:3])
    font = ImageFont.load_default()
    text_bbox = draw.textbbox((8, 8), label, font=font)
    draw.rectangle(text_bbox, fill=(0, 0, 0))
    draw.text((8, 8), label, fill=(255, 255, 255), font=font)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)


def process_pair(image_path: Path, log_path: Path, output_dir: Path) -> BboxRecord:
    frame_id = frame_id_from_path(image_path)
    image = Image.open(image_path)
    width, height = image.size
    parsed, parse_ok, warnings = parse_prediction(log_path)
    bbox = as_bbox(parsed.get("bbox_xyxy") if parsed else None)
    valid, center, area_ratio = validate_bbox(bbox, width, height, warnings)

    record = BboxRecord(
        frame_id=frame_id,
        image_path=image_path,
        log_path=log_path,
        bbox=bbox,
        center=center,
        area_ratio=area_ratio,
        valid=valid,
        parse_ok=parse_ok,
        warnings=warnings,
    )
    draw_overlay(
        image_path=image_path,
        output_path=output_dir / f"frame_{frame_id:04d}_bbox.png",
        record=record,
        image_size=(width, height),
    )
    return record


def add_trajectory_warnings(records: list[BboxRecord], jump_ratio: float) -> None:
    previous: BboxRecord | None = None
    for record in sorted(records, key=lambda r: r.frame_id):
        if previous and previous.center and record.center:
            with Image.open(record.image_path) as image:
                width, height = image.size
            diagonal = math.hypot(width, height)
            jump = math.hypot(
                record.center[0] - previous.center[0],
                record.center[1] - previous.center[1],
            )
            if jump > jump_ratio * diagonal:
                record.warnings.append(f"sudden_center_jump:{jump:.1f}px")
        if record.center is not None:
            previous = record


def write_summary(records: list[BboxRecord], csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for record in sorted(records, key=lambda r: r.frame_id):
            bbox = record.bbox or ["", "", "", ""]
            center = record.center or ("", "")
            writer.writerow(
                {
                    "frame_id": record.frame_id,
                    "image_path": str(record.image_path),
                    "bbox_x1": bbox[0],
                    "bbox_y1": bbox[1],
                    "bbox_x2": bbox[2],
                    "bbox_y2": bbox[3],
                    "center_x": center[0],
                    "center_y": center[1],
                    "area_ratio": ""
                    if record.area_ratio is None
                    else f"{record.area_ratio:.8f}",
                    "valid": record.valid,
                    "parse_ok": record.parse_ok,
                    "warning": ";".join(record.warnings),
                }
            )


def print_diagnostics(records: list[BboxRecord]) -> None:
    invalid = sum(not r.valid for r in records)
    parse_failures = sum(not r.parse_ok for r in records)
    missing_json = sum("missing_json" in r.warnings for r in records)
    jumps = sum(any(w.startswith("sudden_center_jump") for w in r.warnings) for r in records)
    ratios = [r.area_ratio for r in records if r.area_ratio is not None]
    print(f"processed={len(records)}")
    print(f"invalid_coordinate_count={invalid}")
    print(f"parse_failure_count={parse_failures}")
    print(f"missing_json_count={missing_json}")
    print(f"sudden_center_jump_count={jumps}")
    if ratios:
        print(
            "area_ratio_min/median/max="
            f"{min(ratios):.6f}/"
            f"{sorted(ratios)[len(ratios) // 2]:.6f}/"
            f"{max(ratios):.6f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=Path, help="Single image path.")
    parser.add_argument("--log", type=Path, help="Single corresponding log path.")
    parser.add_argument(
        "--image-dir",
        type=Path,
        default=Path("outputs/pilot/temporal_localization/video_0"),
    )
    parser.add_argument(
        "--log-dir", type=Path, default=Path("outputs/pilot/bbox_radio")
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/pilot/bbox_radio_vis"),
    )
    parser.add_argument(
        "--summary-csv",
        type=Path,
        default=Path("outputs/pilot/bbox_radio/bbox_summary.csv"),
    )
    parser.add_argument(
        "--jump-ratio",
        type=float,
        default=0.25,
        help="Warn when consecutive center jump exceeds this fraction of image diagonal.",
    )
    args = parser.parse_args()

    records: list[BboxRecord] = []
    if args.image or args.log:
        if not args.image or not args.log:
            raise SystemExit("--image and --log must be provided together")
        records.append(process_pair(args.image, args.log, args.output_dir))
    else:
        logs = sorted(args.log_dir.glob("*.log"), key=frame_id_from_path)
        if not logs:
            raise SystemExit(f"No .log files found in {args.log_dir}")
        for log_path in logs:
            image_path = find_image_for_log(log_path, args.image_dir)
            records.append(process_pair(image_path, log_path, args.output_dir))

    add_trajectory_warnings(records, args.jump_ratio)
    for record in records:
        with Image.open(record.image_path) as image:
            image_size = image.size
        draw_overlay(
            image_path=record.image_path,
            output_path=args.output_dir / f"frame_{record.frame_id:04d}_bbox.png",
            record=record,
            image_size=image_size,
        )
    write_summary(records, args.summary_csv)
    print_diagnostics(records)
    print(f"wrote_visualizations={args.output_dir}")
    print(f"wrote_summary_csv={args.summary_csv}")


if __name__ == "__main__":
    main()
