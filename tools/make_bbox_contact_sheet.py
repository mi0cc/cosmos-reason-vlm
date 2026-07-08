#!/usr/bin/env python3
"""Create a contact sheet from bbox visualization images."""

from __future__ import annotations

import argparse
import math
import re
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def frame_sort_key(path: Path) -> tuple[int, str]:
    numbers = re.findall(r"\d+", path.stem)
    if numbers:
        return int(numbers[-1]), path.name
    return 10**12, path.name


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("outputs/pilot/bbox_radio_vis"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/pilot/bbox_radio_vis/contact_sheet.png"),
    )
    parser.add_argument("--cols", type=int, default=5)
    parser.add_argument("--thumb-width", type=int, default=320)
    parser.add_argument("--padding", type=int, default=12)
    args = parser.parse_args()

    paths = sorted(args.input_dir.glob("*.png"), key=frame_sort_key)
    paths = [p for p in paths if p.name != args.output.name]
    if not paths:
        raise SystemExit(f"No visualization PNG files found in {args.input_dir}")

    font = ImageFont.load_default()
    thumbs: list[tuple[Path, Image.Image]] = []
    for path in paths:
        image = Image.open(path).convert("RGB")
        scale = args.thumb_width / image.width
        thumb_size = (args.thumb_width, max(1, round(image.height * scale)))
        image = image.resize(thumb_size, Image.Resampling.LANCZOS)
        thumbs.append((path, image))

    label_height = 18
    cell_w = args.thumb_width + args.padding
    cell_h = max(img.height for _, img in thumbs) + label_height + args.padding
    cols = max(1, args.cols)
    rows = math.ceil(len(thumbs) / cols)
    sheet = Image.new(
        "RGB",
        (cols * cell_w + args.padding, rows * cell_h + args.padding),
        (245, 245, 245),
    )
    draw = ImageDraw.Draw(sheet)

    for idx, (path, image) in enumerate(thumbs):
        row, col = divmod(idx, cols)
        x = args.padding + col * cell_w
        y = args.padding + row * cell_h
        sheet.paste(image, (x, y + label_height))
        draw.text((x, y), path.stem, fill=(0, 0, 0), font=font)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.output)
    print(f"frames={len(thumbs)}")
    print(f"wrote_contact_sheet={args.output}")


if __name__ == "__main__":
    main()
