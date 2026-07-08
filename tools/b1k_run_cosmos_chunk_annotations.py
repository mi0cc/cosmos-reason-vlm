#!/usr/bin/env python3
"""Prepare and run Cosmos-Reason2 chunk-level annotation commands."""

from __future__ import annotations

import argparse
import json
import shlex
import shutil
import subprocess
from pathlib import Path
from typing import Any


DEFAULT_CHUNKS_MANIFEST = Path("outputs/b1k_annotations/chunks_manifest.jsonl")
DEFAULT_OUT_DIR = Path("outputs/b1k_annotations")
DEFAULT_PROMPT_TEMPLATE = Path("prompts/b1k_chunk_state_subtask_json.yaml")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate concrete prompts and run Cosmos chunk annotations.",
    )
    parser.add_argument("--chunks-manifest", type=Path, default=DEFAULT_CHUNKS_MANIFEST)
    parser.add_argument(
        "--mode",
        choices=("dry-run", "offline", "online"),
        default="dry-run",
    )
    parser.add_argument("--max-chunks", type=int, default=None)
    parser.add_argument("--fps", type=float, default=4)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--prompt-template", type=Path, default=DEFAULT_PROMPT_TEMPLATE)
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def yaml_scalar(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)


def render_template(template: str, row: dict[str, Any]) -> str:
    replacements = {
        "{{task_instruction}}": yaml_scalar(row["task_instruction"]),
        "{{task_name}}": yaml_scalar(row["task_name"]),
        "{{task_dir}}": yaml_scalar(row["task_dir"]),
        "{{episode_id}}": yaml_scalar(row["episode_id"]),
        "{{chunk_id}}": str(row["chunk_id"]),
        "{{start_sec}}": f"{float(row['start_sec']):.3f}",
        "{{end_sec}}": f"{float(row['end_sec']):.3f}",
    }
    rendered = template
    for key, value in replacements.items():
        rendered = rendered.replace(key, value)
    return rendered


def concrete_prompt_path(out_dir: Path, row: dict[str, Any]) -> Path:
    episode_key = f"{row['task_dir']}_{row['episode_id']}"
    return (
        out_dir
        / "prompts_concrete"
        / episode_key
        / f"chunk_{int(row['chunk_id']):03d}.yaml"
    )


def raw_log_path(out_dir: Path, row: dict[str, Any]) -> Path:
    episode_key = f"{row['task_dir']}_{row['episode_id']}"
    return out_dir / "chunk_raw" / episode_key / f"chunk_{int(row['chunk_id']):03d}.log"


def raw_output_dir(out_dir: Path, row: dict[str, Any]) -> Path:
    episode_key = f"{row['task_dir']}_{row['episode_id']}"
    return (
        out_dir
        / "chunk_raw"
        / episode_key
        / f"chunk_{int(row['chunk_id']):03d}_output"
    )


def write_concrete_prompt(template: str, out_dir: Path, row: dict[str, Any]) -> Path:
    path = concrete_prompt_path(out_dir, row)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_template(template, row), encoding="utf-8")
    return path


def build_command(
    mode: str,
    prompt_path: Path,
    chunk_path: Path,
    fps: float,
    port: int,
    output_dir: Path,
) -> list[str]:
    if mode == "offline":
        return [
            "cosmos-reason2-inference",
            "offline",
            "-i",
            str(prompt_path),
            "--videos",
            str(chunk_path),
            "--fps",
            f"{fps:g}",
            "-o",
            str(output_dir),
        ]
    if mode == "online":
        return [
            "cosmos-reason2-inference",
            "online",
            "--port",
            str(port),
            "-i",
            str(prompt_path),
            "--videos",
            str(chunk_path),
            "--fps",
            f"{fps:g}",
        ]
    raise ValueError(f"Unsupported execution mode: {mode}")


def print_command(command: list[str]) -> None:
    print(" ".join(shlex.quote(part) for part in command))


def run_command(command: list[str], log_path: Path) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log_file:
        result = subprocess.run(
            command,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            text=True,
        )
    return result.returncode


def main() -> None:
    args = parse_args()
    chunks_manifest = args.chunks_manifest.expanduser().resolve()
    out_dir = args.out_dir.expanduser().resolve()
    prompt_template_path = args.prompt_template.expanduser().resolve()
    template = prompt_template_path.read_text(encoding="utf-8")
    rows = read_jsonl(chunks_manifest)
    if args.max_chunks is not None:
        rows = rows[: args.max_chunks]

    cosmos_path = shutil.which("cosmos-reason2-inference")
    if args.mode != "dry-run" and not cosmos_path:
        print("BLOCKER: cosmos-reason2-inference was not found on PATH.")
        print("Dry-run command generation still works with --mode dry-run.")
        return
    if args.mode == "dry-run" and not cosmos_path:
        print("NOTE: cosmos-reason2-inference was not found on PATH.")

    prepared = 0
    skipped_logs = 0
    executed = 0
    failed = 0
    first_log: Path | None = None
    for row in rows:
        prompt_path = write_concrete_prompt(template, out_dir, row)
        output_dir = raw_output_dir(out_dir, row)
        log_path = raw_log_path(out_dir, row)
        command = build_command(
            "offline" if args.mode == "dry-run" else args.mode,
            prompt_path,
            Path(row["chunk_path"]).expanduser().resolve(),
            args.fps,
            args.port,
            output_dir,
        )
        print_command(command)
        prepared += 1

        if args.mode == "dry-run":
            continue
        if log_path.exists():
            skipped_logs += 1
            if first_log is None:
                first_log = log_path
            print(f"Skipping existing raw log: {log_path}")
            continue

        output_dir.mkdir(parents=True, exist_ok=True)
        returncode = run_command(command, log_path)
        executed += 1
        if first_log is None:
            first_log = log_path
        if returncode != 0:
            failed += 1
            print(f"Command failed with exit code {returncode}; log: {log_path}")

    print(f"Chunks prepared: {prepared}")
    print(f"Commands executed: {executed}")
    print(f"Existing logs skipped: {skipped_logs}")
    print(f"Failed commands: {failed}")
    if first_log:
        print(f"First raw log: {first_log}")


if __name__ == "__main__":
    main()
