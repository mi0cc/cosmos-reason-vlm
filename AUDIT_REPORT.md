# Cosmos-Reason2 B1K Annotation Pipeline Audit

Audit date: 2026-06-04

Pipeline root: `/gs/bs/tgi-26IBE/sagawa-mio/cosmos-reason2`

## 1. Directory Tree

Annotated top-level structure:

```text
cosmos-reason2/
|-- tools/
|   |-- b1k_prepare_annotation_manifest.py        # Stage 0: build pilot episode manifest from B1K data root
|   |-- b1k_split_video_chunks.py                 # Stage 1: split episode MP4s into overlapping chunks
|   |-- b1k_run_cosmos_chunk_annotations.py       # Stage 2: render prompts and invoke Cosmos-Reason2 inference
|   |-- b1k_parse_cosmos_json.py                  # Stage 3a: parse raw inference logs into normalized chunk JSON
|   |-- b1k_consolidate_episode_annotations.py    # Stage 3b/legacy: consolidate raw VLM subtasks into episode plans
|   |-- b1k_task_aware_canonicalize_temporal.py   # Stage 4/current: task-prior temporal canonicalization
|   |-- b1k_build_training_jsonl.py               # Legacy training JSONL builder
|   |-- b1k_build_training_jsonl_temporal_v2.py   # Current temporal v2 training JSONL builder
|   |-- b1k_annotation_quality_report.py          # Legacy quality report
|   |-- b1k_temporal_quality_report_v2.py         # Current temporal v2 quality report
|   |-- make_bbox_contact_sheet.py                # Auxiliary visualization
|   `-- visualize_cosmos_bbox.py                  # Auxiliary visualization
|-- scripts/
|   |-- run_b1k_annotation_stage3.sh              # Parse -> legacy consolidate -> legacy train JSONL -> report
|   |-- run_b1k_annotation_stage6_temporal_v2.sh  # Current temporal v2 canonicalize -> train JSONL -> report
|   |-- inference_sample.py                       # Generic sample inference helper
|   |-- quantize.py                               # Model quantization helper
|   `-- export_configs.py                         # Config export helper
|-- prompts/
|   |-- b1k_chunk_state_subtask_json.yaml         # Prompt template used by B1K chunk annotation
|   `-- *.yaml                                   # Other generic Cosmos-Reason2 prompts
|-- cosmos_reason2_utils/
|   `-- cosmos_reason2_utils/script/inference.py # `cosmos-reason2-inference` CLI entry point
|-- outputs/b1k_annotations/
|   |-- pilot_manifest.jsonl                      # 50 B1K pilot episode rows
|   |-- chunks_manifest.jsonl                     # 3572 chunk rows
|   |-- chunks/                                  # 3572 chunk MP4s
|   |-- prompts_concrete/                         # 3572 rendered per-chunk prompt YAMLs
|   |-- chunk_raw/                               # raw Cosmos logs/output dirs
|   |-- chunk_json/                              # 3572 normalized parsed chunk JSONs
|   |-- episodes/                                # 50 legacy consolidated episode JSONs
|   |-- episodes_temporal_v2/                    # 50 current canonical temporal episode JSONs
|   |-- train/                                   # legacy 3-file training JSONL set
|   |-- train_temporal_v2/                       # current 3-file training JSONL set
|   `-- reports/                                 # quality summaries and review CSVs
`-- outputs/deprecated_stage4_stage5/             # older canonicalization/training outputs
```

The initial `find ... | head -150` command mostly returns `scripts/`, `tools/`, prompt YAMLs, configs, then `.venv/` files. The pipeline-specific files are under `tools/`, `scripts/`, `prompts/b1k_chunk_state_subtask_json.yaml`, and `outputs/b1k_annotations/`.

## 2. Stage-by-Stage Breakdown

### Stage 0: Build B1K Pilot Manifest

- Script: `tools/b1k_prepare_annotation_manifest.py`
- Entry point: `main()`
- Purpose: Create the episode manifest used by chunking.
- Inputs:
  - B1K pilot root, default `/gs/bs/tgi-26IBE/sagawa-mio/b1k_pilot_5tasks`
  - Optional `pilot_selected_episodes.tsv`; otherwise scans `annotations/task-*/episode_*.json`
  - B1K annotation JSON, meta episode JSON, parquet state files, head-camera MP4s
- Outputs:
  - `outputs/b1k_annotations/pilot_manifest.jsonl`
  - One row per selected episode, keys: `annotation_path`, `episode_id`, `meta_episode_path`, `robot_state_path`, `source`, `success`, `task_dir`, `task_instruction`, `task_name`, `video_path`
- CLI args:
  - `--data-root Path`, default `/gs/bs/tgi-26IBE/sagawa-mio/b1k_pilot_5tasks`
  - `--output Path`, default `outputs/b1k_annotations/pilot_manifest.jsonl`
  - `--schema-samples int`, default `2`
  - `--video-samples int`, default `2`
- Format assumptions:
  - Videos are under `videos/{task_dir}/observation.images.rgb.head/episode_{episode_id}.mp4`
  - Robot state is `data/{task_dir}/episode_{episode_id}.parquet`

### Stage 1: Video Chunking

- Script: `tools/b1k_split_video_chunks.py`
- Entry point: `main()`
- Purpose: Split episode videos into overlapping fixed-window MP4 chunks.
- Inputs:
  - Manifest JSONL, default `outputs/b1k_annotations/pilot_manifest.jsonl`
  - `video_path` from each manifest row
  - System tools: `ffprobe` for duration, `ffmpeg` for splitting
- Outputs:
  - Chunk MP4s under `outputs/b1k_annotations/chunks/{task_dir}_{episode_id}/`
  - `outputs/b1k_annotations/chunks_manifest.jsonl`
- CLI args:
  - `--manifest Path`, default `outputs/b1k_annotations/pilot_manifest.jsonl`
  - `--chunk-sec float`, default `3.0`
  - `--stride-sec float`, default `None`; if omitted, uses `chunk_sec / 2`, so default stride is `1.5`
  - `--max-episodes int`, default `None`
  - `--out-dir Path`, default `outputs/b1k_annotations`
  - `--overwrite`
- Output row keys:
  - `episode_id`, `task_dir`, `task_name`, `task_instruction`, `video_path`, `chunk_path`, `start_sec`, `end_sec`, `chunk_id`
- Observed output:
  - `chunks_manifest.jsonl` has 3572 rows.
  - First chunk example spans `0.0` to `3.0` seconds.

### Stage 2: VLM Prompt Rendering and Cosmos-Reason2 Inference

- Script: `tools/b1k_run_cosmos_chunk_annotations.py`
- Entry point: `main()`
- Purpose: Render one concrete YAML prompt per chunk and invoke Cosmos-Reason2.
- Inputs:
  - `outputs/b1k_annotations/chunks_manifest.jsonl`
  - Prompt template `prompts/b1k_chunk_state_subtask_json.yaml`
  - Chunk MP4 files
- Outputs:
  - Concrete prompt YAMLs under `outputs/b1k_annotations/prompts_concrete/{task_dir}_{episode_id}/chunk_NNN.yaml`
  - Raw logs under `outputs/b1k_annotations/chunk_raw/{task_dir}_{episode_id}/chunk_NNN.log`
  - Offline debug output dirs under `outputs/b1k_annotations/chunk_raw/{task_dir}_{episode_id}/chunk_NNN_output`
- CLI args:
  - `--chunks-manifest Path`, default `outputs/b1k_annotations/chunks_manifest.jsonl`
  - `--mode {dry-run,offline,online}`, default `dry-run`
  - `--max-chunks int`, default `None`
  - `--fps float`, default `4`
  - `--port int`, default `8000`
  - `--out-dir Path`, default `outputs/b1k_annotations`
  - `--prompt-template Path`, default `prompts/b1k_chunk_state_subtask_json.yaml`
- Inference command generated:
  - Offline/dry-run form:
    ```bash
    cosmos-reason2-inference offline -i <prompt_yaml> --videos <chunk_mp4> --fps 4 -o <output_dir>
    ```
  - Online form:
    ```bash
    cosmos-reason2-inference online --port 8000 -i <prompt_yaml> --videos <chunk_mp4> --fps 4
    ```
- Cosmos CLI entry point:
  - Defined in `cosmos_reason2_utils/pyproject.toml`
  - `cosmos-reason2-inference = "cosmos_reason2_utils.script.inference:main"`
- Cosmos inference implementation:
  - `cosmos_reason2_utils/cosmos_reason2_utils/script/inference.py`
  - Uses `tyro.cli(Offline | Online, ...)`
  - Offline default model: `nvidia/Cosmos-Reason2-2B`
  - Reads YAML fields `system_prompt`, `user_prompt`, `sampling_params`
  - Offline uses vLLM; online uses OpenAI-compatible server API.

### Stage 3: Parse Raw VLM Outputs

- Script: `tools/b1k_parse_cosmos_json.py`
- Entry point: `main()`
- Purpose: Extract best JSON object from raw Cosmos logs and normalize missing fields.
- Inputs:
  - Raw logs, default `outputs/b1k_annotations/chunk_raw`
  - `outputs/b1k_annotations/chunks_manifest.jsonl`
- Outputs:
  - `outputs/b1k_annotations/chunk_json/{task_dir}_{episode_id}/chunk_NNN.json`
- CLI args:
  - `--raw-dir Path`, default `outputs/b1k_annotations/chunk_raw`
  - `--chunks-manifest Path`, default `outputs/b1k_annotations/chunks_manifest.jsonl`
  - `--out-dir Path`, default `outputs/b1k_annotations`
- Parser behavior:
  - Looks after the last `Assistant:` block.
  - Extracts JSON from `<answer>...</answer>`, fenced JSON, balanced braces, or raw JSON object candidates.
  - Repairs trailing commas, missing field commas, Python literals, and control characters in strings.
  - Required fields: `task_instruction`, `task_name`, `task_dir`, `episode_id`, `chunk_id`, `time_range`, `current_state`, `current_action`, `interaction_intent`, `next_subtask`, `success_condition`, `progress_status`, `dominant_phase`, `key_event`, `subtask_boundary`, `visible_objects`, `evidence`, `confidence`.
  - Adds manifest-derived defaults and writes `parse_status`, `parse_error`, `missing_fields`, `start_sec`, `end_sec`, `chunk_path`, `raw_log_path`.
- Observed quality:
  - 3572 parsed chunks.
  - 3204 successes, 368 failures.
  - Parse success rate: `0.896976483762598` (about 89.7%).

### Stage 4 Legacy: Episode Consolidation From VLM Subtasks

- Script: `tools/b1k_consolidate_episode_annotations.py`
- Entry point: `main()`
- Purpose: Build episode plans directly from VLM `next_subtask` strings.
- Inputs:
  - `outputs/b1k_annotations/chunk_json`
  - `outputs/b1k_annotations/chunks_manifest.jsonl`
- Outputs:
  - `outputs/b1k_annotations/episodes/{task_dir}_{episode_id}.json`
- CLI args:
  - `--chunk-json-dir Path`, default `outputs/b1k_annotations/chunk_json`
  - `--chunks-manifest Path`, default `outputs/b1k_annotations/chunks_manifest.jsonl`
  - `--out-dir Path`, default `outputs/b1k_annotations`
- Notes:
  - Uses fuzzy string similarity to deduplicate sequential VLM-generated subtasks.
  - This creates noisy long-form plans and is superseded by temporal v2 for the current pilot.

### Stage 4 Current: Task-Aware Temporal Canonicalization

- Script: `tools/b1k_task_aware_canonicalize_temporal.py`
- Entry point: `main()`
- Purpose: Map chunk annotations onto fixed task-prior subtask plans and preserve temporal alignment.
- Inputs:
  - `outputs/b1k_annotations/chunk_json`
  - `outputs/b1k_annotations/chunks_manifest.jsonl`
  - `outputs/b1k_annotations/pilot_manifest.jsonl`
- Outputs:
  - `outputs/b1k_annotations/episodes_temporal_v2/{task_dir}_{episode_id}.json`
- CLI args:
  - `--chunk-json-dir Path`, default `outputs/b1k_annotations/chunk_json`
  - `--chunks-manifest Path`, default `outputs/b1k_annotations/chunks_manifest.jsonl`
  - `--manifest Path`, default `outputs/b1k_annotations/pilot_manifest.jsonl`
  - `--out-dir Path`, default `outputs/b1k_annotations`
- Canonicalization design:
  - Hardcoded `TASK_PRIORS` for `task-0000`, `task-0001`, `task-0032`, `task-0035`, `task-0042`.
  - Scores each parsed chunk against each canonical prior subtask using keyword/action/object matches.
  - Enforces monotonic temporal progress via anchors.
  - Preserves failed parse chunks in the timeline.
  - Emits:
    - `task_plan_prior`
    - `observed_canonical_plan`
    - per-chunk `timeline` with `active_subtask_id`, `active_subtask`, `subtask_phase`, raw VLM fields, `remaining_plan`, parse metadata

### Stage 5 Legacy: Training JSONL Generation

- Script: `tools/b1k_build_training_jsonl.py`
- Entry point: `main()`
- Inputs:
  - `outputs/b1k_annotations/episodes`
  - `outputs/b1k_annotations/pilot_manifest.jsonl`
- Outputs:
  - `outputs/b1k_annotations/train/initial_plan_train.jsonl`
  - `outputs/b1k_annotations/train/plan_update_train.jsonl`
  - `outputs/b1k_annotations/train/action_condition_train.jsonl`
- CLI args:
  - `--episodes-dir Path`, default `outputs/b1k_annotations/episodes`
  - `--manifest Path`, default `outputs/b1k_annotations/pilot_manifest.jsonl`
  - `--out-dir Path`, default `outputs/b1k_annotations`
- Notes:
  - `target_actions` is explicitly written as `None`.

### Stage 5 Current: Temporal V2 Training JSONL Generation

- Script: `tools/b1k_build_training_jsonl_temporal_v2.py`
- Entry point: `main()`
- Inputs:
  - `outputs/b1k_annotations/episodes_temporal_v2`
- Outputs:
  - `outputs/b1k_annotations/train_temporal_v2/initial_plan_train.jsonl`
  - `outputs/b1k_annotations/train_temporal_v2/plan_update_train.jsonl`
  - `outputs/b1k_annotations/train_temporal_v2/action_condition_train.jsonl`
- CLI args:
  - `--episodes-temporal-dir Path`, default `outputs/b1k_annotations/episodes_temporal_v2`
  - `--out-dir Path`, default `outputs/b1k_annotations`
- Notes:
  - `target_actions` is explicitly written as `None`.
  - This is the training set matching the two-level temporal canonicalization described in the task context.

### Stage 6: Quality Reports

- Legacy script: `tools/b1k_annotation_quality_report.py`
  - Inputs: `chunk_json`, `episodes`, `train`
  - Outputs: `outputs/b1k_annotations/reports/quality_summary.json`, `.md`, review CSV
  - CLI args: `--chunk-json-dir`, `--episodes-dir`, `--train-dir`, `--out-dir`, `--sample-size`, `--seed`
- Current script: `tools/b1k_temporal_quality_report_v2.py`
  - Inputs: `outputs/b1k_annotations/episodes_temporal_v2`
  - Outputs: `outputs/b1k_annotations/reports/quality_summary_temporal_v2.json`, `.md`, manual review CSV
  - CLI args: `--episodes-temporal-dir`, `--out-dir`, `--manual-sample-per-task`

### Pipeline Driver Scripts

- `scripts/run_b1k_annotation_stage3.sh`
  - Runs parse, legacy consolidation, legacy JSONL generation, and legacy quality report.
- `scripts/run_b1k_annotation_stage6_temporal_v2.sh`
  - Runs current task-aware temporal canonicalization, temporal v2 JSONL generation, and temporal v2 quality report.

No single shell script was found for Stage 0-2 end-to-end manifest/chunk/inference. Those stages are independent tool invocations.

## 3. VLM Prompt Template

Prompt file: `prompts/b1k_chunk_state_subtask_json.yaml`

Full template:

```yaml
system_prompt: |
  You are a robot task annotation analyst for BEHAVIOR-1K demonstration videos.

  Analyze the short video clip and infer the robot's current state, current action, interaction intent, and next subtask. Focus on intention-level robot-object interaction, not generic arm motion.

  Bad: "the robot arm moves."
  Good: "the gripper moves toward the radio button to turn it on."

  Rules:
  - Use only visible evidence from the clip and the provided task metadata.
  - Do not invent invisible objects.
  - Keep current_state and current_action concise.
  - The success_condition must be visually checkable.
  - Set key_event=true only when the clip contains a meaningful state change, such as grasping, releasing, pressing, turning, placing, opening, closing, chopping, or object movement caused by the robot.
  - For long approach motions, use dominant_phase="approach" and key_event=false unless the robot reaches or contacts the target object.
  - If uncertain, set progress_status="uncertain" and confidence below 0.5.
  - Output JSON only. Do not output markdown, comments, or explanation.

  Return exactly one JSON object with this schema:
  {
    "task_instruction": "...",
    "task_name": "...",
    "task_dir": "...",
    "episode_id": "...",
    "chunk_id": 0,
    "time_range": {"start_sec": 0.0, "end_sec": 3.0},
    "current_state": "...",
    "current_action": "...",
    "interaction_intent": "...",
    "next_subtask": "...",
    "success_condition": "...",
    "progress_status": "not_started/in_progress/succeeded/failed/uncertain",
    "dominant_phase": "approach/manipulation/placement/verification/idle/uncertain",
    "key_event": true,
    "subtask_boundary": "start/middle/end/none/uncertain",
    "visible_objects": ["..."],
    "evidence": "...",
    "confidence": 0.0
  }

user_prompt: |
  Task metadata:
  - task_instruction: {{task_instruction}}
  - task_name: {{task_name}}
  - task_dir: {{task_dir}}
  - episode_id: {{episode_id}}
  - chunk_id: {{chunk_id}}
  - time_range: {"start_sec": {{start_sec}}, "end_sec": {{end_sec}}}

  Analyze this video chunk for chunk-level annotation. Fill every schema field. Copy the task metadata values exactly into the output JSON. Output JSON only.

sampling_params:
  temperature: 0.0
  top_p: 1.0
  max_tokens: 1024
```

B1K-specific assumptions in the prompt:

- It explicitly frames the role as a BEHAVIOR-1K demonstration video analyst.
- The example action mentions a radio button, matching the `task-0000` pilot task.
- The schema requires `task_dir`, which in this pilot is a B1K-style task identifier such as `task-0000`.
- The prompt expects task metadata generated by the B1K manifest (`task_instruction`, `task_name`, `task_dir`, `episode_id`, `chunk_id`, `time_range`).
- The phase vocabulary is generic enough for manipulation tasks, but the examples of state changes (`pressing`, `turning`, `placing`, `opening`, `closing`, `chopping`) align closely with the five B1K pilot tasks.

## 4. B1K-Specific Hardcoding List

Search command equivalent:

```bash
rg -n "b1k|B1K|BEHAVIOR|behavior|parquet|R1Pro|LeRobot|lerobot|head_camera|head|wrist_camera|23.*dim|256.*dim|observation\.images\.rgb\.head|task-000" \
  tools prompts scripts configs -g "*.py" -g "*.yaml" -g "*.sh"
```

Findings:

- B1K naming and output roots:
  - Most B1K pipeline scripts are named `b1k_*`.
  - Default output roots are hardcoded to `outputs/b1k_annotations`.
  - Driver scripts use `outputs/b1k_annotations` directly.
- Data root:
  - `tools/b1k_prepare_annotation_manifest.py` hardcodes `DEFAULT_DATA_ROOT = Path("/gs/bs/tgi-26IBE/sagawa-mio/b1k_pilot_5tasks")`.
- Camera/video layout:
  - `tools/b1k_prepare_annotation_manifest.py` hardcodes `VIDEO_REL_DIR = Path("observation.images.rgb.head")`.
  - Manifest output uses `videos/{task_dir}/observation.images.rgb.head/episode_{episode_id}.mp4`.
  - No wrist-camera support was found in the B1K tools.
- State format:
  - `tools/b1k_prepare_annotation_manifest.py` expects robot state at `data/{task_dir}/episode_{episode_id}.parquet`.
  - The manifest and action-condition JSONL preserve `robot_state_path`, but no code currently loads state/action arrays into `target_actions`.
- Prompt:
  - `prompts/b1k_chunk_state_subtask_json.yaml` says `BEHAVIOR-1K demonstration videos`.
  - `tools/b1k_run_cosmos_chunk_annotations.py` defaults to that B1K prompt template.
- Fixed task priors:
  - `tools/b1k_task_aware_canonicalize_temporal.py` hardcodes `TASK_PRIORS` for only:
    - `task-0000`: turning on radio
    - `task-0001`: picking up trash
    - `task-0032`: wash a baseball cap
    - `task-0035`: attach a camera to a tripod
    - `task-0042`: chop an onion
  - Episodes whose `task_dir` is not in `TASK_PRIORS` are skipped by temporal v2 canonicalization.
- Task-specific repair logic:
  - `tools/b1k_task_aware_canonicalize_temporal.py` has special logic for `task-0001` repeated trash cycles and a `trash_item_count_uncertain` flag.
- B1K labels in descriptions/report titles:
  - Tool docstrings and argparse descriptions repeatedly say B1K.
  - Quality report markdown titles say `B1K Annotation Quality Summary` and `B1K Temporal V2 Quality Summary`.
- Not found in pipeline scripts/YAML:
  - No direct hardcoded `R1Pro`.
  - No direct hardcoded `LeRobot`/`lerobot`.
  - No direct hardcoded `23 dim` or `256 dim`.
  - No `wrist_camera`.

## 5. JSONL Quality Summary

Two sets of the three training JSONLs exist:

```text
outputs/b1k_annotations/train/
outputs/b1k_annotations/train_temporal_v2/
```

Both have the same row counts:

```text
50    initial_plan_train.jsonl
3572  plan_update_train.jsonl
3572  action_condition_train.jsonl
```

The current/recommended set is `outputs/b1k_annotations/train_temporal_v2/`, because it is built from `episodes_temporal_v2/` and implements the two-level canonicalization.

### Parse and Temporal Quality

From `outputs/b1k_annotations/reports/quality_summary.json` and `quality_summary_temporal_v2.json`:

- Parsed chunks: 3572
- Parse successes: 3204
- Parse failures: 368
- Parse success rate: `0.896976483762598`
- Episodes: 50
- Failed parse chunks preserved in temporal v2: 368
- Chunks with null `active_subtask_id`: 0

### `train_temporal_v2/initial_plan_train.jsonl`

- Rows: 50
- Keys:
  - `episode_id`
  - `initial_observation`
  - `target_initial_plan`
  - `task_dir`
  - `task_instruction`
- Null-field counts:
  - none
- Sample entry:

```json
{
  "episode_id": "00001260",
  "task_dir": "task-0000",
  "task_instruction": "turning on radio",
  "initial_observation": "The red radio is stationary on the glass table in the center of the room. The robot's hands are not visible initially but appear at the bottom of the frame, \nsuggesting preparation to interact with the radio. The environment remains static with no other changes observed. The robot's hands move into the frame from the bottom, indicating an intention to reach for the radio on the table. No physical contact has been made yet, and \nthe radio remains untouched on the table surface. The robot appears to be preparing to grasp or manipulate the radio to turn it on as per the task instruction.",
  "target_initial_plan": [
    {"subtask_id": 1, "subtask": "approach radio", "observed": true, "start_sec": 0.0, "end_sec": 27.0},
    {"subtask_id": 2, "subtask": "grasp or contact radio", "observed": true, "start_sec": 25.5, "end_sec": 28.5},
    {"subtask_id": 3, "subtask": "turn on radio", "observed": true, "start_sec": 27.0, "end_sec": 40.567}
  ]
}
```

### `train_temporal_v2/plan_update_train.jsonl`

- Rows: 3572
- Keys:
  - `active_subtask`
  - `active_subtask_id`
  - `chunk_id`
  - `current_observation`
  - `dominant_phase`
  - `end_sec`
  - `episode_id`
  - `key_event`
  - `previous_plan`
  - `progress_status`
  - `start_sec`
  - `subtask_phase`
  - `target_current_action`
  - `target_remaining_plan`
  - `target_state`
  - `task_dir`
- Null-field counts:
  - `key_event`: 442
- Sample entry:

```json
{
  "episode_id": "00001260",
  "task_dir": "task-0000",
  "chunk_id": 0,
  "start_sec": 0.0,
  "end_sec": 3.0,
  "active_subtask_id": 1,
  "active_subtask": "approach radio",
  "current_observation": "The red radio is stationary on the glass table in the center of the room. The robot's hands are not visible initially but appear at the bottom of the frame, \nsuggesting preparation to interact with the radio. The environment remains static with no other changes observed. The robot's hands move into the frame from the bottom, indicating an intention to reach for the radio on the table. No physical contact has been made yet, and \nthe radio remains untouched on the table surface. The robot appears to be preparing to grasp or manipulate the radio to turn it on as per the task instruction.",
  "previous_plan": ["approach radio", "grasp or contact radio", "turn on radio"],
  "target_state": "The red radio is stationary on the glass table in the center of the room. The robot's hands are not visible initially but appear at the bottom of the frame, \nsuggesting preparation to interact with the radio. The environment remains static with no other changes observed.",
  "target_current_action": "The robot's hands move into the frame from the bottom, indicating an intention to reach for the radio on the table. No physical contact has been made yet, and \nthe radio remains untouched on the table surface. The robot appears to be preparing to grasp or manipulate the radio to turn it on as per the task instruction.",
  "target_remaining_plan": ["approach radio", "grasp or contact radio", "turn on radio"],
  "progress_status": "in_progress",
  "subtask_phase": "start",
  "dominant_phase": "approach",
  "key_event": false
}
```

### `train_temporal_v2/action_condition_train.jsonl`

- Rows: 3572
- Keys:
  - `active_subtask_id`
  - `chunk_id`
  - `current_observation`
  - `current_subtask`
  - `end_sec`
  - `episode_id`
  - `remaining_plan`
  - `robot_state_path`
  - `start_sec`
  - `target_actions`
  - `task_dir`
- Null-field counts:
  - `target_actions`: 3572
- Confirmation:
  - `target_actions` is null in all 3572 rows.
- Sample entry:

```json
{
  "episode_id": "00001260",
  "task_dir": "task-0000",
  "chunk_id": 0,
  "start_sec": 0.0,
  "end_sec": 3.0,
  "active_subtask_id": 1,
  "current_subtask": "approach radio",
  "current_observation": "The red radio is stationary on the glass table in the center of the room. The robot's hands are not visible initially but appear at the bottom of the frame, \nsuggesting preparation to interact with the radio. The environment remains static with no other changes observed. The robot's hands move into the frame from the bottom, indicating an intention to reach for the radio on the table. No physical contact has been made yet, and \nthe radio remains untouched on the table surface. The robot appears to be preparing to grasp or manipulate the radio to turn it on as per the task instruction.",
  "remaining_plan": ["approach radio", "grasp or contact radio", "turn on radio"],
  "robot_state_path": "/gs/bs/tgi-26IBE/sagawa-mio/b1k_pilot_5tasks/data/task-0000/episode_00001260.parquet",
  "target_actions": null
}
```

### Temporal Monotonicity Spot Check

For three episodes in `train_temporal_v2/plan_update_train.jsonl`, the sequence of `active_subtask_id` is non-decreasing:

```text
task-0000_00001260 non_decreasing=True
[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 3, 3, 3, 3, 3, 3, 3, 3, 3]

task-0000_00001440 non_decreasing=True
[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 3, 3, 3, 3, 3]

task-0000_00001470 non_decreasing=True
[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 3, 3, 3, 3]
```

### Canonical Plans for the Five Pilot Tasks

These are from one representative episode per task in `train_temporal_v2/initial_plan_train.jsonl`.

#### `task-0000`: turning on radio

Representative episode: `00001260`

```text
1. approach radio                         observed=True  start=0.0    end=27.0
2. grasp or contact radio                 observed=True  start=25.5   end=28.5
3. turn on radio                          observed=True  start=27.0   end=40.567
```

#### `task-0001`: picking up trash

Representative episode: `00011770`

```text
1. prepare or grasp trash bin             observed=True   start=0.0   end=7.5
2. search for first trash item            observed=True   start=6.0   end=28.5
3. pick up first trash item               observed=True   start=27.0  end=69.0
4. place first trash item into bin        observed=True   start=67.5  end=72.0
5. search for second trash item           observed=True   start=70.5  end=76.5
6. pick up second trash item              observed=False  start=None  end=None
7. place second trash item into bin       observed=False  start=None  end=None
8. search for third trash item            observed=False  start=None  end=None
9. pick up third trash item               observed=False  start=None  end=None
10. place third trash item into bin       observed=True   start=75.0  end=76.967
```

#### `task-0032`: wash a baseball cap

Representative episode: `00320970`

```text
1. approach baseball cap                  observed=True  start=0.0    end=67.5
2. grasp baseball cap                     observed=True  start=66.0   end=135.0
3. open washing machine door              observed=True  start=133.5  end=136.5
4. place baseball cap in washing machine  observed=True  start=135.0  end=177.0
5. close washing machine door if visible  observed=True  start=175.5  end=181.5
6. start washing machine                  observed=True  start=180.0  end=226.1
```

#### `task-0035`: attach a camera to a tripod

Representative episode: `00350530`

```text
1. approach camera                        observed=True  start=0.0   end=54.0
2. grasp camera                           observed=True  start=52.5  end=55.5
3. approach tripod                        observed=True  start=54.0  end=58.5
4. align camera with tripod               observed=True  start=57.0  end=63.0
5. attach camera to tripod                observed=True  start=61.5  end=69.0
6. verify attachment                      observed=True  start=67.5  end=72.634
```

#### `task-0042`: chop an onion

Representative episode: `00420290`

```text
1. grasp knife                            observed=True  start=0.0    end=22.5
2. grasp onion                            observed=True  start=21.0   end=51.0
3. place onion on cutting board           observed=True  start=49.5   end=78.0
4. position knife over onion              observed=True  start=76.5   end=138.0
5. chop onion                             observed=True  start=136.5  end=138.6
```

## 6. Reusability Verdict for RoboCasa

### Reusable As-Is

- Cosmos-Reason2 inference wrapper:
  - `cosmos_reason2_utils/cosmos_reason2_utils/script/inference.py`
  - The generic `cosmos-reason2-inference` CLI is not B1K-specific.
- Prompt rendering mechanics:
  - `tools/b1k_run_cosmos_chunk_annotations.py` can be reused with minor renaming if the chunk manifest has compatible metadata fields.
- JSON extraction and repair:
  - `tools/b1k_parse_cosmos_json.py` is largely reusable because it parses generic model logs into the requested schema and repairs common JSON issues.
- Quality-report patterns:
  - The summary/report scripts are structurally reusable, but names and some task-specific checks should be generalized.
- Chunking mechanics:
  - The ffmpeg splitting logic in `tools/b1k_split_video_chunks.py` is reusable for MP4 episode videos.

### Needs Modification for RoboCasa

- Manifest builder:
  - Rewrite or generalize `tools/b1k_prepare_annotation_manifest.py` to read RoboCasa episode metadata, simulator task names, camera paths, and state/action storage.
  - Replace the hardcoded B1K data root and `observation.images.rgb.head` path.
- Prompt template:
  - Replace `BEHAVIOR-1K demonstration videos` with RoboCasa wording.
  - Remove or generalize the radio-specific example.
  - Decide whether RoboCasa needs extra metadata fields such as environment layout, object handles, language instruction, camera name, or simulator episode id.
- Chunk manifest schema:
  - Keep `episode_id`, `task_name`, `task_instruction`, `chunk_path`, `start_sec`, `end_sec`, `chunk_id`.
  - Replace B1K `task_dir` semantics with either `task_id`, `task_name`, or a stable RoboCasa task key.
- Temporal canonicalization:
  - `tools/b1k_task_aware_canonicalize_temporal.py` needs task priors for RoboCasa tasks or a non-hardcoded source of canonical plans.
  - The keyword/action/object dictionaries may remain useful but need RoboCasa object vocabularies.
- Action-condition training:
  - `tools/b1k_build_training_jsonl_temporal_v2.py` must be extended to load RoboCasa state/action trajectories and fill `target_actions`.
  - Current output only carries `robot_state_path` and sets `target_actions` to null.
- Camera selection:
  - RoboCasa may have multiple RGB views. The pipeline needs camera selection/configuration rather than assuming head camera.

### Needs Rewriting

- Task-prior table and task-specific repair logic:
  - The `TASK_PRIORS` table is entirely B1K pilot-specific.
  - The `task-0001` repeated-trash heuristic is not portable.
- B1K path discovery:
  - The B1K manifest builder's path convention should not be adapted by patching strings; RoboCasa should get a separate manifest builder or a dataset adapter abstraction.
- Low-level action target extraction:
  - There is no implementation to align chunk time windows to action vectors.
  - For RoboCasa, this should be implemented against the simulator dataset's native timestep/fps/action schema, then used to populate `target_actions`.

### Recommended Adaptation Shape

1. Introduce a dataset-neutral chunk manifest schema:
   - `dataset`, `task_id`, `task_name`, `task_instruction`, `episode_id`, `video_path`, `chunk_path`, `start_sec`, `end_sec`, `chunk_id`, optional `state_path`, optional `action_path`, optional `camera_name`.
2. Keep the chunking, prompt rendering, inference, and parser stages mostly intact.
3. Replace B1K prompt text with a RoboCasa prompt template while preserving the JSON output schema if downstream training should remain compatible.
4. Replace hardcoded `TASK_PRIORS` with either:
   - a RoboCasa task-plan YAML/JSON registry, or
   - an episode-level canonical-plan generation step followed by monotonic alignment.
5. Implement action extraction:
   - Convert chunk `(start_sec, end_sec)` to simulator timesteps.
   - Fill `target_actions` with the corresponding low-level action segment or a summary/conditioned target format.
6. Rename B1K-specific scripts or add dataset-specific wrappers so B1K and RoboCasa can coexist without hidden path/task assumptions.

Bottom line: the Cosmos inference, JSON parser, chunking mechanics, and JSONL skeleton are reusable. The manifest builder, prompt wording, temporal canonicalization priors, and action target generation are the main RoboCasa adaptation work. The largest missing functional piece is `target_actions`, which is null for every current action-condition row.
