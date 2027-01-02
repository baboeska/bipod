# Bipod Video

**Bipod Video** is an AI-powered video event extractor (sharing `modules/` with `bipod-live.py` and `bipod-image.py`) that scans video files, detects and tracks objects, saves evidence snapshots, and generates searchable CSV reports.

Supported inference backends:

- **RTX** - NVIDIA TensorRT + RF-DETR
- **OpenVINO** - Intel CPU, GPU, NPU, or AUTO
- **RKNN** - Rockchip RK3568 / RK3588 NPUs

Unlike traditional video classifiers, Bipod Video tracks objects through time and records individual events, making it useful for:

- Security footage review
- Wildlife monitoring
- Farm and livestock monitoring
- Vehicle activity analysis
- Property surveillance
- Dataset creation and AI training

---

# Features

- Batch video event extraction
- Persistent inference engine
- Object tracking across frames
- Event-based snapshot generation
- RTX, OpenVINO, and RKNN support
- Automatic backend selection
- CSV event logging
- CSV video summaries
- Pause, Resume, and Stop controls
- Tiling support for improved small-object detection
- Forensic watermarking
- EXIF/XMP provenance metadata
- SHA-256 integrity hashing
- Corrupt video protection
- Resource and safety limits for large files

---

# Quick Start

Using settings from `config.yaml` (auto-loaded when present):

```bash
python bipod-video.py
```

Using a specific model:

```bash
python bipod-video.py \
    --model ./yolo26s_openvino_model
```

Using a specific backend:

```bash
python bipod-video.py \
    --backend ov \
    --model ./yolo26s_openvino_model
```

Process a custom video folder:

```bash
python bipod-video.py \
    --input ./videos \
    --output ./video_events
```

---

# What Bipod Video Produces

For each tracked object in each source video, Bipod Video can:

1. Sample frames at the configured interval.
2. Detect and track objects through the sampled frames.
3. Capture a representative high-confidence snapshot.
4. Record the observed time span and confidence in `events.csv`.
5. Add a per-video count and status row to `video_summary.csv`.
6. Optionally generate snapshot metadata, hashes, and a visible watermark.

The program analyzes the source video and exports reports/snapshots; it does not create a new event clip for each detection.

Example output:

```text
Video_Events/
├── snapshots/
├── events.csv
├── video_summary.csv
└── failures.csv
```

---

# Command Line Arguments

## Configuration

### `--config` `-y`

Specify a configuration file.

```bash
python bipod-video.py \
    --config config.yaml
```

If omitted, Bipod will attempt to load:

```text
./config.yaml
```

If it is not present, the program also checks for `bipod-config.yaml`. An explicitly supplied path must exist.

---

## Model Selection

### `--model` `-m`

Path to the inference model.

Examples:

```bash
--model ./yolo26s_openvino_model
```

```bash
--model ./rfdetr_trt_model/rfdetr-large_fp16.trt
```

```bash
--model ./yolo26s-rk3568-int8.rknn
```

If omitted, Bipod will attempt to load the model from:

```yaml
detection:
  model: "./model_path"
```

---

## Backend Selection

### `--backend` `-b`

Available options:

```text
auto
rtx
ov
rknn
```

Example:

```bash
--backend ov
```

Recommended:

```bash
--backend auto
```

Bipod will automatically choose the appropriate backend based on the selected model.

---

## Input & Output

### `--input` `-i`

Video source folder.

Default:

```text
~/Videos
```

Example:

```bash
--input ./camera_archive
```

---

### `--output` `-o`

Output directory.

Default:

```text
~/Video_Events
```

Example:

```bash
--output ./events
```

---

# Detection Settings

## Confidence Threshold

### `--conf`

Detection confidence threshold.

Example:

```bash
--conf 0.40
```

Typical values:

| Value | Behaviour |
|---------|---------|
| 0.25 | Sensitive |
| 0.40 | Recommended |
| 0.50 | Fewer false positives |
| 0.70 | Very conservative |

---

## Sampling Rate

### `--sample-sec`

Controls how often video frames are analyzed.

Example:

```bash
--sample-sec 1.0
```

This analyzes approximately:

```text
1 frame per second
```

Lower values:

- Better event coverage
- Higher processing load

Higher values:

- Faster processing
- Reduced hardware load
- May miss very short events

The default is `1.0` second between sampled frames. For most users this is a useful starting point:

```bash
--sample-sec 1.0 --mode auto
```

is a good starting point.

---

# Frame Processing Modes

## `--mode`

Available options:

```text
auto
resize
tile
```

---

### resize

Fastest option.

Runs a single inference pass on the resized frame.

Best for:

- High throughput
- Lower-powered systems
- Nearby objects

---

### tile

Highest detail.

Splits large frames into overlapping tiles before inference.

Best for:

- Distant wildlife
- Small objects
- Wide camera views

---

### auto

Recommended for most users.

Uses tiling only when needed.

---

# Tiling Controls

## `--tile-size`

Example:

```bash
--tile-size 640
```

Controls tile dimensions.

---

## `--tile-overlap`

Example:

```bash
--tile-overlap 100
```

Controls overlap between neighboring tiles.

---

## `--tile-threshold`

Example:

```bash
--tile-threshold 1000
```

Frames larger than this may automatically switch to tiling mode.

---

## `--max-edge`

Example:

```bash
--max-edge 1920
```

Limits the maximum processed frame dimension before resizing occurs.

Useful for:

- Reducing memory usage
- Improving performance
- Preventing excessive tile counts

---

# OpenVINO Device Selection

### `--device`

Available examples:

```text
AUTO
CPU
GPU
NPU
```

Example:

```bash
--backend ov --device GPU
```

For most users:

```text
AUTO
```

is recommended.

---

# Configuration File Support

Bipod Video reads supported settings from `config.yaml` when present; `--config` can select another file.

The config supplies model, backend, device, and forensic settings. Explicit `--model`, `--backend`, and `--device` values take precedence; sampling, confidence, and frame-mode controls are set through the video CLI. Forensic CLI flags can override their matching settings.

---

## Model

```yaml
detection:
  model: "./yolo26s_openvino_model"
```

Used when `--model` is not specified.

---

## Backend

```yaml
detection:
  backend: auto
```

Used when `--backend` is not specified.

---

## Device

```yaml
detection:
  device: AUTO
```

Used when `--device` is not specified.

---

## Forensic Settings

```yaml
forensics:
```

All forensic options are read from the configuration file and may be selectively overridden via command line arguments.

---

## Configuration Values Used By Bipod Video

| Setting | Purpose |
|----------|----------|
| `detection.model` | Model path |
| `detection.backend` | Backend selection |
| `detection.device` | OpenVINO device |
| `forensics.*` | Watermarking, hashing, provenance |

---

# Forensic Processing

Bipod Video includes a forensic evidence pipeline that can generate provenance metadata, visible watermarks, and cryptographic hashes.

This can assist with:

- Chain-of-custody documentation
- Dataset provenance
- Audit trails
- Evidence handling
- Incident investigations

---

## Watermarking

Enable visible watermarks:

```bash
--watermark
```

Disable visible watermarks:

```bash
--no-watermark
```

---

### Watermark Position

```bash
--watermark-position bottom_right
```

Available options:

```text
bottom_left
bottom_right
top_left
top_right
```

---

### Compact Watermark Mode

```bash
--watermark-compact auto
```

Available options:

```text
auto
true
false
```

---

## Snapshot SHA-256 Hashing

By default, Bipod can record SHA-256 hashes for exported snapshots.

Disable snapshot hashing:

```bash
--no-snapshot-hash
```

---

## Source Video Hashing

Generate SHA-256 hashes for original video files:

```bash
--hash-source-video
```

This is useful when proving a snapshot originated from a specific video file.

---

## Forensic Metadata

When enabled, exported snapshots can contain provenance information such as:

- Event ID
- Detection class
- Detection confidence
- Detection timestamp
- Processing timestamp
- Processor information
- Backend used
- Model used
- Snapshot dimensions
- SHA-256 hashes
- Source video information

---

# Runtime Controls

While Bipod Video is running:

```text
P + Enter = Pause
R + Enter = Resume
Q + Enter = Stop
```

Stopping will safely save completed results before exiting.

---

# Output Files

## Snapshots

```text
Video_Events/snapshots/
```

Contains the highest-confidence snapshot for each tracked object.

---

## events.csv

Contains one row per tracked object.

Includes:

- Video name
- Event ID
- Object class
- Track ID
- Detection times
- Confidence values
- Snapshot location
- Provenance metadata

---

## video_summary.csv

Contains one row per processed video.

Includes:

- Primary detected class
- Object counts
- Snapshot counts
- Processing status

---

## failures.csv

Records:

- Corrupt videos
- Unsupported files
- Decode failures
- Processing failures
- Worker failures

---

# Safety & Reliability Features

Bipod Video includes protection against:

- Corrupt files
- Invalid frames
- Excessively large videos
- Excessively long videos
- Oversized frame sizes
- Video decoding failures
- Inference timeouts
- Worker lockups

These protections help maintain stable operation when processing large collections of archived footage.

---

# RTX Recommendations

Recommended settings:

```bash
--sample-sec 0.5
--mode auto
```

Ideal for:

- RF-DETR models
- Large video archives
- High object counts

---

# OpenVINO Recommendations

Recommended settings:

```bash
--sample-sec 1.0
--mode auto
```

Ideal for:

- Intel CPUs
- Intel GPUs
- Intel NPUs
- Mixed workloads

---

# RKNN Recommendations

Recommended settings:

```bash
--sample-sec 1.0
--mode auto
```

For RK3568 and RK3588 devices:

- Increase sampling intervals if performance is limited.
- Use tile mode only when small-object accuracy is important.
- Consider training deployment-specific models using images collected from Bipod Live timelapse archives.

---

# Notes

- Command-line arguments override configuration file settings.
- `--backend auto` is recommended for most users.
- `--mode auto` is recommended for most users.
- `--sample-sec 1.0` is a good general-purpose starting point.
- Only one video worker is currently supported to guarantee ordered inference processing.
- Snapshot files contain the highest-confidence detection observed for each tracked object.
- Bipod Video is designed for event extraction and review rather than continuous video recording.
