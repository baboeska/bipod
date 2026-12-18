# Bipod Live Configuration Guide

This guide explains the options available in `bipod-config.yaml`.

For most users, getting started requires only three things:

1. Connect your cameras
2. Select a model
3. Choose what objects should create recordings

Everything else can be adjusted later.


#Note: bipod-image.py and bipod-video.py take some variables from the file to ensure ease of user operations.

You may desire to supply your own program flags for operations.

---

# Quick Start

## Step 1: Connect a Camera

### Example RTSP Camera

```yaml
cameras:
  driveway:
    source: "rtsp://user:password@192.168.1.100:554/stream1"
```

### Example MJPEG Camera

```yaml
cameras:
  shed:
    source: "http://192.168.1.150:81/stream"
```

### Example USB Webcam

```yaml
cameras:
  usb_cam:
    source: 0
```

Each camera requires:

- A unique camera name
- A valid video source

---

## Step 2: Choose a Model

### OpenVINO (Intel CPU/GPU/NPU)

```yaml
detection:
  model: "./yolo26s_openvino_model"
```

### NVIDIA RTX

```yaml
detection:
  model: "./rfdetr_trt_model/rfdetr-large_fp16.trt"
```

### Rockchip RK3568 / RK3588

```yaml
detection:
  model: "yolo26s-rk3568-int8.rknn"
```

or

```yaml
detection:
  model: "yolo26n-rk3568-int8.rknn"
```

Most users should leave:

```yaml
backend: auto
```

Bipod will automatically select an appropriate backend when possible.

---

## Step 3: Choose What You Want To Detect

Example:

```yaml
classes:
  - person
  - car
  - bird
```

Only those classes will generate events.

If you only care about people:

```yaml
classes:
  - person
```

---

## Step 4: Start Bipod

At this point Bipod will:

1. Connect to your cameras
2. Run AI detection
3. Record events
4. Save recordings under `Bipod_Events`

When camera audio is enabled, the captured audio is also kept beside each event video as `<video-stem>.audio.<format>` (for example, `event.audio.wav`; raw `s16le` is saved as `.pcm`).

Most users can stop here and evaluate results before making further adjustments.

---

# Frame Modes & Performance vs. Accuracy (`frame_mode` & `auto_max`)

How frames are pre-processed before inference directly trades **speed/CPU/NPU load** against **small-object detail/accuracy**:

### `resize`
**Fastest / Lowest compute, lower small-object accuracy**

Scales the full frame directly to `imgsz x imgsz` in a single pass. Best when latency or NPU/CPU throughput matters most and targets are not tiny in wide shots.

### `tile`
**Highest detail / Slowest & highest compute**

Splits frames into overlapping `tile_size` windows (`tile_overlap`, merged via `tile_nms_threshold`). Best for wide or high-resolution cameras where distant people, animals, or vehicles occupy only a small part of the frame, at the cost of running multiple inferences per frame.

### `auto`
**Balanced default**

Caps oversized frames to `auto_max` (when `> 0`), then tiles if a dimension still exceeds `tile_size`; otherwise resizes to `imgsz`.

### `auto_max`
**Cap on oversized streams (e.g. 4K)**

Sets the maximum width/height in `auto` mode before tiling or resizing (`0` = uncapped).

Example:

```yaml
auto_max: 1920
```

or

```yaml
auto_max: 2560
```

This reduces tile count and compute while retaining better detail than a single squashed resize.

`frame_mode` and `auto_max` can be set globally under `detection` and overridden per camera under `cameras.<name>`.

```yaml
detection:
  backend: auto               # auto | ov | rtx | rknn
  frame_mode: auto            # auto | resize | tile
  auto_max: 1920              # max width/height in auto mode before tiling/resizing (0 = uncapped)
  imgsz: 640                  # target size for resize mode (and auto fallback)
  tile_size: 640              # tile size in px when tiling (0 = disable tiling)
  tile_overlap: 128           # pixel overlap between adjacent tiles
  tile_nms_threshold: 0.5

cameras:
  cam_4k_yard:
    source: "rtsp://user:pass@192.0.2.10:554/stream1"
    frame_mode: auto          # overrides global frame_mode
    auto_max: 2560            # downscales 4K before tiling
    tile_size: 640

  cam_fast_npu:
    source: "rtsp://user:pass@192.0.2.11:554/stream1"
    frame_mode: resize        # single resized pass for speed
    imgsz: 512
```

---

# The Most Common Adjustment: Too Many Recordings

This is usually the first thing users notice.

A farm camera might generate:

- 43 videos of cows
- 200 recordings of parked vehicles
- Dozens of bird detections

Fortunately this is easy to tune.

## Reduce Object Types

Instead of:

```yaml
classes:
  - person
  - car
  - truck
  - bird
```

Use:

```yaml
classes:
  - person
```

Only people will generate recordings.

## Exclude Specific Classes

Example:

```yaml
exclude:
  - cat
```

Cats will still be detected internally but will not create events.

## Increase Confidence

```yaml
confidence: 0.40
```

| Value | Behaviour |
|---------|---------|
| `0.25` | Very sensitive |
| `0.40` | Good general-purpose setting |
| `0.50` | Fewer false alarms |
| `0.70` | High confidence only |

Higher values reduce unwanted detections.

---

## Stationary Vehicle Filtering

```yaml
stationary_vehicles:
  enabled: true
```

This helps prevent repeated recordings caused by parked vehicles.

Useful for:

- Driveways
- Car parks
- Farmyards
- Workshops
- Industrial sites

---

# Timelapse

Timelapse captures periodic full-resolution images.

Example:

```yaml
timelapse:
  enabled: true
  interval_seconds: 600
```

This saves one image every 10 minutes.

Useful for:

- Wildlife monitoring
- Construction projects
- Property monitoring
- Building training datasets

Timelapse images are saved under:

```text
Bipod_Events/Bipod_Timelapse/<camera>/<date>/
```

---

# RKNN Users: Building Better Models

Rockchip deployments often benefit from custom-trained models built for the actual deployment environment.

A simple approach is:

1. Enable timelapse.
2. Run the system for several days.
3. Review collected images.
4. Label representative images.
5. Train a model using your local conditions.
6. Compile it for RKNN deployment.

This often produces significantly better results than using a generic model because the training data comes directly from:

- Your cameras
- Your lighting conditions
- Your property
- Your animals
- Your vehicles

---

# Storage Management

After a few days or weeks of operation, storage becomes important.

```yaml
storage:
  enabled: true
```

Recommended for most deployments.

Storage management can:

- Limit total storage usage
- Delete older recordings
- Enforce retention periods
- Prevent disks filling completely

The archive quota includes indexed event videos, partial event videos, and retained audio sidecars. When an event is removed, its matching audio sidecar is removed with it. The periodic health summary reports archive usage against the quota and actual free disk space against the configured reserve; timelapses and other non-event files are reflected in free disk space, not the event archive quota.

## Retention

Example:

```yaml
retention_days: 30
```

Recordings older than 30 days may be automatically removed.

## Minimum Free Space

Example:

```yaml
minimum_free_disk_gb: 5.0
```

Bipod will pause new recordings if available disk space falls below this value.

---

# Camera Overrides

Individual cameras can override global settings.

Example:

```yaml
cameras:
  cam_yard:
    source: "rtsp://camera"
    confidence: 0.30
    classes:
      - bird
      - cat
```

Camera-specific settings always take priority over global values.

---

# Timezone

```yaml
timezone: "NZST-12NZDT,M9.5.0,M4.1.0/3"
```

Controls:

- Log timestamps
- Event folder timestamps
- CSV exports
- Timelapse folder naming

SQLite event timestamps are stored internally in UTC.

---

# Logging

```yaml
logging:
  level: INFO
  # file: "./events/bipod.log"  # optional; defaults to recording.output_dir/bipod.log
```

Logging controls diagnostic output. The rotating log file is also used by the server's log viewer.

| Key | Default | Description |
|---------|---------|---------|
| `level` | `INFO` | `DEBUG`, `INFO`, `WARNING`, or `ERROR` verbosity. |
| `file` | `<recording.output_dir>/bipod.log` | Optional log-file path override. |
| `max_bytes` | `10000000` | Maximum size of the log file before rotation. |
| `backup_count` | `5` | Number of rotated log files to keep. |

Most users should leave this at:

```yaml
level: INFO
```

At INFO level, Bipod reports camera/inference health, memory, storage quota and free space at `health.interval_seconds` (30 seconds by default). Per-camera inference timing summaries are emitted every `detection.performance_log_interval_sec` (60 seconds by default) and are included in the rotating log file. Set that interval to `0` to disable performance summaries. Per-frame tracker diagnostics are DEBUG-only; use `level: DEBUG` when investigating tracker behavior.

---

# Forensic Watermarking, Provenance & Signing (`forensics`)

When `forensics.py` is present, `bipod-live` can watermark finalized event clips and timelapse frames, embed container/XMP/EXIF provenance metadata, compute SHA-256 hashes, and sign sidecar manifests (`.forensic.json`) with **HMAC-SHA256**.

| Key | Default | Description |
|---------|---------|---------|
| `enabled` | `true` | Master toggle for forensic processing. |
| `videos_enabled` | `true` | Watermarks finalized `.mp4` event clips, embeds `ffmpeg` container tags (when available), and writes `<stem>.forensic.json`. |
| `snapshots_enabled` | `true` | Watermarks timelapse `.jpg` frames and embeds XMP/EXIF provenance metadata. |
| `watermark_position` | `bottom_left` | `bottom_left`, `bottom_right`, `top_left`, `top_right`, or `center`. |
| `watermark_compact` | `auto` | `auto`, `small`, or `large` font scaling. |
| `hmac_key_env` | `BIPOD_FORENSIC_HMAC_KEY` | Environment variable holding the HMAC signing secret (or path to a key file). |
| `origin` | `{}` | Optional `site`, `operator`, and `location` fields recorded in provenance metadata. |

## Example YAML

```yaml
forensics:
  enabled: true
  videos_enabled: true
  snapshots_enabled: true
  watermark_enabled: true
  watermark_position: "bottom_left"
  watermark_compact: "auto"
  watermark_transparency: 0.85
  jpeg_metadata_enabled: true
  sha256_snapshot_enabled: true
  embed_container_metadata: true
  write_sidecar: true
  sample_frame_hashes: true
  hmac_key_env: "BIPOD_FORENSIC_HMAC_KEY"

  origin:
    site: "Workshop-North"
    operator: "field_ops"
    location: "Gate & Yard"
```

## Verifying Exported Clips

```bash
BIPOD_FORENSIC_HMAC_KEY="your-secret" python3 verify_forensic_clip.py \
  Bipod_Events/person/2026-12-09/cam_yard/clip.mp4
```

---

# Advanced Configuration

Most users can safely leave the following sections unchanged:

- Tracking
- Camera Capture
- Reconnection
- Junk Filter
- Health Monitoring
- Logging
