# BIPOD Live v4.24 Configuration Reference

This document describes all user-configurable options available in **BIPOD Live v4.24**.

The information below is compiled from:

- Configuration validation (`validate_config()`)
- Runtime configuration reads
- Supervisor process logic
- Timelapse scheduler
- Recording subsystem
- Forensics subsystem
- Full CLI (`argparse`) definitions

This is intended to be the complete configuration reference for `bipod-live.py`.

---

# Command Line Options

BIPOD Live exposes a minimal command-line interface. Runtime behavior is primarily controlled through YAML configuration.

## CLI Flags

```bash
python bipod-live.py [options]
```

| Flag | Default | Description |
|--------|--------|--------|
| `-c`, `--config` | `bipod-config.yaml` | Configuration file path |
| `--backend` | None | Override `detection.backend` |
| `--check-config` | Off | Validate configuration and model path, print summary, exit |
| `--self-test` | Off | Execute built-in reliability self-tests |
| `--version` | — | Print version information and exit |

## Backend Override Values

```text
auto
ov
rtx
rknn
vulkan
```

> **Note:** The `--backend` CLI option takes precedence over `detection.backend` in the YAML configuration.

---

# Configuration Structure

Top-level configuration sections:

```yaml
timezone:
logging:
cameras:
capture:
reconnection:
junk_filter:
detection:
tracking:
recording:
tracks:
timelapse:
storage:
health:
forensics:
meshtastic:
```

---

# Timezone

```yaml
timezone: NZST-12NZDT,M9.5.0,M4.1.0/3
```

| Key | Default |
|------|----------|
| `timezone` | `NZST-12NZDT,M9.5.0,M4.1.0/3` |

POSIX timezone string used throughout the application.

---

# Logging

Controls console and rotating file logs.

```yaml
logging:
  level: INFO
  max_bytes: 10000000
  backup_count: 5
```

| Key | Default | Description |
|------|------|------|
| `level` | `INFO` | Console and file logging level |
| `max_bytes` | `10000000` | Maximum log file size before rotation |
| `backup_count` | `5` | Number of rotated logs retained |

## Log File Location

```text
<recording.output_dir>/bipod.log
```

### Runtime Notes

The following logging settings are read at runtime and are currently not schema-validated:

- `logging.level`
- `logging.max_bytes`
- `logging.backup_count`

Typos will silently fall back to defaults.

---

# Cameras

At least one camera must be defined.

## Required

```yaml
cameras:
  front_gate:
    source: rtsp://camera/stream
```

| Key | Required |
|------|------|
| `source` | Yes |

Supported sources include:

- RTSP streams
- HTTP streams
- USB cameras
- OpenCV-compatible video sources
- Video files

---

## Optional Camera Overrides

```yaml
cameras:
  front_gate:
    confidence: 0.50
    interval: 1.0
    frame_mode: tile
    auto_max: 1920
    imgsz: 640
    tile_size: 640
    tile_overlap: 128

    classes:
      - person

    exclude_classes:
      - bird

    junk_filter:
      enabled: true

    timelapse:
      interval_seconds: 300
```

Available overrides:

```text
confidence
interval
frame_mode
auto_max
imgsz
tile_size
tile_overlap
classes
exclude
exclude_classes
junk_filter
timelapse
```

---

# Capture

Controls camera connection and frame retrieval timeouts.

```yaml
capture:
  open_timeout_ms: 10000
  read_timeout_ms: 10000
```

| Key | Default |
|------|------|
| `open_timeout_ms` | `10000` |
| `read_timeout_ms` | `10000` |

---

# Reconnection

Camera reconnect and recovery behavior.

```yaml
reconnection:
  enabled: true
  initial_delay: 1.0
  maximum_delay: 30.0
  backoff_multiplier: 2.0
  maximum_failed_reads: 5
  frozen_frame_timeout: 0.0
  stable_connection_reset: 60.0
```

| Key | Default |
|------|------|
| `enabled` | `true` |
| `initial_delay` | `1.0` |
| `maximum_delay` | `30.0` |
| `backoff_multiplier` | `2.0` |
| `maximum_failed_reads` | `5` |
| `frozen_frame_timeout` | `0.0` |
| `stable_connection_reset` | `60.0` |

---

# Junk Filter

Filters obviously invalid frames before inference.

```yaml
junk_filter:
  enabled: true
  min_resolution: 120
  log_interval_seconds: 60
```

| Key | Default |
|------|------|
| `enabled` | `true` |
| `min_resolution` | `120` |
| `log_interval_seconds` | `60.0` |

Supports per-camera overrides.

---

# Detection

Global object detection configuration.

```yaml
detection:
  backend: auto
  model: models/yolo26s_openvino_model
  device: AUTO

  confidence: 0.4
  confidence_floor: 0.25

  interval: 1.0

  imgsz: 640

  tile_size: 640
  tile_overlap: 128
  tile_nms_threshold: 0.5

  frame_mode: auto
  auto_max: 0

  classes: []
  exclude_classes: []

  log_level: INFO
```

## Core Detection Options

| Key | Default |
|------|------|
| `backend` | `auto` |
| `model` | `models/yolo26s_openvino_model` |
| `device` | `AUTO` |
| `confidence` | `0.4` |
| `confidence_floor` | `0.25` |
| `interval` | `1.0` |
| `imgsz` | `640` |
| `tile_size` | `640` |
| `tile_overlap` | `128` |
| `tile_nms_threshold` | `0.5` |
| `frame_mode` | `auto` |
| `auto_max` | `0` |
| `classes` | `[]` |
| `exclude` | `[]` |
| `exclude_classes` | `[]` |
| `log_level` | `INFO` |

---

## Stationary Vehicle Filtering

```yaml
detection:
  stationary_vehicles:
    enabled: true
    iou_threshold: 0.75
    min_move_ratio: 0.06
    anchor_ttl_seconds: 120.0
    hold_seconds: 8.0
```

| Key | Default |
|------|------|
| `enabled` | `true` |
| `iou_threshold` | `0.75` |
| `min_move_ratio` | `0.06` |
| `anchor_ttl_seconds` | `120.0` |
| `hold_seconds` | `8.0` |

---

## Detection Filtering Precedence

When allow and deny lists overlap:

```text
camera exclude
    ↓
global allow
    ↓
camera allow
    ↓
global exclude
```

Effectively:

```text
camera exclude > global allow > camera allow > global exclude
```

---

# Tracking

ByteTrack tracking configuration.

```yaml
tracking:
  activation_threshold: 0.5
  minimum_iou_threshold: 0.1
  high_conf_det_threshold: 0.5
  minimum_consecutive_frames: 2
  lost_track_buffer: 30
  reference_fps: 15
```

| Key | Default |
|------|------|
| `activation_threshold` | `0.5` |
| `minimum_iou_threshold` | `0.1` |
| `high_conf_det_threshold` | `0.5` |
| `minimum_consecutive_frames` | `2` |
| `lost_track_buffer` | `30` |
| `reference_fps` | `15` |

---

# Recording

Controls event recording behavior.

```yaml
recording:
  output_dir: Bipod_Events
  fps: 15
  fourcc: mp4v
  prebuffer_seconds: 8
  prebuffer_max_mb: 128
  post_event_seconds: 15
  max_event_seconds: 3600

  folder_order:
    - label
    - date
    - camera
```

| Key | Default |
|------|------|
| `output_dir` | `Bipod_Events` |
| `fps` | `15` |
| `fourcc` | `mp4v` |
| `prebuffer_seconds` | `8` |
| `prebuffer_max_mb` | `128` |
| `post_event_seconds` | `15` |
| `max_event_seconds` | `3600` |
| `folder_order` | `["label","date","camera"]` |

## Valid Folder Components

```yaml
label
date
camera
```

No duplicates allowed.

### Runtime Notes

The following settings are read at runtime but not validated:

```text
output_dir
fourcc
```

---

# Tracks

Track ledger export configuration.

```yaml
tracks:
  enabled: true
  csv: tracks.csv
  expiry_seconds: 15
  min_duration_seconds: 0
```

| Key | Default |
|------|------|
| `enabled` | `true` |
| `csv` | `tracks.csv` |
| `expiry_seconds` | Dynamic |
| `min_duration_seconds` | `0` |

## Dynamic Default

If `expiry_seconds` is omitted:

```python
max(10.0, detection.interval * 10.0)
```

### Runtime Notes

The following settings are runtime-only and not schema-validated:

```text
tracks.enabled
tracks.csv
```

---

# Timelapse

Periodic image capture.

## Important

> **Timelapse is disabled by default.**

```yaml
timelapse:
  enabled: false
  interval_seconds: 60
  jpeg_quality:
  min_free_disk_gb: 5.0
```

| Key | Default |
|------|------|
| `enabled` | `false` |
| `interval_seconds` | `60` |
| `jpeg_quality` | OpenCV default |
| `min_free_disk_gb` | `5.0` |

### Per-Camera Override

```yaml
cameras:
  front_gate:
    timelapse:
      interval_seconds: 300
```

Minimum value:

```yaml
interval_seconds: 2
```

### Runtime Notes

The following key is not validated:

```text
timelapse.enabled
```

---

# Storage

Automatic disk cleanup system.

```yaml
storage:
  enabled: true
  max_size_gb: 100
  minimum_free_disk_gb: 10
  cleanup_trigger_percent: 95
  cleanup_target_percent: 85
  retention_days: 30
  cleanup_interval_minutes: 10
```

| Key | Default |
|------|------|
| `enabled` | `true` |
| `max_size_gb` | `100` |
| `minimum_free_disk_gb` | `10` |
| `cleanup_trigger_percent` | `95` |
| `cleanup_target_percent` | `85` |
| `retention_days` | `30` |
| `cleanup_interval_minutes` | `10` |

---

# Health Monitoring

Supervisor and watchdog behavior.

```yaml
health:
  interval_seconds: 30

  model_load_timeout_seconds: 180
  inference_timeout_seconds: 90
  camera_frame_timeout_seconds: 45

  camera_restart_delay_seconds: 5.0
  inference_restart_delay_seconds: 5.0
```

| Key | Default |
|------|------|
| `interval_seconds` | `30` |
| `model_load_timeout_seconds` | `180` |
| `inference_timeout_seconds` | `90` |
| `camera_frame_timeout_seconds` | `45` |
| `camera_restart_delay_seconds` | `5.0` |
| `inference_restart_delay_seconds` | `5.0` |

### Runtime Notes

The last three settings above are read but not schema-validated.

---

# Forensics

Optional forensic processing and provenance tracking.

```yaml
forensics:
  enabled: true
```

---

## Watermarking

```yaml
watermark_enabled: true
watermark_position: bottom_left
watermark_compact: auto
watermark_transparency: 0.85
watermark_bg_dark: true
watermark_font_weight: 400
watermark_font_size_scale: 0.001
```

---

## Metadata and Hashing

```yaml
jpeg_metadata_enabled: true
sha256_snapshot_enabled: true
sha256_source_enabled: false

videos_enabled: true
hash_videos_only: false

embed_container_metadata: true
write_sidecar: true
sample_frame_hashes: true
```

---

## Snapshot Processing

```yaml
snapshots_enabled: true

best_track_snapshots_enabled: false
best_track_snapshot_mode: crop
best_track_crop_padding: 0.15
best_track_min_confidence: 0.0
```

### Important

> **Best-track snapshots are disabled by default.**

---

## Snapshot Output

Event snapshots are written to:

```text
<event_dir>/snapshots/
```

Filename format:

```text
<stem>_t<id>_<class>_conf<value>.jpg
```

Associated forensic metadata may also be written.

---

## Signing

```yaml
hmac_key_env: BIPOD_FORENSIC_HMAC_KEY
hmac_key:
```

| Key | Default |
|------|------|
| `hmac_key_env` | `BIPOD_FORENSIC_HMAC_KEY` |
| `hmac_key` | None |

---

## Provenance Metadata

```yaml
origin:
  site:
  operator:
  location:
  device_id:
  extra:
```

---

# Timelapse Snapshot Pipeline

Timelapse and event snapshots are separate systems.

Timelapse output location:

```text
Bipod_Timelapse/<camera>/<YYYY-MM-DD>/
```

Filename format:

```text
<camera>_<timestamp>.jpg
```

Requirements:

```yaml
timelapse:
  enabled: true

forensics:
  enabled: true
  snapshots_enabled: true
```

If the forensic pipeline is unavailable, images are still saved as verified JPEGs.

---

# Meshtastic Integration

```yaml
meshtastic:
  enabled: false
  port: ""
  channel_index: 0

  classes:
    - person

  cooldown_seconds: 60

  prefix: Bipod
```

| Key | Default |
|------|------|
| `enabled` | `false` |
| `port` | Auto-detect |
| `channel_index` | `0` |
| `classes` | `["person"]` |
| `cooldown_seconds` | `60.0` |
| `prefix` | `Bipod` |

---

# Configuration Gotchas

## 1. Timelapse Is Disabled By Default

```yaml
timelapse:
  enabled: false
```

No timelapse images will be generated unless explicitly enabled.

---

## 2. Best Track Snapshots Are Disabled By Default

```yaml
forensics:
  best_track_snapshots_enabled: false
```

Forensics may be active while snapshot exports remain disabled.

---

## 3. Several Keys Are Runtime-Only

The following options are read at runtime but currently bypass schema validation:

```text
recording.output_dir
recording.fourcc

logging.level
logging.max_bytes
logging.backup_count

tracks.enabled
tracks.csv

timelapse.enabled

health.interval_seconds
health.camera_restart_delay_seconds
health.inference_restart_delay_seconds
```

Typos silently fall back to defaults.

---

## 4. CLI Backend Override Takes Priority

```bash
python bipod-live.py --backend rtx
```

Always overrides:

```yaml
detection:
  backend:
```

---

## 5. Default Model Path

```yaml
detection:
  model: models/yolo26s_openvino_model
```

`--check-config` will warn if this path does not exist.

---

## 6. Dynamic Track Expiry

If `tracks.expiry_seconds` is omitted:

```python
max(10.0, detection.interval * 10.0)
```

is used automatically.

---

# Useful Commands

Validate configuration:

```bash
python bipod-live.py --check-config
```

Run self-tests:

```bash
python bipod-live.py --self-test
```

Display version:

```bash
python bipod-live.py --version
```

Display command help:

```bash
python bipod-live.py --help
```
