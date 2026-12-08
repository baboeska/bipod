# Bipod Live Configuration Guide

This guide explains the options available in `bipod-live-config.yaml`.

For most users, only a small number of settings need to be changed to get started:

1. Camera source (`source`)
2. Detection model (`model`)
3. Detection confidence (`confidence`)
4. Object classes (`classes`)
5. Event output location (`output_dir`)

Everything else can usually remain at default values.

---

# Timezone

```yaml
timezone: "NZST-12NZDT,M9.5.0,M4.1.0/3"
```

The timezone setting controls:

- Log timestamps
- Event folder timestamps
- CSV exports
- Timelapse folder dates

Internally, Bipod stores event timestamps in UTC within the SQLite database to avoid daylight saving issues and timezone conversion errors.

---

# Logging

```yaml
logging:
  level: INFO
  max_bytes: 10000000
  backup_count: 5
```

## level

Controls how much information Bipod writes to the log.

| Level | Description |
|---------|---------|
| DEBUG | Detailed troubleshooting information |
| INFO | Normal operation (recommended) |
| WARNING | Potential issues |
| ERROR | Failures only |

## max_bytes

Maximum size of a log file before automatic rotation.

## backup_count

Number of old log files to retain.

---

# Camera Capture

```yaml
capture:
  open_timeout_ms: 10000
  read_timeout_ms: 10000
```

## open_timeout_ms

Maximum time allowed when connecting to a camera stream.

## read_timeout_ms

Maximum time allowed waiting for a frame before considering the stream stalled.

---

# Reconnection

```yaml
reconnection:
  enabled: true
  initial_delay: 1.0
  maximum_delay: 30.0
  backoff_multiplier: 2.0
```

Controls how Bipod recovers from camera outages.

### Example

A camera disconnects:

- Wait 1 second
- Retry
- Wait 2 seconds
- Retry
- Wait 4 seconds
- Retry
- Continue until maximum_delay is reached

This prevents aggressive reconnect loops when cameras are offline.

---

# Junk Filter

```yaml
junk_filter:
  enabled: true
```

The junk filter removes unusable frames before AI processing.

Examples include:

- Completely black frames
- Completely white frames
- Tiny frames
- Corrupt frames
- Extreme aspect ratios
- Single-color frames

This reduces wasted inference time and can improve system stability.

### When to disable

You may wish to disable this for:

- Night cameras
- Infrared cameras
- Very low-light environments
- Specialised sensors

---

# Detection

```yaml
detection:
  backend: auto
  model: "./yolo26s_openvino_model"
```

This section controls AI object detection. Probable values for model if you used the auto installers are "./yolo26s_openvino_model" "./rfdetr_trt_model/rfdetr-large_fp16.trt" "yolo26n-rk3568-int8.rknn" "./yolo26s-rk3568-int8.rknn",in that order.

## backend

Available options:

| Backend | Description |
|----------|----------|
| auto | Automatically select the best available backend |
| ov | OpenVINO (Intel CPU/GPU/NPU) |
| rtx | RF-DETR on NVIDIA GPUs |
| rknn | Rockchip RKNN acceleration |

Most users should use:

```yaml
backend: auto
```

---

## model

Path to the AI model.

Examples:

```yaml
models/yolo26s_openvino_model
```

```yaml
yolo26s-rk3568-int8.rknn
```

```yaml
rfdetr-large_fp16.trt
```

---

## confidence

```yaml
confidence: 0.40
```

Minimum confidence required before a detection is accepted.

### Typical values

| Value | Behaviour |
|---------|---------|
| 0.25 | Very sensitive |
| 0.40 | Good general-purpose setting |
| 0.50 | Conservative |
| 0.70+ | High confidence only |

Lower values detect more objects but may produce more false positives.

Higher values reduce false detections but may miss distant or difficult targets.

---

## confidence_floor

```yaml
confidence_floor: 0.25
```

Prevents camera-specific overrides from lowering confidence below a safe minimum.

---

## interval

```yaml
interval: 1.0
```

How often detection runs.

| Value | Frequency |
|---------|---------|
| 0.5 | Twice per second |
| 1.0 | Once per second |
| 2.0 | Every two seconds |

Lower values increase responsiveness but require more processing power.

---

# Image Tiling

```yaml
tile_size: 640
tile_overlap: 128
tile_nms_threshold: 0.5
```

Large images can be broken into overlapping sections before inference.

## Benefits

- Better distant-object detection
- Better small-object detection
- Improved performance on high-resolution cameras

## Drawbacks

- Higher CPU usage
- Higher GPU usage
- Increased memory usage
- Longer inference time

### tile_size

Size of each tile processed by the model.

### tile_overlap

Overlap between neighbouring tiles.

This prevents objects near tile borders from being missed.

### tile_nms_threshold

Duplicate-detection merge threshold.

Used when the same object appears in multiple overlapping tiles.

---

# Classes and Exclusions

```yaml
classes: ["person", "car", "truck", "bird"]

exclude: ["cat"]
```

## classes

Allowlist mode.

Only specified classes can generate events.

## exclude

Blocklist mode.

Excluded classes are ignored.

### Example

```yaml
classes: ["person"]
```

Only people will generate events.

### Example

```yaml
exclude: ["cat"]
```

Cats are ignored.

---

# Stationary Vehicle Filtering

```yaml
stationary_vehicles:
  enabled: true
```

Designed to reduce repeated alerts from parked vehicles.

The vehicle may continue to be tracked and logged, but repeat event generation can be suppressed while it remains stationary.

Useful for:

- Driveways
- Car parks
- Farmyards
- Industrial sites

---

# Tracking

```yaml
tracking:
```

Tracks detected objects across frames.

This allows Bipod to determine:

- Movement
- Presence duration
- Direction of travel
- Event continuity

### minimum_consecutive_frames

Number of consecutive detections required before a track is confirmed.

Higher values reduce false tracks.

### lost_track_buffer

How long Bipod attempts to maintain tracking after temporary occlusion.

Useful when objects briefly disappear behind:

- Trees
- Vehicles
- Buildings
- Other objects

---

# Track Logging

```yaml
tracks:
  enabled: true
```

When enabled, Bipod writes tracking results to CSV.

Useful for:

- Analytics
- Wildlife monitoring
- Vehicle counts
- Activity reviews

---

# Event Recording

```yaml
recording:
```

Controls clip recording when detections occur.

---

## output_dir

Root directory used for all recordings, snapshots and exports.

Example:

```yaml
output_dir: "Bipod_Events"
```

---

## prebuffer_seconds

Number of seconds kept before an event starts.

This allows recordings to include what happened immediately prior to detection.

Example:

A person enters the frame at 12:00:10.

Detection occurs at 12:00:12.

With:

```yaml
prebuffer_seconds: 8
```

The recording may begin at approximately 12:00:04.

---

## post_event_seconds

How long recording continues after the last detection.

---

## max_event_seconds

Maximum clip length before a recording is split or stopped.

Prevents extremely long recordings.

---

# Timelapse

```yaml
timelapse:
```

Captures periodic full-resolution snapshots.

Useful for:

- Wildlife observation
- Property monitoring
- Construction projects
- Environmental change tracking

Images are saved under:

```text
Bipod_Events/Bipod_Timelapse/<camera>/<date>/
```

---

# Storage Management

```yaml
storage:
```

Automatic disk-space management.

Recommended for unattended systems.

## max_size_gb

Maximum storage allocation for Bipod.

## minimum_free_disk_gb

Recording pauses when free disk space falls below this value.

## retention_days

Automatically removes recordings older than the specified age.

## cleanup_trigger_percent

Cleanup begins when storage usage reaches this level.

## cleanup_target_percent

Cleanup continues until usage falls below this level.

---

# Meshtastic Alerts

```yaml
meshtastic:
```

Optional off-grid alerting through a connected Meshtastic node.

Potential uses:

- Rural monitoring
- Remote properties
- Off-grid deployments
- Wildlife monitoring

Only configured object classes generate alerts.

---

# Health Monitoring

```yaml
health:
```

Internal watchdog settings.

These limits help detect malfunctioning:

- Cameras
- Models
- Inference workers
- Processing pipelines

In most cases these values should not need adjustment.

---

# Camera Configuration

Each camera requires a unique name and source.

Example:

```yaml
cameras:

  cam_yard:
    source: "rtsp://user:pass@192.0.2.10:554/stream1"

  cam_driveway:
    source: "rtsp://user:pass@192.0.2.11:554/stream1"
```

---

## Camera Overrides

Any camera can override global settings.

Example:

```yaml
cam_yard:
  confidence: 0.30
```

This camera will use a confidence threshold of 0.30 while all others continue using the global setting.

Camera-specific settings always take priority over global defaults.

---

# Common First-Time Changes

Most users only need to adjust:

```yaml
detection:
  model: "models/yolo26s_openvino_model"
  confidence: 0.40

recording:
  output_dir: "Bipod_Events"

cameras:
  cam1:
    source: "rtsp://user:password@camera-ip/stream"
```

Everything else can generally be left at the default values until more advanced tuning is required.
