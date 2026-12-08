# Bipod Live Configuration Guide

This guide explains the options available in `bipod-live-config.yaml`.

For most users, getting started requires only three things:

1. Connect your cameras
2. Select a model
3. Choose what objects should create recordings

Everything else can be adjusted later.

---

# Quick Start

## Step 1: Connect a Camera

Example RTSP camera:

```yaml
cameras:

  driveway:
    source: "rtsp://user:password@192.168.1.100:554/stream1"
```

Example MJPEG camera:

```yaml
cameras:

  shed:
    source: "http://192.168.1.150:81/stream"
```

Example USB webcam:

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

OpenVINO (Intel CPU/GPU/NPU):

```yaml
detection:
  model: "./yolo26s_openvino_model"
```

NVIDIA RTX:

```yaml
detection:
  model: "./rfdetr_trt_model/rfdetr-large_fp16.trt"
```

Rockchip RK3568:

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

- Connect to your cameras
- Run AI detection
- Record events
- Save recordings under `Bipod_Events`

Most users can stop here and evaluate results before making further adjustments.

---

# The Most Common Adjustment: Too Many Recordings

This is usually the first thing users notice.

A farm camera might generate:

- 43 videos of cows
- 200 recordings of parked vehicles
- dozens of bird detections

Fortunately this is easy to tune.

---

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

---

## Exclude Specific Classes

Example:

```yaml
exclude:
  - cat
```

Cats will still be detected internally but will not create events.

---

## Increase Confidence

```yaml
confidence: 0.40
```

Typical values:

| Value | Behaviour |
|---------|---------|
| 0.25 | Very sensitive |
| 0.40 | Good general-purpose setting |
| 0.50 | Fewer false alarms |
| 0.70 | High confidence only |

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

---

## Retention

Example:

```yaml
retention_days: 30
```

Recordings older than 30 days may be automatically removed.

---

## Minimum Free Space

Example:

```yaml
minimum_free_disk_gb: 5.0
```

Bipod will pause new recordings if available disk space falls below this value.

---

# Advanced Configuration

Most users can safely leave the following sections unchanged:

- Tracking
- Camera Capture
- Reconnection
- Junk Filter
- Health Monitoring
- Logging

These settings primarily exist for troubleshooting, unusual deployments, or performance tuning.

---

# Camera Overrides

Individual cameras can override global settings.

Example:

```yaml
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
```

Logging controls diagnostic output.

| Level | Description |
|---------|---------|
| DEBUG | Detailed troubleshooting information |
| INFO | Normal operation |
| WARNING | Potential issues |
| ERROR | Errors only |

Most users should leave this at:

```yaml
level: INFO
```
