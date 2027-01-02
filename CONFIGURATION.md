# BIPOD Configuration Guide

This guide covers the shared YAML settings used by the BIPOD programs. The repository's current example is [`config.yaml`](./config.yaml); `bipod-live.py` uses it by default. Image and video tools read selected settings from it, but command-line/config precedence depends on the setting and tool.

For most users, getting started requires only three things:

1. Connect your cameras
2. Select a model
3. Choose what objects should create recordings

Everything else can be adjusted later.

For the full set of live-recorder settings, see the [complete live settings reference](#complete-live-settings-reference). For per-camera options, see the [camera reference](./docs/cameras.md).

`bipod-image.py` and `bipod-video.py` read selected settings from the shared file, but the settings differ by tool. For example, image sorting reads confidence and class-filter settings, while video analysis uses its CLI for confidence, sampling, and frame mode. See the [image](./docs/bipod-image-reademe.md) and [video](./docs/bipod-video-readme.md) guides for exact precedence and supported options.

Command-line options can override supported settings. See the [image](./docs/bipod-image-reademe.md) and [video](./docs/bipod-video-readme.md) guides for tool-specific behavior.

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
detection:
  classes:
    - person
    - car
    - bird
```

Only those classes will generate events.

If you only care about people:

```yaml
detection:
  classes:
    - person
```

---

## Step 4: Start Bipod

At this point Bipod will:

1. Connect to your cameras
2. Run AI detection
3. Record events
4. Save recordings under `recording.output_dir` (the current `config.yaml` example uses `./events`)

When camera audio is enabled, the capture is temporarily saved in the system temporary directory—not beside the event MP4—while FFmpeg muxes it into the video. The temporary file is deleted after the mux attempt; if muxing fails, no separate audio file is retained.

Most users can stop here and evaluate results before making further adjustments.

---

# Frame Processing Modes and Performance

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
Use `frame_mode: resize` when you want to disable tile splitting. Setting `tile_size: 0` uses the resolved model input size as the tile edge; it does not disable `tile` or `auto` processing.

`frame_mode` and `auto_max` can be set globally under `detection` and overridden per camera under `cameras.<name>`.

```yaml
detection:
  backend: auto               # auto | ov | rtx | rknn | vulkan
  frame_mode: auto            # auto | resize | tile
  auto_max: 1920              # max width/height in auto mode before tiling/resizing (0 = uncapped)
  imgsz: 640                  # target size for resize mode (and auto fallback)
  tile_size: 640              # tile edge in pixels (0 uses imgsz/default target size)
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
detection:
  classes:
    - person
    - car
    - truck
    - bird
```

Use:

```yaml
detection:
  classes:
    - person
```

Only people will generate recordings.

## Exclude Specific Classes

Example:

```yaml
detection:
  exclude:
    - cat
```

Cats will still be detected internally but will not create events.

## Increase Confidence

```yaml
detection:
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
detection:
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

This saves one image at the configured interval.

Useful for:

- Wildlife monitoring
- Construction projects
- Property monitoring
- Building training datasets

Timelapse images are saved under:

```text
<recording.output_dir>/Bipod_Timelapse/<camera>/<date>/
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

- Clean up eligible older event recordings when the quota threshold or free-space reserve is reached
- Enforce retention periods

The event archive quota counts indexed event videos, partial event videos, and any legacy audio sidecar files still present from earlier runs. New audio captures are temporary and are not retained separately. The periodic health summary reports archive size and actual free disk space; detailed quota and reserve information is available at DEBUG level. Timelapses and other non-event files affect actual free space but are not part of the event archive quota. Cleanup is an attempt to manage storage, not a guarantee that recordings will stop before a disk fills.

## Retention

Example:

```yaml
storage:
  retention_days: 30
```

Recordings older than 30 days may be automatically removed.

## Free-Space Reserve

Example:

```yaml
storage:
  minimum_free_disk_gb: 5.0
```

When available disk space falls below this reserve, cleanup tries to remove eligible unprotected event recordings. It does not pause camera capture or guarantee that enough space can be reclaimed.

---

# Camera Overrides

Individual cameras can override supported global settings. Class-filter precedence has special cases; see the [camera guide](./docs/cameras.md) before combining global and per-camera allow/deny lists.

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

For settings that support a camera override, the camera value is used for that camera.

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

At INFO level, a concise health line reports inference readiness, camera states, active events, archive size, and free disk space every five minutes by default. `health.interval_seconds` controls this cadence. Detailed memory, storage/quota, GPU-memory, and per-camera inference timing summaries remain DEBUG-only; use `level: DEBUG` to include them while investigating performance or resource usage. `detection.performance_log_interval_sec` (60 seconds by default) controls inference timing-summary cadence. Set the performance interval to `0` to disable those summaries. Warnings, errors, and important lifecycle events remain visible at INFO.

---

# Forensic Metadata in Batch Tools

The `forensics:` settings are used by the batch image and video tools for exported-image metadata, hashes, manifests, and optional visible watermarks. They are not consumed by `bipod-live.py`; live event videos and snapshots are written without that forensic-processing step. See [the image guide](./docs/bipod-image-reademe.md) and [the video guide](./docs/bipod-video-readme.md) for the batch-tool options.

---

# Complete Live Settings Reference

This section documents the live recorder's supported settings, including optional settings not enabled in the shipped example. The root [`config.yaml`](./config.yaml) is the practical example. Batch image/video tools consume only selected settings; see their individual guides for those differences.

The live loader validates some values, but it is not a strict schema: misspelled or unsupported keys may be ignored. Use the exact key names below.

## Timezone

| Key | Purpose |
|---|---|
| `timezone` | POSIX timezone string used for local timestamps on Linux. On Windows, BIPOD uses the Windows system timezone instead. SQLite archival timestamps remain UTC. |

## Cameras

Camera names are user-defined keys under `cameras`. Each camera requires `source`; camera-specific audio, detection overrides, timelapse, snapshots, and junk filtering are documented in the [camera reference](./docs/cameras.md).

### Camera audio

Audio is an optional, per-camera HTTP(S) input. Set `audio.enabled: true` and provide an `audio.url` that returns a continuous stream in the configured format:

```yaml
cameras:
  driveway:
    source: "rtsp://camera/video"
    audio:
      enabled: true
      url: "http://camera/audio"
      format: wav
      sample_rate: 16000
      channels: 1
      offset_s: 0.0
      bitrate: "64k"
      read_timeout_seconds: 15
      pts_deadband: 0.02
      pts_min_ratio: 0.70
      pts_max_ratio: 1.40
```

Capture is event-gated: it starts when the camera begins an event recording and stops when the event ends. Audio is held in a temporary file in the system temporary directory for muxing into the MP4, then that file is deleted. It is not written beside the event video. If FFmpeg is missing or muxing fails, the video remains usable but the captured audio is not retained separately. The input format must match the bytes returned by the URL.

| Key | How it is used |
|---|---|
| `audio.enabled` | Enables capture for this camera. It is not a global switch. |
| `audio.url` | HTTP(S) stream URL; required when audio is enabled. |
| `audio.format` | Input format: `wav`, `s16le`, `aac`, or `ogg`. For raw `s16le`, provide the actual sample rate and channel count below. |
| `audio.sample_rate` | Sample rate in Hz for interpreting raw `s16le`; it does not resample the source. |
| `audio.channels` | Channel count for interpreting raw `s16le`; it does not change the source stream. |
| `audio.offset_s` | Audio shift applied during mux only. Positive values add silence before audio; negative values trim the start. |
| `audio.bitrate` | AAC bitrate for the MP4 audio track. |
| `audio.read_timeout_seconds` | HTTP read timeout. A long timeout can delay event finalization; if the read thread does not stop during the initial wait, shutdown waits for it. |
| `audio.pts_deadband` | Legacy setting retained for older configurations; current duration matching does not use it. |
| `audio.pts_min_ratio` / `audio.pts_max_ratio` | Legacy settings retained for older configurations; they no longer block duration matching. |

When audio/video durations and the encoded frame count are available, BIPOD computes an output frame rate from `video frame count / target audio duration`, preserving all captured frames while matching video duration to the audio timeline. Duration differences trigger video retiming and `libx264` re-encoding; exact-duration matches can use video stream copy. This can increase event-finalization time and requires an FFmpeg build with `libx264`. Check the resulting MP4 with `ffprobe` if synchronized audio is important. The legacy `pts_*` settings no longer limit the correction.

The video may include pre-event frames from `recording.prebuffer_seconds`, but audio has no matching pre-event buffer. Audio therefore begins around the event trigger, later than the start of the video clip. If that timing matters, test a positive `audio.offset_s` approximately matching the prebuffer duration, then verify the actual output; the mux adds silence to audio, the target video duration includes the offset, and stream startup latency can affect the exact alignment.

For camera examples and per-camera override details, see [Camera Audio](./docs/cameras.md#camera-audio).

## Detection

| Key | Purpose |
|---|---|
| `detection.backend` | Inference backend: `auto`, `ov`, `rtx`, `rknn`, or `vulkan`. Automatic selection does not make an incompatible model or runtime work. |
| `detection.model` | Model path used by the live inference worker. Relative paths resolve from the project/script directory. |
| `detection.device` | Optional backend device selector where the selected inference backend supports it (for example `AUTO`, `GPU`, or a Vulkan GPU index such as `0` or `vulkan:1`). |
| `detection.confidence` | Event-trigger confidence threshold (`>0` and `<=1`). A camera-level `confidence` overrides it. |
| `detection.confidence_floor` | Lower bound for the inference confidence threshold (`>0` and `<=1`); the effective threshold is the greater of this and `confidence`. |
| `detection.interval` | Minimum interval, in seconds, between inference submissions for a camera; must be `>0`. Can be overridden by `cameras.<name>.interval`. |
| `detection.performance_log_interval_sec` | Interval between inference-stage performance summaries in seconds. Set to `0` to disable these summaries. |
| `detection.classes` | Optional global class allowlist. An empty or omitted list applies no global allowlist. |
| `detection.exclude` | Optional global denylist, applied when the camera does not define its own `classes` allowlist. |
| `detection.frame_mode` | Optional frame preparation mode: `auto`, `resize`, or `tile`. |
| `detection.auto_max` | Optional maximum frame edge in `auto` mode; `0` means uncapped. |
| `detection.imgsz` | Optional target model input size used for resize/fallback processing. |
| `detection.tile_size` | Tile width and height in pixels. `0` uses the resolved model input size as the tile edge; use `frame_mode: resize` to disable tile splitting. |
| `detection.tile_overlap` | Pixel overlap between adjacent tiles; must be non-negative and smaller than `tile_size`. |
| `detection.tile_nms_threshold` | IoU threshold used when merging duplicate detections from overlapping tiles. |
| `detection.stationary_vehicles.enabled` | Enables filtering that suppresses repeat event triggers from stationary vehicle tracks. |
| `detection.stationary_vehicles.iou_threshold` | Bounding-box overlap threshold used to associate a vehicle with its stationary anchor. |
| `detection.stationary_vehicles.min_move_ratio` | Minimum movement relative to frame width that counts as meaningful movement. |
| `detection.stationary_vehicles.anchor_ttl_seconds` | How long a stationary anchor is retained without an update. |
| `detection.stationary_vehicles.hold_seconds` | Time to suppress repeat triggers after a vehicle is considered stationary. |

See [Frame Processing Modes and Performance](#frame-processing-modes-and-performance) and the [camera reference](./docs/cameras.md) for mode details and per-camera overrides.

## Recording

| Key | Purpose |
|---|---|
| `recording.output_dir` | Root directory for event videos, the SQLite event index, the default log, and timelapse images. Relative paths resolve from the project/script directory. |
| `recording.folder_order` | Event-folder path tokens, in order. Supported tokens are `label`, `date`, and `camera`; omit a token to leave that level out. Tokens cannot repeat. |
| `recording.fourcc` | Four-character OpenCV video codec code. The current default is `mp4v`; codec availability depends on the OpenCV build. |
| `recording.fps` | Frame rate written to event videos; must be `>0` and does not set the camera's capture frame rate. |
| `recording.prebuffer_seconds` | Maximum age of buffered frames included before an event starts; must be `>=0`. |
| `recording.prebuffer_max_mb` | Memory cap for the pre-event frame buffer; must be `>=0`. |
| `recording.post_event_seconds` | How long to continue recording after the last qualifying detection; must be `>=0`. |
| `recording.max_event_seconds` | Maximum duration of one event clip; must be `>=0`. |

The shipped `config.yaml` currently contains `recording.encoder: auto`, but the live recorder does not read that key, so it has no effect. Use `recording.fourcc` to select the OpenCV codec.

## Timelapse

| Key | Purpose |
|---|---|
| `timelapse.enabled` | Enables periodic image capture independently of event detection. |
| `timelapse.interval_seconds` | Time between timelapse images per camera; valid values are 2–86400 seconds. |
| `timelapse.jpeg_quality` | JPEG quality from 1 to 100. Lower values produce smaller files. |
| `timelapse.min_free_disk_gb` | Optional global free-space reserve. Timelapse capture is skipped when free space is below this value; this is separate from the event archive quota. |

Camera-level `timelapse.enabled`, `interval_seconds`, and `jpeg_quality` override the global values.

## Storage

| Key | Purpose |
|---|---|
| `storage.enabled` | Enables automatic retention/quota cleanup. Event indexing still operates when cleanup is disabled. |
| `storage.max_size_gb` | Event archive quota for indexed event clips and legacy audio sidecars; `0` disables the quota limit. |
| `storage.minimum_free_disk_gb` | Desired minimum free-space reserve; must be `>=0`. Cleanup may remove eligible event media to try to recover space. |
| `storage.cleanup_trigger_percent` | Quota-use percentage that starts cleanup; must be `>0` and `<=100`. |
| `storage.cleanup_target_percent` | Quota-use target for cleanup; must be `>0` and lower than the trigger percentage. |
| `storage.retention_days` | Age-based retention limit for eligible event recordings; `0` disables age-based deletion. |
| `storage.cleanup_interval_minutes` | Period between cleanup checks. |

The event quota does not include timelapses or unrelated files. Cleanup is best-effort and does not guarantee that a disk cannot fill; see [Storage Management](#storage-management).

## Tracking and track export

| Key | Purpose |
|---|---|
| `tracking.activation_threshold` | Tracker confidence threshold for activating a track (`0`–`1`). |
| `tracking.minimum_consecutive_frames` | Consecutive detections required before a track is considered established; must be at least `1`. |
| `tracking.minimum_iou_threshold` | Minimum overlap used to associate detections with tracks (`0`–`1`). |
| `tracking.lost_track_buffer` | Number of missed frames a track may survive before being discarded; must be at least `1`. |
| `tracking.reference_fps` | Reference frame rate used by the tracker when interpreting its lost-track buffer. |
| `tracking.high_conf_det_threshold` | Confidence threshold for the tracker's high-confidence detection pass. |
| `tracks.enabled` | Enables writing the track CSV; it does not disable object tracking or event recording. |
| `tracks.csv` | Track CSV path, independent of `recording.output_dir`. Relative paths resolve from the project/script directory. |
| `tracks.expiry_seconds` | How long an inactive track remains available to event/track bookkeeping. |
| `tracks.min_duration_seconds` | Minimum track duration for inclusion in the exported CSV. |

## Rclone uploads

The optional uploader sends newly completed event files to an existing rclone remote. It uses `rclone copyto`, preserves paths relative to `recording.output_dir`, and never deletes local files or removes remote files. It does not backfill existing recordings when enabled.

```yaml
rclone:
  enabled: false
  executable: "rclone"
  destination: "myremote:Bipod"
  config_file: null
  upload_videos: true
  upload_snapshots: true
  upload_timeout_seconds: 600
  shutdown_timeout_seconds: 30
```

| Key | Purpose |
|---|---|
| `rclone.enabled` | Starts the asynchronous uploader. When enabled, BIPOD validates the destination and checks that the rclone executable is available. |
| `rclone.executable` | `rclone` command name or executable path; defaults to `rclone`. |
| `rclone.destination` | Destination root in `remote:path` form, using a remote configured in rclone. BIPOD appends each file's path relative to `recording.output_dir`. |
| `rclone.config_file` | Optional path to an `rclone.conf` file. When omitted, rclone uses its normal default configuration location. |
| `rclone.upload_videos` | Uploads completed event MP4s. |
| `rclone.upload_snapshots` | Uploads event track JPEGs and periodic timelapse JPEGs; defaults to `true` when rclone is enabled. |
| `rclone.upload_timeout_seconds` | Maximum time allowed for an individual `rclone copyto` command. |
| `rclone.shutdown_timeout_seconds` | Maximum time BIPOD waits for queued uploads during shutdown. |

Rclone runs on a background worker so network transfers do not block camera recording. Failed transfers and queue overflow are logged; local files remain available. Credentials stay in rclone's configuration file and should not be placed in BIPOD YAML. Uploads are queued only for new files created while the live recorder is running.

## Camera capture, reconnection, and junk filtering

| Key | Purpose |
|---|---|
| `capture.open_timeout_ms` | Open timeout in milliseconds for supported capture backends. |
| `capture.read_timeout_ms` | Read timeout in milliseconds for supported capture backends. |
| `reconnection.enabled` | Enables retry/restart after camera connection failures. |
| `reconnection.initial_delay` | Initial retry delay in seconds. |
| `reconnection.maximum_delay` | Maximum retry delay in seconds. |
| `reconnection.backoff_multiplier` | Multiplier applied to the retry delay after each failed attempt. |
| `reconnection.maximum_failed_reads` | Consecutive failed frame reads before the capture is restarted. |
| `reconnection.frozen_frame_timeout` | Seconds without a changed frame before reconnecting; `0` disables frozen-frame detection. |
| `reconnection.stable_connection_reset` | Stable-connection duration in seconds after which retry backoff resets. |
| `junk_filter.enabled` | Enables rejection of obviously unusable frames before inference. |
| `junk_filter.min_resolution` | Minimum accepted shortest frame edge in pixels. |
| `junk_filter.log_interval_seconds` | Interval between summaries of rejected junk frames. |

Camera-level `junk_filter` values override the global settings. See [Junk Frame Filtering](./docs/cameras.md#junk-frame-filtering).

## Health and logging

| Key | Purpose |
|---|---|
| `health.interval_seconds` | Interval between concise INFO health summaries; defaults to 300 seconds. |
| `health.model_load_timeout_seconds` | Time allowed for the inference worker to load its model before recovery is attempted. |
| `health.inference_timeout_seconds` | Maximum time without inference progress before recovery is attempted. |
| `health.camera_frame_timeout_seconds` | Maximum time without a camera frame before that camera worker is restarted. |
| `logging.level` | Console and file verbosity: `DEBUG`, `INFO`, `WARNING`, or `ERROR`. |
| `logging.file` | Optional log-file path override. When omitted, the log is `<recording.output_dir>/bipod.log`. |
| `logging.max_bytes` | Maximum size of the active log file before rotation. |
| `logging.backup_count` | Number of rotated log files to retain. |

## Snapshots

| Key | Purpose |
|---|---|
| `snapshots.enabled` | Enables best-per-track event snapshots alongside event clips. |
| `snapshots.mode` | `crop` saves a padded object crop; `full` saves the full frame. |
| `snapshots.crop_padding` | Fractional padding around the object's bounding box in crop mode. |
| `snapshots.min_confidence` | Minimum detection confidence for an object snapshot. |
| `snapshots.jpeg_quality` | Snapshot JPEG quality from 1 to 100. |

Per-camera `snapshots` values override the global settings. Event snapshots are distinct from periodic timelapse images.

## Meshtastic notifications

| Key | Purpose |
|---|---|
| `meshtastic.enabled` | Enables sending track notifications over a connected Meshtastic device. |
| `meshtastic.port` | Serial port for the device; `null` lets the Meshtastic library choose its default. |
| `meshtastic.channel_index` | Meshtastic channel index used to send messages. |
| `meshtastic.classes` | Classes that may generate notifications. |
| `meshtastic.cooldown_seconds` | Minimum time between notifications for the same camera and class. |
| `meshtastic.prefix` | Text prefix at the start of each notification. |

The `meshtastic` Python package and a working device connection are required. The notifier runs only when enabled.

## MeshCore notifications

MeshCore is a separate integration from Meshtastic and has its own optional `meshcore:` section; the shipped `config.yaml` does not include it. These are the settings read by the MeshCore notifier:

```yaml
meshcore:
  enabled: false
  transport: serial        # serial | ble | tcp
  port: null               # serial device, BLE address, or TCP host
  tcp_port: 5000            # used only when transport is tcp
  channel_index: 0         # used when recipient is unset
  recipient: null          # optional direct-message recipient
  classes:
    - person
  cooldown_seconds: 60
  prefix: "Bipod"
```

| Key | Purpose |
|---|---|
| `meshcore.enabled` | Enables the MeshCore worker; defaults to false. |
| `meshcore.transport` | Connection type: `serial`, `ble`, or `tcp`. If omitted, defaults to serial. When enabled, unsupported values fail startup. |
| `meshcore.port` | Serial device path for `serial`; BLE address for `ble`; host name/address for `tcp`. It may be omitted for serial auto-selection, but is required for BLE and TCP. |
| `meshcore.tcp_port` | TCP port used with `transport: tcp`; defaults to `5000` and must be 1–65535. |
| `meshcore.channel_index` | Non-negative channel index for channel messages; used only when `recipient` is empty. |
| `meshcore.recipient` | Optional direct-message contact name or recipient identifier. If set, channel sending is not used. |
| `meshcore.classes` | Object classes allowed to notify. If omitted or empty, the implementation defaults to `person`. |
| `meshcore.cooldown_seconds` | Minimum delay between notifications from the same camera; the implementation enforces at least 5 seconds. The cooldown is per camera, not per class. |
| `meshcore.prefix` | Prefix prepended to the notification text; defaults to `Bipod`. |

When enabled, MeshCore is notified when a new track is first observed, subject to the `classes` filter and per-camera cooldown. A notification contains the class, camera, track ID, and local clock time. Meshtastic and MeshCore can both be enabled; each receives the same new-track event and applies its own filters.

The worker sends asynchronously through a queue holding up to 16 messages. If the queue is full, the alert is dropped and a warning is logged; that dropped alert does not consume the camera's cooldown. Sending uses the `meshcore` Python package, which must be importable in the live recorder's environment; if the import fails, the worker logs a warning and exits. MeshCore has top-level settings only, with no per-camera class or cooldown overrides.
