# BIPOD Live Camera Configuration Reference

## Recommended Approach

For most users:

1. Start with `source`.
2. Confirm detections are working.
3. Add `classes`.
4. Add `exclude` if required.
5. Enable `tile` mode only if distant-object detection is needed.
6. Configure `timelapse`.
7. Tune `junk_filter`.

> A simple working configuration is almost always better than a complex configuration that has not yet been validated. 😄

Reference for camera-level settings supported by `bipod-live.py`. Only settings that explicitly support a camera override should be placed under `cameras.<name>`; global-only settings remain under their top-level section.

This guide focuses on practical usage rather than implementation details. The current example configuration is [`../config.yaml`](../config.yaml).

---

## ⚠️ Important Configuration Behaviour

Before editing camera settings, there are a few behaviours that catch users out more often than anything else.

### A Camera `classes` List Overrides Global Class Filtering
If a camera defines `classes`, only classes in that camera list can pass the allowlist. The camera's `exclude` list still takes precedence.

**Global:**
```yaml
detection:
  classes:
    - person
    - car
    - dog
```

**Camera:**
```yaml
cameras:
  front_gate:
    classes:
      - person
```

**Result:**
```text
person
```

**Not:**
```text
person
car
dog
```

### Camera `exclude` Always Wins
The per-camera `exclude` list rejects a class even if it is in that camera's `classes` list. Global `exclude` is applied when no camera-level `classes` allowlist is supplied.

```yaml
classes:
  - person
  - dog

exclude:
  - dog
```

**Result:**
```text
person
```

### Empty and Missing Camera `classes` Behave Differently

#### Accept All Classes Globally
```yaml
detection:
  classes: []
```
An empty global allowlist means that no global allowlist is applied (subject to exclusions).

#### Inherit Global Filtering for a Camera
```yaml
# omit cameras.<name>.classes
```
The camera uses global `detection.classes` and `detection.exclude` settings.

#### Accept No Classes for One Camera
```yaml
cameras:
  quiet_camera:
    classes: []
```
An explicitly empty camera-level `classes` list matches no classes. Omit the key to inherit the global policy.

The effective filtering order is:

1. A camera-level `exclude` always rejects its class.
2. If camera-level `classes` is supplied, that list determines what remains; global allow/exclude lists are bypassed.
3. Otherwise, global `classes` is applied when non-empty, then global `exclude`.

### Unknown Settings Are Ignored
Typos do not generate errors.

```yaml
confidance: 0.55
```
Will simply be ignored.

> **Tip:** Always test configuration changes using a real camera and a real detection event.

---

## Quick Start

The smallest possible camera definition contains only a `source`. Everything else is optional.

```yaml
cameras:
  cam_10:
    source: "http://192.168.1.10:81/stream"
```

---

## Camera Source

### `source`
* **Required:** Yes
* **Description:** Defines where frames are captured from.

#### Supported Sources

* **HTTP MJPEG Stream** *(Common on ESP32-CAM devices)*
  ```yaml
  source: "http://192.168.1.10:81/stream"
  ```

* **RTSP Stream** *(Common on IP cameras and NVRs)*
  ```yaml
  source: "rtsp://user:password@192.168.1.10:554/stream1"
  ```

* **Local Webcam** *(Uses the first local camera device)*
  ```yaml
  source: 0
  ```

* **Local Video File** *(Useful for testing)*
  ```yaml
  source: "C:/Videos/test.mp4"
  ```

## Camera Audio

Audio is configured separately for each camera. Capture runs only while that camera has an active recording event.

```yaml
cameras:
  driveway:
    source: "rtsp://camera/stream"
    audio:
      enabled: true
      url: "http://camera/audio"
      format: wav
      sample_rate: 16000
      channels: 1
      offset_s: 0.0
      bitrate: "64k"
```

When enabled, `audio.url` is required. Supported formats are `wav`, `s16le`, `aac`, and `ogg`. Captured audio is temporarily stored in the system temporary directory for muxing into the MP4, not beside the event video, and deleted afterward. If FFmpeg is missing or muxing fails, no separate audio file is retained. The input format must match the stream bytes; raw `s16le` is interpreted using the configured sample rate and channel count.

| Key | Purpose |
|---|---|
| `audio.enabled` | Starts event-gated audio capture when true. |
| `audio.url` | HTTP audio-stream URL; required when audio is enabled. |
| `audio.format` | Stream format: `wav`, `s16le`, `aac`, or `ogg`. |
| `audio.sample_rate` | Sample rate in Hz. Used to interpret raw `s16le` audio. |
| `audio.channels` | Number of channels. Used to interpret raw `s16le` audio. |
| `audio.offset_s` | Mux-time audio shift in seconds; positive adds silence before audio, negative trims the start of audio. |
| `audio.bitrate` | AAC output bitrate used when muxing, for example `64k`. |
| `audio.read_timeout_seconds` | Maximum HTTP read timeout in seconds. |
| `audio.pts_deadband` | Legacy setting retained for older configurations; current duration matching does not use it. |
| `audio.pts_min_ratio` | Legacy setting retained for older configurations; it no longer blocks duration matching. |
| `audio.pts_max_ratio` | Legacy setting retained for older configurations; it no longer blocks duration matching. |

`sample_rate` and `channels` matter when the input is raw `s16le`; WAV and compressed formats carry their own stream metadata. If muxing is unavailable or fails, BIPOD logs a warning and discards the temporary audio file.

When both durations and the encoded frame count are available, BIPOD targets the audio timeline duration and computes the output frame rate as `video frame count / target duration`. It preserves the captured frames and retimes/re-encodes video with `libx264` when the durations differ; this also applies to short clips and ratios outside the legacy settings. Exact-duration matches can use video stream copy. The `pts_deadband`, `pts_min_ratio`, and `pts_max_ratio` settings are retained for compatibility but no longer gate the correction. Re-encoding can increase event-finalization time, and the FFmpeg build must include `libx264`.

The video may contain pre-event footage from `recording.prebuffer_seconds`, while audio capture starts at the event and has no corresponding audio prebuffer. If needed, a positive `offset_s` roughly equal to the prebuffer can delay audio toward the event point; BIPOD adds silence to the muxed audio and includes that offset in the target video duration. A negative offset trims the start of the muxed audio. Test and verify the resulting clip because audio-stream startup time can vary.

---

## Detection Settings

These settings control how detection runs for a specific camera.

### `confidence`
* **Type:** Float
* **Range:** greater than `0.0` and at most `1.0`
* **Description:** Overrides the global confidence threshold.

```yaml
cam_front:
  source: "http://192.168.1.10:81/stream"
  confidence: 0.55
```

#### Typical Values

| Confidence | Behaviour |
| :--- | :--- |
| `0.25` | Sensitive |
| `0.35` | Balanced |
| `0.45` | Conservative |
| `0.60` | Strict |
| `0.70+` | Very strict |

#### Examples
* **Driveway camera:**
  ```yaml
  confidence: 0.45
  ```
* **Noisy night camera:**
  ```yaml
  confidence: 0.60
  ```

---

### `interval`
* **Type:** Float
* **Constraint:** Greater than `0`
* **Description:** Defines how often inference should occur.

```yaml
interval: 1.0
```

#### Examples
```yaml
interval: 0.5  # Twice per second
interval: 2.0  # Every two seconds
```

The per-camera value overrides the global inference interval. If omitted, inference uses:

```yaml
detection:
  interval: 1.0
```

The live scheduler uses the per-camera value when deciding how often to submit that camera's frames for inference.

---

## Frame Processing

Frame processing determines how images are prepared before being sent to the model.

### `frame_mode`
* **Type:** String
* **Valid values:** `auto`, `resize`, `tile`

#### Resize Mode
```yaml
frame_mode: "resize"
```
Entire frame is resized to model input resolution.

* **Advantages:** Fastest, lowest CPU usage, lowest memory usage
* **Disadvantages:** Small objects become harder to detect
* **Best for:** Doorways, indoor cameras, close-range scenes

#### Tile Mode
```yaml
frame_mode: "tile"
```
Splits the frame into overlapping inference tiles.

* **Advantages:** Excellent distant-object detection, preserves image detail
* **Disadvantages:** More inference calls, higher CPU usage
* **Best for:** Farms, paddocks, wildlife cameras, large outdoor scenes

#### Auto Mode
```yaml
frame_mode: "auto"
```
Automatically decides whether resizing or tiling is appropriate. **Recommended for most users.**

---

### `auto_max`
* **Type:** Integer
* **Condition:** Only applies when `frame_mode: "auto"`
* **Description:** Limits excessively large images before processing.

```yaml
auto_max: 1920
```

* **Useful for:** 4K cameras, high-resolution security cameras, wide-angle outdoor cameras.
* *Note: Without a cap, an extremely large frame may generate a large number of tiles.*

---

### `imgsz`
* **Type:** Integer
* **Description:** Model input resolution.

```yaml
imgsz: 640
```
For nearly all YOLO exports, `imgsz: 640` is standard. Users rarely need to change this setting.

---

### `tile_size`
* **Type:** Integer
* **Description:** Tile width and height.

```yaml
tile_size: 640
```
* **Smaller values:** More detail, more inferences
* **Larger values:** Fewer inference passes, lower overhead

---

### `tile_overlap`
* **Type:** Integer
* **Description:** Overlap between neighbouring tiles. Helps prevent objects from being cut across tile boundaries.

```yaml
tile_overlap: 128
```
* **Typical values:** `64`, `96`, `128`

---

## Class Filtering

Class filtering allows each camera to focus on only the objects that matter.

### `classes`
* **Type:** List of strings
* **Description:** Per-camera allowlist. Only those classes will trigger detections.

```yaml
classes:
  - person
  - dog
```

#### Accept No Classes
```yaml
classes: []
```
For a camera-level allowlist, an explicitly empty list matches no classes. Omit the camera-level `classes` key to inherit the global policy. An empty global `detection.classes` list means there is no global allowlist.

#### Typical Examples
* **People only:**
  ```yaml
  classes:
    - person
  ```
* **Vehicles:**
  ```yaml
  classes:
    - car
    - truck
    - bus
  ```
* **Wildlife:**
  ```yaml
  classes:
    - bird
    - cat
    - dog
  ```

---

### `exclude`
* **Type:** List of strings
* **Description:** Per-camera denylist. Applied after allowlist filtering.

```yaml
classes:
  - person
  - dog
  - cat

exclude:
  - cat
```

**Result:**
```text
person
dog
```

---

### `exclude_classes`
Legacy alias for `exclude:`.

```yaml
exclude_classes:
  - sheep
  - cow
```
> **Note:** For new configurations it is generally better to standardise on `exclude:`.

---

## Timelapse Settings

### `timelapse`
Allows camera-specific timelapse configuration. These settings override the global `timelapse` section for a single camera.

**Global:**
```yaml
timelapse:
  enabled: true
  interval_seconds: 60
  jpeg_quality: 50
```

**Camera override:**
```yaml
cam_front:
  source: "http://192.168.1.10:81/stream"

  timelapse:
    interval_seconds: 30
    jpeg_quality: 70
```

#### `interval_seconds`
How often snapshots are saved.
```yaml
interval_seconds: 30   # Every 30 seconds
interval_seconds: 300  # Every 5 minutes
```

#### `jpeg_quality`
JPEG compression quality.
```yaml
jpeg_quality: 50  # Smaller files
jpeg_quality: 90  # Higher image quality
```

#### Global-Only Timelapse Options
These cannot currently be overridden per camera:
* `min_free_disk_gb`

---

## Event Snapshot Settings

The global `snapshots` section controls the highest-confidence snapshot saved for each tracked object in an event. These JPEGs are written beside the event MP4; they are separate from periodic timelapse images.

```yaml
snapshots:
  enabled: true
  mode: crop               # crop | full
  crop_padding: 0.15
  min_confidence: 0.4
  jpeg_quality: 85
```

Each setting can be overridden per camera under `cameras.<name>.snapshots` (the legacy singular `snapshot` key is also accepted):

```yaml
cameras:
  driveway:
    source: "rtsp://camera/stream"
    snapshots:
      enabled: false
```

| Key | Purpose |
|---|---|
| `snapshots.enabled` | Enables or disables event snapshots. |
| `snapshots.mode` | `crop` saves a padded object crop; `full` saves the full frame. |
| `snapshots.crop_padding` | Fractional padding around the object's bounding box in crop mode. |
| `snapshots.min_confidence` | Minimum confidence required for an event snapshot. |
| `snapshots.jpeg_quality` | JPEG quality from 1 to 100. |

---

## Junk Frame Filtering

### `junk_filter`
Allows per-camera adjustment of the junk-frame detector. The junk filter removes frames that are obviously unusable before detection occurs, which can save significant inference time on unstable cameras.

#### Commonly Rejected Frames
* Completely black images
* Completely white images
* Tiny images
* Corrupt frames
* Invalid aspect ratios
* Uniform-colour frames

#### Global Example
```yaml
junk_filter:
  enabled: true
  min_resolution: 240
  log_interval_seconds: 60
```

#### Disable For One Camera
Useful for night-vision cameras, very dark scenes, or cameras intentionally aimed into low-light areas:
```yaml
cam_dark_shed:
  source: "http://192.168.1.40:81/stream"

  junk_filter:
    enabled: false
```

#### Stricter Camera
```yaml
cam_hd_gate:
  source: "http://192.168.1.50:81/stream"

  junk_filter:
    enabled: true
    min_resolution: 320
    log_interval_seconds: 120
```

#### Supported Options
* **`enabled`**: Turn filtering on or off (`enabled: true`).
* **`min_resolution`**: Reject frames whose shortest edge falls below the threshold (`min_resolution: 320`).
* **`log_interval_seconds`**: Controls how frequently junk-frame summaries appear in logs (`log_interval_seconds: 120`).

---

## Complete Example Configuration

```yaml
cameras:

  # Front Door Camera
  cam_front:
    source: "http://192.168.1.10:81/stream"

    confidence: 0.45

    frame_mode: "tile"
    tile_size: 640
    tile_overlap: 128
    auto_max: 1920

    classes:
      - person
      - dog

    exclude:
      - dog

    junk_filter:
      enabled: true
      min_resolution: 240

    timelapse:
      interval_seconds: 30

  # Backyard Camera
  cam_back:
    source: "http://192.168.1.20:81/stream"

    confidence: 0.60

    frame_mode: "resize"
    imgsz: 640

    classes:
      - car
      - truck

    junk_filter:
      enabled: true
      min_resolution: 240

  # Paddock Camera
  cam_paddock:
    source: "http://192.168.1.30:81/stream"

    confidence: 0.55

    frame_mode: "auto"
    auto_max: 1920

    tile_size: 640
    tile_overlap: 96

    classes:
      - person

    exclude: []

    junk_filter:
      enabled: true
      min_resolution: 320
      log_interval_seconds: 120

    timelapse:
      interval_seconds: 120
      jpeg_quality: 60
```

---

## Quick Reference

| Setting | Type | Default |
| :--- | :--- | :--- |
| `source` | `str` / `int` | **Required** |
| `confidence` | `float` | `detection.confidence` |
| `interval` | `float` | `detection.interval` |
| `frame_mode` | `auto` / `resize` / `tile` | `detection.frame_mode` |
| `auto_max` | `int` | `detection.auto_max` |
| `imgsz` | `int` | `detection.imgsz` |
| `tile_size` | `int` | `detection.tile_size` |
| `tile_overlap` | `int` | `detection.tile_overlap` |
| `classes` | `list[str]` | `detection.classes` |
| `exclude` | `list[str]` | `detection.exclude` |
| `exclude_classes` | `list[str]` | `detection.exclude_classes` |
| `timelapse.interval_seconds` | `float` | `timelapse.interval_seconds` |
| `timelapse.jpeg_quality` | `int` | `timelapse.jpeg_quality` |
| `junk_filter.enabled` | `bool` | `junk_filter.enabled` |
| `junk_filter.min_resolution` | `int` | `junk_filter.min_resolution` |
| `junk_filter.log_interval_seconds` | `float` | `junk_filter.log_interval_seconds` |

---


