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

Complete reference for all per-camera configuration options currently supported by `bipod-live.py`.

This guide focuses on practical usage rather than implementation details. Every option documented here is read by the current BIPOD Live configuration system and may be defined on a per-camera basis.

---

## ⚠️ Important Configuration Behaviour

Before editing camera settings, there are a few behaviours that catch users out more often than anything else.

### `classes` Replaces The Global List
If a camera defines its own `classes`, it replaces the global list entirely.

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

### `exclude` Always Wins
If a class appears in both `classes` and `exclude`, it will be removed.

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

### `classes: []` Is Not The Same As Missing

#### Accept Everything
```yaml
classes: []
```
Accept any class emitted by the model.

#### Inherit Global Classes
```yaml
# classes omitted
```
Use whatever is defined under `detection.classes`.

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
    source: "http://192.168.50.10:81/stream"
```

---

## Camera Source

### `source`
* **Required:** Yes
* **Description:** Defines where frames are captured from.

#### Supported Sources

* **HTTP MJPEG Stream** *(Common on ESP32-CAM devices)*
  ```yaml
  source: "http://192.168.50.10:81/stream"
  ```

* **RTSP Stream** *(Common on IP cameras and NVRs)*
  ```yaml
  source: "rtsp://user:password@192.168.50.10:554/stream1"
  ```

* **Local Webcam** *(Uses the first local camera device)*
  ```yaml
  source: 0
  ```

* **Local Video File** *(Useful for testing)*
  ```yaml
  source: "C:/Videos/test.mp4"
  ```

---

## Detection Settings

These settings control how detection runs for a specific camera.

### `confidence`
* **Type:** Float
* **Range:** `0.0` - `1.0`
* **Description:** Overrides the global confidence threshold.

```yaml
cam_front:
  source: "http://192.168.50.10:81/stream"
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

#### Current Status
The setting is validated but is not currently applied by the runtime scheduler. At present, inference timing is still controlled globally via:

```yaml
detection:
  interval:
```
*Future releases may use the per-camera value directly.*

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

#### Accept Everything
```yaml
classes: []
```
No filtering. Every model output is accepted.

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
  source: "http://192.168.50.10:81/stream"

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
  source: "http://192.168.50.40:81/stream"

  junk_filter:
    enabled: false
```

#### Stricter Camera
```yaml
cam_hd_gate:
  source: "http://192.168.50.50:81/stream"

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
    source: "http://192.168.50.10:81/stream"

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
    source: "http://192.168.50.20:81/stream"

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
    source: "http://192.168.50.30:81/stream"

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


