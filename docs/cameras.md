BIPOD Live Camera Configuration Reference

Complete per-camera option reference for bipod-live.py

This guide documents every configuration option that can be defined under a cameras.<name> block. Information is derived directly from validate_config(), Supervisor.cam_overrides, camera_process(), and inference_process().

Minimal Camera Configuration

The only required field is source.

cameras:
  cam_10:
    source: "http://192.168.50.10:81/stream"

Everything else is optional.

1. source - Camera Source (Required)

Defines where frames are captured from.

Source Type	Example
HTTP MJPEG Stream	source: "http://192.168.50.10:81/stream"
RTSP Stream	source: "rtsp://user:pass@192.168.50.10:554/stream1"
Local Webcam	source: 0
Video File	source: "C:/Videos/test.mp4"
Runtime Behaviour
HTTP/HTTPS MJPEG streams use the built-in HttpMjpegStream
RTSP streams use cv2.CAP_FFMPEG
Other sources use cv2.CAP_ANY
2. confidence - Per-Camera Detection Threshold

Type: float
Range: 0 < value ≤ 1
Default: detection.confidence

Overrides the global detection confidence for a single camera.

cameras:
  cam_10:
    source: "http://192.168.50.10:81/stream"
    confidence: 0.55
 
  cam_20:
    source: "http://192.168.50.20:81/stream"
    confidence: 0.30
Typical Usage
Value	Behaviour
0.25-0.35	More sensitive, more detections, more false positives
0.45-0.60	Good general-purpose range
0.70+	Very strict detections
3. interval - Per-Camera Inference Interval

Type: float
Constraint: > 0 seconds
Default: detection.interval

Controls how frequently a camera submits its latest frame for inference.

cam_10:
  source: "http://192.168.50.10:81/stream"
  interval: 0.5
 
cam_20:
  source: "http://192.168.50.20:81/stream"
  interval: 2.0
 
Example
Value	Effect
0.5	Inference twice per second
1.0	Once per second
2.0	Every two seconds

⚠️ Current Implementation Note
interval is validated by the configuration system, but is not currently applied at runtime. The supervisor currently uses only the global detection.interval value.

4. frame_mode - Frame Processing Strategy

Type: string
Values:

"auto"
"resize"
"tile"

Default: detection.frame_mode

Determines how frames are prepared before inference.

resize

Entire frame is resized to imgsz × imgsz.

✅ Fastest
✅ Lowest CPU usage
❌ Small distant objects may become undetectable

frame_mode: "resize"
imgsz: 640
tile

Frame is split into overlapping tiles.

✅ Best for distant people, vehicles, cameras covering large areas
❌ More inference calls

frame_mode: "tile"
tile_size: 640
tile_overlap: 128
auto

Automatically chooses between resize and tiling.

✅ Recommended for most deployments

frame_mode: "auto"
5. auto_max - Auto Mode Resolution Cap

Type: int
Constraint: >= 0
Default: detection.auto_max

Only used when:

frame_mode: "auto"

Limits excessively large frames before processing.

cam_10:
  source: "http://192.168.50.10:81/stream"
  frame_mode: "auto"
  auto_max: 1920
 
Why use it?

A 4K camera can generate many tiles. auto_max reduces the frame first, preventing excessive inference workload.

6. imgsz - Model Input Size

Type: int
Constraint: > 0
Default: detection.imgsz

Model input resolution used for inference.

cam_10:
  source: "http://192.168.50.10:81/stream"
  imgsz: 640
Recommendation

For most YOLO exports:

imgsz: 640

Leave this alone unless your model specifically requires a different input size.

7. tile_size - Tile Dimensions

Type: int
Constraint: > 0

Default: detection.tile_size

Size of each inference tile when using:

frame_mode: "tile"
frame_mode: "auto" (when tiling is triggered)
cam_10:
  source: "http://192.168.50.10:81/stream"
  frame_mode: "tile"
  tile_size: 512
Trade-Off
Larger Tile	Smaller Tile
Fewer inference calls	More inference calls
Lower CPU load	Better distant-object detail
8. tile_overlap - Tile Boundary Protection

Type: int

Constraint:

0 ≤ tile_overlap < tile_size
 

Default: detection.tile_overlap

Objects near tile boundaries can otherwise be cut in half.

cam_10:
  source: "http://192.168.50.10:81/stream"
  frame_mode: "tile"
  tile_size: 640
  tile_overlap: 128
Typical Value
tile_overlap: 128

Approximately 20% overlap works well for most deployments.

9. classes - Per-Camera Allowlist

Type: list[str]

Overrides detection.classes for this camera only.

Restrict Detection Classes
cam_10:
  source: "http://192.168.50.10:81/stream"
  classes:
    - person
    - dog

Only those classes are accepted.

Accept Everything
classes: []

No class filtering is applied.

Inherit Global Classes
# classes omitted

or

classes:

Both inherit detection.classes.

Equivalent YAML Syntax
classes: ["person", "car"]
classes:
  - person
  - car
classes: [person, car]
Important Behaviour

✅ Present → overrides global list

✅ Absent → inherits global list

✅ [] → accepts everything

Class matching is case-insensitive.

10. exclude - Per-Camera Denylist

Type: list[str]

Applied after classes.

cam_10:
  source: "http://192.168.50.10:81/stream"
  classes:
    - person
    - car
    - dog
  exclude:
    - dog

Effective result:

person
car
Rule

exclude always wins over classes.

11. exclude_classes - Legacy Alias

Type: list[str]

Alias for:

exclude:

Example:

cam_10:
  source: "http://192.168.50.10:81/stream"
  exclude_classes:
    - cow
    - sheep
Recommendation

Pick one convention and use it consistently.

Prefer:

exclude:

for all new configurations.

12. timelapse - Per-Camera Timelapse Overrides

Type: mapping

Only active when global timelapse is enabled.

Global Configuration
timelapse:
  enabled: true
  interval_seconds: 60
Camera-Specific Override
cameras:
  cam_10:
    source: "http://192.168.50.10:81/stream"
    timelapse:
      interval_seconds: 30
      jpeg_quality: 70
Available Options
Key	Type	Constraint
interval_seconds	float	2.0 ≤ value ≤ 86400
jpeg_quality	int	1 ≤ value ≤ 100
Not Supported Per Camera
min_free_disk_gb

This remains a global-only setting.

13. junk_filter - Per-Camera Frame Quality Filter

Type: mapping

Drops unusable frames before they reach inference.

Useful for:

Lost streams
Corrupted frames
Completely black images
Completely white images
Tiny frames
Extreme aspect ratios
Global Configuration
junk_filter:
  enabled: true
  min_resolution: 240
  log_interval_seconds: 60
Camera Overrides
cam_10:
  source: "http://192.168.50.10:81/stream"
  junk_filter:
    enabled: false

Useful for cameras that are routinely dark at night.

cam_20:
  source: "http://192.168.50.20:81/stream"
  junk_filter:
    enabled: true
    min_resolution: 320
    log_interval_seconds: 120
Available Options
Key	Type	Constraint	Purpose
enabled	bool	—	Enable or disable filtering
min_resolution	int	≥ 16	Reject very small frames
log_interval_seconds	float	≥ 1	Logging summary interval
Complete Worked Example
cameras:
 
  # Front Door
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
 
  # Backyard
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
 
  # Paddock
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
Quick Reference
Key	Type	Global Default	Used By
source	str/int	Required	camera_process()
confidence	float	detection.confidence	inference_process()
interval	float	detection.interval	Validated only
frame_mode	auto/resize/tile	detection.frame_mode	inference_process()
auto_max	int	detection.auto_max	inference_process()
imgsz	int	detection.imgsz	inference_process()
tile_size	int	detection.tile_size	inference_process()
tile_overlap	int	detection.tile_overlap	inference_process()
classes	list[str]	detection.classes	Allowlist override
exclude	list[str]	detection.exclude	Denylist
exclude_classes	list[str]	detection.exclude_classes	Legacy alias
timelapse.interval_seconds	float	Global timelapse value	Timelapse scheduler
timelapse.jpeg_quality	int	Global timelapse value	Timelapse scheduler
junk_filter.enabled	bool	junk_filter.enabled	camera_process()
junk_filter.min_resolution	int	junk_filter.min_resolution	camera_process()
junk_filter.log_interval_seconds	float	junk_filter.log_interval_seconds	camera_process()
Important Semantics
⚠️ classes Replaces, It Does Not Merge

This is the most common configuration mistake.

detection:
  classes:
    - person
    - car
    - dog
 
cameras:
  cam_10:
    classes:
      - person

cam_10 now sees only person.

It no longer sees:

car
dog
⚠️ exclude Always Wins
classes:
  - person
  - dog
 
exclude:
  - dog

Result:

person
⚠️ Empty List Is Not The Same As Missing
classes: []

Means:

Accept every class the model emits.

Whereas:

# classes omitted

Means:

Inherit detection.classes

⚠️ Unknown Keys Are Silently Ignored
confidance: 0.50

No error will be raised.

The option simply won't apply.

Always verify configuration changes using a real detection test after editing your YAML.

✅ Best Practice: Start with only source, confirm detections work, then add filtering, tiling, timelapse, and junk filter tuning one setting at a time. This makes troubleshooting dramatically easier.
