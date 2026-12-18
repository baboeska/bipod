# BIPOD Live Runtime and Configuration Reference

This guide describes what the live recorder does with its configuration. The active example configuration is [`../config.yaml`](../config.yaml); the broader option guide is [`../CONFIGURATION.md`](../CONFIGURATION.md), and per-camera details are in [`cameras.md`](./cameras.md).

## What `bipod-live.py` does

The live program runs camera capture workers and a shared inference worker under a supervisor. It reconnects workers when configured health limits are reached, tracks detections, and writes an event clip when a configured detection triggers recording. Pre-event footage comes from a bounded buffer; recording then continues for the configured post-event interval or until the maximum event length is reached.

This is event recording, not an always-on video archive. Each camera can also have event-gated audio capture, event snapshots, and periodic timelapse capture enabled separately. Optional rclone uploads can send new event videos and selected snapshots to a configured remote.

## Command line

```text
python bipod-live.py [-c CONFIG] [--log-level LOG_LEVEL]
```

`-c` / `--config` selects a YAML file and defaults to `config.yaml`. `--log-level` overrides the YAML logging level for this run. Backend selection is configured under `detection.backend`; there is no live-program `--backend`, `--check-config`, or `--self-test` option in the current CLI. Use `--help` to see the current options.

## Configuration areas

| Section | What it controls |
|---|---|
| `timezone` | Local log and event timestamps |
| `cameras` | Camera sources, per-camera detection overrides, audio, timelapse, snapshots, and junk filtering |
| `detection` | Model/backend, confidence, class filters, inference cadence, frame preparation, and stationary-vehicle suppression |
| `tracking` | How detections are associated into object tracks |
| `recording` | Output root, folder order, codec, frame rate, pre/post buffer, and maximum event duration |
| `rclone` | Optional upload of completed event videos and snapshots to an rclone remote |
| `tracks` | Whether track rows are exported to CSV and their expiry/minimum-duration rules |
| `snapshots` | Best-per-track event snapshots saved alongside event media |
| `timelapse` | Periodic images, independent of event recording |
| `storage` | Event-archive quota, retention, cleanup trigger/target, and desired free-space reserve |
| `capture` | Camera stream open and read timeouts |
| `reconnection` | Camera retry/backoff and frozen-frame recovery settings |
| `junk_filter` | Rejection of unusable frames before inference |
| `health` | Health-summary cadence and worker timeout/recovery thresholds |
| `logging` | Console/file level, rotating log size, backups, and optional log-file override |
| `meshtastic` | Optional notification settings |
| `meshcore` | Optional asynchronous notifications for newly observed tracks |

The [configuration guide](../CONFIGURATION.md#complete-live-settings-reference) documents the individual settings and their effects. The [camera reference](./cameras.md) covers per-camera overrides, audio, snapshots, and filtering.

### Detection and class filters

`detection.backend` is normally `auto`; supported model format and runtime packages still need to match the selected device. `detection.interval` sets the global inference cadence and may be overridden per camera.

The `classes` and `exclude` settings filter detections before tracking:

- A camera-level `exclude` always rejects matching classes.
- If a camera has its own `classes` list, that list controls its allowlist and global class filters are bypassed.
- Otherwise, a non-empty global `detection.classes` list is applied, followed by global exclusions.
- An omitted camera-level `classes` inherits the global policy; an explicitly empty camera-level list matches no classes.

`frame_mode` can be `resize`, `tile`, or `auto`. Resizing is cheaper; tiling preserves detail for distant/small objects at additional inference cost. `auto` selects a preparation path using the configured frame and tile limits.

### Event media and output layout

The current example sets `recording.output_dir` to `./events`. The output root is configurable; event folders are assembled using `recording.folder_order` (the current example uses label/date/camera).

```text
<recording.output_dir>/
├── bipod-index.sqlite3
├── bipod.log
├── <label>/<date>/<camera>/
│   ├── <event>.mp4
│   └── <event>_track_*.jpg          # when event snapshots are enabled
└── Bipod_Timelapse/<camera>/<date>/ # when timelapse is enabled
```

By default, the track CSV is written to `tracks.csv` in the project/script directory. The `tracks.csv` setting can select another path; it is not automatically placed under `recording.output_dir`.

Audio capture starts for an active event. The recorder temporarily stores the captured bytes in the system temporary directory, not beside the event MP4, and attempts to mux them into the video. It deletes the temporary file afterward. If muxing fails, the video remains but a separate audio file is not kept.

Snapshots of tracked objects and periodic timelapse images are separate features. Timelapses do not require a detection event.

### Storage and logging

The event quota accounts for indexed event videos and partial event videos. Timelapses and unrelated files count against actual filesystem free space, not the event archive quota. Cleanup cannot guarantee the disk will never fill.

At the configured health interval, the log reports worker/camera status, process and system memory, archive use against quota, and actual free disk space against the configured reserve. Per-camera inference stage timings are logged at the performance-summary interval. The rotating `bipod.log` is also read by `bipod-server.py`.

## Web interface

`bipod-server.py` is a separate process. It reads the repository's `config.yaml`, log file, configured event directory, and timelapse directory. It does not start or control the live recorder. See [`bipod-server.md`](./bipod-server.md) for routes and network-access notes.

## Forensic processing

The live recorder does not currently consume the `forensics:` settings used by the batch image/video tools. Live event videos and snapshots are not watermarked or signed by this configuration.
