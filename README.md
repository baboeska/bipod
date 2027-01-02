<img width="1280" height="640" alt="bipodlogo" src="https://github.com/user-attachments/assets/adcb85eb-5030-4e69-86b9-4b8b57b7b623" />

# BIPOD

**Local computer-vision tools for image collections, recorded video, and live cameras**

BIPOD turns visual media into material that is quicker to review: sorted image folders, timestamped video detections, and event clips from live cameras. Processing runs locally using a configured model and inference backend; these tools do not require a BIPOD cloud service.

The repository includes three media-processing programs and a small web interface.

---

# What Can BIPOD Do?


## Live Camera Recording

`bipod-live.py` supervises camera-capture and inference workers, tracks detections, and records clips when configured classes trigger an event. Clips include configurable pre- and post-event footage. Cameras can also capture audio for muxing into event videos, save event snapshots, and produce periodic timelapse images.

Typical uses:

- Home security
- Farms and rural properties
- Workshops and sheds
- Wildlife observation
- Remote infrastructure monitoring

---

# Capabilities

- Hardware-accelerated inference (TensorRT, OpenVINO, RKNN, Vulkan)
- ByteTrack object tracking
- Image sorting into object-category folders
- Offline video analysis with per-object event rows and representative snapshots
- Live event recording with tracking, SQLite indexing, and optional per-camera audio
- Camera reconnection and recovery paths for interrupted work
- Local logs and configurable storage cleanup
- Optional Meshtastic and MeshCore notifications for newly tracked objects


---

## Offline Video Analysis

`bipod-video.py` scans existing video files, samples frames, tracks detections within each video, and exports searchable CSV reports and snapshots. It analyzes the source; it is not a continuous recorder and does not create a new event video for each detection.

Instead of watching hours of footage, search for:

```text
Person
Car
Dog
Truck
Bird
```

and jump directly to the relevant timestamp.

Typical output includes `events.csv` (tracked-object events), `video_summary.csv` (one summary per source video), `snapshots/`, and `failures.csv`.
Example columns (the CSV contains additional metadata columns):

```csv
video_file,video_primary_class,class_name,start_time_sec,end_time_sec,duration_sec,peak_confidence,track_id
cam_front.mp4,person,person,145.2,167.8,22.6,0.89,4
```

Typical uses:

- CCTV review
- Frigate archives
- MotionEye recordings
- Dashcams
- Wildlife monitoring

---

## Image Sorting

`bipod-image.py` scans a directory of still images and routes each image into category folders based on configured detections. It supports combined categories, copying an image into each matching category, or selecting one category. `--dry-run` previews routing without writing sorted files.

<img width="1353" height="441" alt="picturefolders" src="https://github.com/user-attachments/assets/d5f55e6e-7f0b-47b3-b317-0a962548b844" />


Example:

```text
Pictures_Sorted/
├── person/
├── dog/
├── cat/
├── bird/
├── car/
└── truck/
```

Typical uses:

- Wildlife photography
- Security snapshots
- Trail cameras
- Time-lapse image collections
- MotionEye image archives

---

# Applications

| Application | Purpose |
|------------|---------|
| **bipod-image.py** | Image analysis and automatic sorting |
| **bipod-video.py** | Offline video event extraction |
| **bipod-live.py** | Real-time multi-camera monitoring |
| **bipod-server.py** | Web pages for cameras, configuration, logs, and saved media |
| **modules/** | Shared backend, config, capture, inference, recording, storage, and forensic modules |

---

## Web Interface

Run `bipod-server.py` in a separate terminal, normally alongside the live recorder, then open `http://localhost:6195/`. The interface includes camera pages, a config view, a log tail, and a browser for event and timelapse media. It has no authentication and listens on all interfaces by default, so keep it on a trusted network. See [the server guide](./docs/bipod-server.md) for details. Note that this may cost 1 stream per camera as the web-page goes direct to the camera streams.

# How the Tools Differ

```text
Still images   -> detect -> sort into folders
Recorded video -> sample -> detect/track -> CSV events and snapshots
Live cameras   -> capture -> detect/track -> event clips and archive
```

Image sorting routes each image independently. The offline-video and live-camera tools also track detections over time.

---

# Inference Backends

| Backend | Typical model / hardware |
|----------|---------------------------|
| RTX | TensorRT engines on supported NVIDIA GPUs |
| OpenVINO (`ov`) | OpenVINO models on supported CPU, GPU, or NPU devices |
| RKNN | RKNN models on supported Rockchip NPU devices |
| Vulkan (`vulkan`) | NCNN models on Vulkan-capable GPUs |
| DirectML | ONNX/YOLO models on supported Windows/DirectML GPUs; untested, currently requires modifying source code before use |
| VIPLite | NBG (.nb) models on Allwinner A733 / VIP9000 NPU; untested, currently requires modifying source code before use |

Model format, runtime packages, drivers, and device must match. Automatic backend selection does not make an unsupported model or device compatible.

---

# Installation

## Requirements

- **Software:** Python 3.9+
- **RAM:** 4 GB+ recommended (8 GB+ on Windows; real-world usage is typically ~1–2 GB+)
- **Storage:** SSD recommended (10 GB+ free space recommended prior to install)
- **Time:** RTC with a working battery and recent NTP sync recommended (not required)
- **Compute:** Supported backend hardware (GPU, CPU, iGPU, NPU, or Vulkan-capable GPU)

---

## Quick Start

Use the installer appropriate for the operating system and backend. Backend runtimes have different package and driver requirements, so avoid combining every backend's dependencies in one environment.

Windows Command Prompt:
```cmd
autoinstall_bipod.bat
```
(Or use a backend-specific installer: `install-bipod-ov.bat`, `install-bipod-rtx.bat`, or `install-bipod-vulkan.bat`.)

Linux:
```bash
bash install_bipod.sh
```

Activate the virtual environment created by your installer before running the examples below.

---

## Verify Installation

```bash
python --version
```

Recommended:

```text
Python 3.12
```

Run the unit test suite:

```bash
python -m unittest discover -s tests -v
```

---

# Usage Examples

## Image Processing

Preview sorting without copying files:

```bash
python bipod-image.py \
    -i ~/Pictures \
    -o ~/Pictures_Sorted \
    --dry-run
```

Process images:

```bash
python bipod-image.py \
    -i ~/Pictures \
    -o ~/Pictures_Sorted
```

---

## Video Processing

```bash
python bipod-video.py \
    -i ~/Videos \
    -o ~/Video_Events
```

Faster scan:

```bash
python bipod-video.py \
    -i ~/Videos \
    -o ~/Video_Events \
    --sample-sec 5
```

---

## Live Monitoring

Edit [`config.yaml`](./config.yaml) to select a model, define cameras, and configure recording.

```bash
python bipod-live.py --config config.yaml
```

The live program also accepts `--log-level` and `--help`. Run the web interface separately; see [Web Interface](#web-interface).

Live files are written below `recording.output_dir` (currently `./events` in the checked-in config). Event videos use the configured label/date/camera folder order. Captured audio is temporarily stored for muxing into the MP4 and deleted afterward; it is not retained separately if muxing fails. The archive index, track CSV, log, event snapshots, and timelapse images are separate outputs. Optional rclone uploads can send new event videos and selected snapshots to a configured remote.

---

For image sorting, choose how images containing multiple classes are routed with the configured sorting mode or `--multi-mode` (a configured value takes precedence). Live and offline-video behavior is controlled by their detection, class-filter, and tracking settings; a single class-priority list does not apply to every tool.

---

# Performance Notes

## Processing Modes
<img width="1536" height="1024" alt="tilingvsresize" src="https://github.com/user-attachments/assets/cd83cfe7-827e-46ac-a7c4-7115ce2667f2" />

```text
resize  → Fastest
auto    → Recommended
tile    → Highest accuracy
```

Tile mode improves detection of small or distant objects but requires additional processing time.

---

Actual throughput depends on:

- Resolution
- Model
- Sampling interval
- Backend
- Storage speed

---

# Known Pitfalls

### WSL2 Storage Performance

Store media on:

```text
/home/user/
```

rather than:

```text
/mnt/c/
```

for best performance.

---

### TensorRT Engines

TensorRT engine files are typically specific to:

- GPU model
- TensorRT version

Rebuilding may be required when hardware changes.

---

### OpenCV

On headless Linux systems use:

```bash
opencv-python-headless
```

instead of:

```bash
opencv-python
```

---

### Failure Logs

If processing continues but files appear missing:

```text
failures.csv
```

is the first place to check.

---

# Project Goals

BIPOD is designed around a few simple principles:

- Hardware flexibility
- Local-first processing
- Practical computer vision
- Searchable outputs
- Reliable unattended operation
- No cloud dependency
- Open formats and inspectable data

---

# Guides

- [Getting started](./TUTORIAL.md)
- [Configuration guide](./CONFIGURATION.md)
- [Live runtime reference](./docs/bipod-live-configuration-reference.md)
- [Per-camera settings](./docs/cameras.md)
- [Image sorter guide](./docs/bipod-image-reademe.md)
- [Offline video guide](./docs/bipod-video-readme.md)
- [Web server guide](./docs/bipod-server.md)
- [BIPOD concepts](./docs/useful.md)
- [Licensing notes](./docs/LICENSE.md)

---

# Acknowledgements

Many thanks to:

- Roboflow RF-DETR
- Ultralytics
- NVIDIA TensorRT
- OpenVINO
- Rockchip RKNN
- ByteTrack
- OpenCV
- FFmpeg / PyAV

and the developers, researchers, testers, AI helpers, and open-source contributors who make projects like this possible.

---

# Disclaimer

This software is provided as-is without warranty.

Users are responsible for complying with all applicable laws, privacy requirements, surveillance legislation, and consent requirements in their jurisdiction.
