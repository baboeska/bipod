# BIPOD

**AI-Powered Computer Vision Tools for Images, Video, and Live Cameras**

> **Help humans spend less time watching footage and more time reviewing events.**


# "This helps you find events in images, live video, camera recordings, as they happened without manually reviewing everything."


BIPOD is a collection of practical computer vision tools designed to turn large photo libraries, video archives, and live camera streams into searchable events.

Whether you're sorting thousands of wildlife photos, searching CCTV footage for a vehicle, or monitoring cameras in real time, BIPOD helps transform unstructured visual data into useful information.

BIPOD supports multiple hardware platforms including:

- NVIDIA GPUs (TensorRT)
- Intel CPUs and iGPUs (OpenVINO)
- AMD CPUs (OpenVINO)
- Rockchip NPUs (RKNN)
- Raspberry Pi (work in progress)

---

# What Can BIPOD Do?

## 📷 Image Sorting

Scan large image collections and automatically sort photos into folders based on detected objects.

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

## 🎬 Video Event Extraction

Process video archives and generate searchable event databases.

Instead of watching hours of footage, search for:

```text
Person
Car
Dog
Truck
Bird
```

and jump directly to the relevant timestamp.

Outputs include:

```text
events.csv
video_summary.csv
snapshots/
failures.csv
```

Example:

```csv
video_file,class_name,start_time_sec,end_time_sec,peak_confidence
cam_front.mp4,person,145.2,167.8,0.89
```

Typical uses:

- CCTV review
- Frigate archives
- MotionEye recordings
- Dashcams
- Wildlife monitoring

---

## 📹 Live Camera Monitoring

Monitor multiple cameras in real time and record only meaningful activity.

Instead of continuously recording empty footage, BIPOD records events and maintains searchable records.

Typical uses:

- Home security
- Farms and rural properties
- Workshops and sheds
- Wildlife observation
- Remote infrastructure monitoring

---

# Key Features

- Hardware-accelerated inference (TensorRT, OpenVINO, RKNN)
- ByteTrack object tracking
- Automatic image sorting
- Searchable event databases
- Snapshot extraction
- SQLite indexing
- Event-based recording
- Corruption handling and fault tolerance
- Automatic camera reconnects
- Recovery of interrupted recordings
- Local-first operation
- No cloud dependency
- Meshtastic support for remote notifications (Experimental)

---

# Supported Backends

| Backend | Hardware | Typical Use |
|----------|----------|------------|
| TensorRT | NVIDIA GPUs | Maximum performance |
| OpenVINO | Intel CPUs, Intel iGPU, AMD CPUs | General-purpose systems |
| RKNN | RK3588, RK3588S, RK3568 | Edge AI devices |

---

# Applications

| Application | Purpose |
|------------|---------|
| **bipod-image.py** | Image analysis and automatic sorting |
| **bipod-video.py** | Offline video event extraction |
| **bipod-live.py** | Real-time multi-camera monitoring |

---

# How BIPOD Works

```text
Cameras / Images / Videos
            │
            ▼
     Object Detection
            │
            ▼
      Object Tracking
            │
            ▼
       Event Analysis
            │
            ▼
 Searchable Outputs
```

Outputs may include:

- Sorted image folders
- Event databases
- Snapshots
- SQLite archives
- Event recordings
- Tracking logs

---

# Hardware Support

| Platform | Status |
|-----------|--------|
| Windows | ✅ Production Ready |
| Linux | ✅ Production Ready |
| WSL2 | ✅ Production Ready |
| NVIDIA RTX | ✅ Production Ready |
| Intel CPU | ✅ Production Ready |
| AMD CPU | ✅ Production Ready |
| Intel iGPU | ✅ Production Ready |
| RK3588 / RK3588S | ✅ Production Ready |
| RK3568 | ✅ Supported |
| Raspberry Pi 4 | 🚧 Testing |
| Raspberry Pi 5 | 🚧 Testing |

---

# Installation

## Requirements

- Python 3.10+
- 8GB RAM recommended
- SSD storage recommended
- Supported backend hardware (GPU, CPU, iGPU, or NPU)

---

## Quick Start

```bash
./install-bipod.sh
source bipod-env/bin/activate
```

---

## Verify Installation

```bash
python --version
```

Recommended:

```text
Python 3.12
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

```bash
python bipod-live.py \
    -c bipod-live-config.yaml
```

Useful options:

```text
--check-config
--self-test
--version
```

---

# Detection Priority

Objects are classified by the highest-priority object detected.

Current priority order:

1. Person
2. Dog
3. Cat
4. Bird
5. Horse
6. Sheep
7. Cow
8. Motorcycle
9. Bicycle
10. Car
11. Truck
12. Bus
13. Train
14. Boat

Example:

```text
Dog + Car
```

will be classified as:

```text
Dog
```

---

# Performance Notes

## Processing Modes

```text
resize  → Fastest
auto    → Recommended
tile    → Highest accuracy
```

Tile mode improves detection of small or distant objects but requires additional processing time.

---

## Typical Backend Performance

| Backend | Hardware | Approximate Performance |
|----------|----------|-------------------------|
| TensorRT | RTX 4060 Laptop GPU | 60-80 images/sec |
| OpenVINO | Intel Iris Xe | 30-40 FPS |
| RKNN | RK3588 | 6-15 FPS |

Actual performance depends on:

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

# License

Apache 2.0

Do good things, share and share alike.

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
