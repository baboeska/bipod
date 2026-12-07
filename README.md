<img width="832" height="448" alt="bipodlogo" src="https://github.com/user-attachments/assets/70a2ecef-937e-4ef8-8e59-1202ae7df0f5" />

# BIPOD

**Artificial Intelligence Bulk Image & Video Processor with Object Detection**

Turn images, recorded video, and live camera streams into searchable security events.

BIPOD is a cross-platform computer vision ecosystem for home security, homelabs, wildlife monitoring, and video forensics. Using modern object detection, object tracking, and event-based recording, BIPOD can process large image collections, analyze archived footage, or monitor live camera feeds across NVIDIA, Intel, AMD, Rockchip, and Raspberry Pi hardware.

---

## Example Use Cases

- Home security camera monitoring
- Vehicle arrival and departure tracking
- Wildlife observation
- Farm and rural property monitoring
- Construction site surveillance
- Evidence review of archived CCTV footage
- Bulk image cataloging
- Research and computer vision experimentation

---

## Getting Started

Choose the implementation that matches your hardware:

- NVIDIA GPU → bipod-rtx www.github.com/baboeska/bipod-rtx
- Intel / AMD CPU → bipod-ov www.github.com/baboeska/bipod-ov
- Rockchip NPU → bipod-rknn www.github.com/baboeska/bipod-rknn
- Raspberry Pi → bipod-pi

Each repository contains platform-specific installation instructions.

---

## Included Applications

* **`bipod-image`**: Bulk image analyzer that scans photo libraries, detects objects, and sorts files based on priority classes with features like tile/resize modes and dry-run previews.
* **`bipod-video`**: Offline video extractor that samples archived footage, tracks objects over time, and generates CSV timelines with cropped peak-confidence snapshots.
* **`bipod-live`**: Real-time multi-camera recorder monitoring RTSP, USB/OpenCV, or HTTP MJPEG streams, saving clips upon activity detection with ring buffers and SQLite WAL indexing.

---

## Application Comparison

| Feature | bipod-image | bipod-video | bipod-live |
|----------|----------|----------|----------|
| Bulk image analysis | ✅ | ❌ | ❌ |
| Offline video analysis | ❌ | ✅ | ❌ |
| Live camera monitoring | ❌ | ❌ | ✅ |
| Object detection | ✅ | ✅ | ✅ |
| Object tracking | ❌ | ✅ | ✅ |
| SQLite indexing | ❌ | ✅ | ✅ |
| Event recording | ❌ | ✅ | ✅ |
| Snapshot generation | ❌ | ✅ | ✅ |

---

## Hardware Editions (Repositories)

| Edition / Repository | Target Hardware | Detection Stack | Included Tools | Status |
| :--- | :--- | :--- | :--- | :--- |
| **[bipod-rtx](https://github.com/baboeska/bipod-rtx)** | **NVIDIA GPUs** (CUDA 12.x / RTX) | RF-DETR Large + TensorRT | Image, video, and live tools | Active |
| **[bipod-ov](https://github.com/baboeska/bipod-ov)** | **Intel & AMD CPUs** (AVX2) / **iGPUs** | YOLO26s + OpenVINO | Image, video, and live tools | Active |
| **[bipod-rknn](https://github.com/baboeska/bipod-rknn)** | **Rockchip NPUs** (RK3588, RK3588S, RK3568) | YOLO11 / YOLO26 + RKNN | Image, video, and live tools | Active |
| **bipod-pi** | **Raspberry Pi 4 / 5** | YOLO26n + OpenVINO | *Code written — testing pending* | *Coming Soon* |

---

## Design Goals

BIPOD was designed around a few principles:

- Hardware flexibility over vendor lock-in
- Event-based recording instead of continuous storage
- Efficient operation on edge devices
- Open and inspectable outputs
- Local-first operation
- No cloud dependency

---

## Backend Architecture

Recent releases of Bipod Image and Bipod Video share a common backend abstraction layer.

Supported inference backends:

- **RTX** → RF-DETR Large + TensorRT
- **OpenVINO** → YOLO26s + OpenVINO
- **RKNN** → YOLO11 / YOLO26 + Rockchip NPU

This allows the same Bipod workflows to operate across NVIDIA GPUs, Intel/AMD systems, and Rockchip edge devices while producing a common detection format.

Bipod Live currently maintains platform-specific implementations, with future backend unification planned.


## Backend Status

| Application | RTX | OpenVINO | RKNN |
|------------|-----|----------|------|
| bipod-image | ✅ | ✅ | ✅ |
| bipod-video | ✅ | ✅ | ✅ |
| bipod-live | ✅ | ✅ | ✅ |
| Unified backend architecture | ✅ | ✅ | ✅ |
| Unified live implementation | 🚧 Planned | 🚧 Planned | 🚧 Planned |

---

## Hardware Support

| Platform | Status |
|-----------|--------|
| Windows | ✅ Production Ready |
| Linux | ✅ Production Ready |
| NVIDIA RTX | ✅ Production Ready |
| Intel CPU | ✅ Production Ready |
| AMD CPU | ✅ Production Ready |
| Intel iGPU | ✅ Production Ready |
| RK3588 / RK3588S | ✅ Production Ready |
| RK3568 | ✅ Supported | ✅ Production Ready |
| Raspberry Pi 4 | 🚧 Testing |
| Raspberry Pi 5 | 🚧 Testing |

---

License & Acknowledgements

BIPOD repositories may include components licensed under Apache 2.0, AGPL 3.0, RKNN Toolkit licensing terms, and other third-party licenses.

Users are responsible for reviewing licensing requirements of individual repositories, models, and dependencies before commercial deployment.

See LICENSE files within each repository for details.

* **Acknowledgements:** Built with or inspired by Ultralytics, Roboflow, NVIDIA TensorRT, OpenVINO, Rockchip, ByteTrack, OpenCV, FFmpeg/PyAV, and AI assistants.

## Disclaimer

Provided as-is. Users are responsible for complying with local surveillance, privacy, and legal regulations.
