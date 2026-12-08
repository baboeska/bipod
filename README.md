# BIPOD

**Artificial Intelligence Bulk Image & Video Processor with Object Detection**

Help humans spend less time watching footage and more time reviewing events.

BIPOD is a cross-platform computer vision toolkit for home security, homelabs, wildlife monitoring, rural properties, small businesses, research, and video forensics. It can process large image collections, analyze archived recordings, and monitor live camera streams while running entirely on local hardware.

Whether you're sorting thousands of wildlife photographs, searching months of CCTV footage for a vehicle, or monitoring remote cameras in real time, BIPOD is designed to transform unstructured media into searchable information.

---

## Why BIPOD?

Modern cameras generate enormous amounts of data, but very little of it is actually interesting.

Rather than forcing users to manually review hours of recordings or thousands of images, BIPOD focuses on identifying meaningful events and organizing them into searchable outputs.

Key principles include:

- Local-first operation
- No cloud dependency
- Hardware flexibility over vendor lock-in
- Event-based recording instead of continuous storage
- Efficient operation on edge devices
- Open and inspectable outputs
- Reliability for unattended deployments

---

## Example Use Cases

- Home security camera monitoring
- Rural property and farm monitoring
- Wildlife observation
- Vehicle arrival and departure tracking
- Workshop and shed monitoring
- Construction site surveillance
- Reviewing archived CCTV footage
- Bulk image cataloging
- Research and computer vision experimentation

---

## Included Applications

### 📷 bipod-image

Bulk image analysis and automatic object-based sorting.

Bipod Image scans photo collections, detects objects, and automatically sorts files according to configurable class priorities.

Features:

- Object detection
- Automatic image categorization
- Resize, tile, auto, and hybrid processing modes
- Dry-run previews
- Failure logging
- Large-scale batch processing

Typical uses:

- Time-lapse photography
- Security camera snapshots
- Trail and wildlife cameras
- MotionEye image archives
- Large photo libraries

---

### 🎬 bipod-video

Offline video event extraction and indexing.

Rather than sorting videos into folders, Bipod Video samples frames, tracks objects over time, generates searchable event records, and extracts representative snapshots.

Features:

- Object detection
- Object tracking
- Searchable event timelines
- CSV event databases
- Peak-confidence snapshots
- Corruption handling and failure logging

Typical uses:

- CCTV archives
- Frigate exports
- MotionEye recordings
- Dashcam footage
- Wildlife recordings
- NVR exports

---

### 📹 bipod-live

Multi-camera event recording and monitoring.

Bipod Live monitors live camera streams and records footage only when meaningful activity occurs.

Features:

- Multi-camera monitoring
- Event-based recording
- Object tracking
- SQLite indexing
- Pre-event recording buffers
- Automatic recovery
- Storage management
- Long-term unattended operation

Typical uses:

- Driveways
- Workshops
- Farms
- Entrances
- Wildlife observation
- Remote infrastructure monitoring

---

## Application Comparison

| Feature | bipod-image | bipod-video | bipod-live |
|----------|----------|----------|----------|
| Bulk image analysis | ✅ | ❌ | ❌ |
| Offline video analysis | ❌ | ✅ | ❌ |
| Live camera monitoring | ❌ | ❌ | ✅ |
| Object detection | ✅ | ✅ | ✅ |
| Object tracking | ❌ | ✅ | ✅ |
| CSV outputs | ✅ | ✅ | ✅ |
| SQLite indexing | ❌ | ✅ | ✅ |
| Event recording | ❌ | ✅ | ✅ |
| Snapshot generation | ✅ | ✅ | ✅ |

---

## Supported Backends

BIPOD uses a common backend abstraction layer that allows the same workflows to operate across multiple hardware platforms.

| Backend | Typical Hardware |
|----------|----------|
| TensorRT | NVIDIA RTX GPUs |
| OpenVINO | Intel CPUs, Intel iGPUs, AMD CPUs |
| RKNN | RK3588, RK3588S, RK3568 |
| Auto | Automatically selects the appropriate backend when possible |

Supported detection stacks include:

- RF-DETR + TensorRT
- YOLO + OpenVINO
- YOLO + RKNN

This allows BIPOD to run on everything from Intel integrated graphics and laptops through to NVIDIA RTX systems and Rockchip edge devices.

---

## Hardware Support

| Platform | Status |
|-----------|--------|
| Windows | ✅ Production Ready |
| Linux | ✅ Production Ready |
| NVIDIA RTX GPUs | ✅ Production Ready |
| Intel CPUs | ✅ Production Ready |
| AMD CPUs | ✅ Production Ready |
| Intel Integrated GPUs | ✅ Production Ready |
| RK3588 / RK3588S | ✅ Production Ready |
| RK3568 | ✅ Supported |
| Raspberry Pi 4 | 🚧 Testing |
| Raspberry Pi 5 | 🚧 Testing |

---

## Reliability Features

BIPOD is designed for practical unattended operation.

Key reliability features include:

- Automatic camera reconnection
- Event-based recording
- Crash recovery
- Failure logging
- Recovery of interrupted recordings
- Health monitoring
- Disk quota management
- Storage retention policies
- Watchdog support
- Process isolation for live monitoring workloads

---

## Typical Outputs

Depending on the application, BIPOD can generate:

- Searchable CSV event databases
- Video summary reports
- Object snapshots
- SQLite indexes
- Object tracking logs
- Categorized image collections
- Event video recordings

The outputs are designed to remain open, portable, and easy to inspect with standard tools.

---

## Project Goals

BIPOD aims to provide:

- Practical computer vision
- Cross-platform deployment
- Hardware flexibility
- Reliable unattended operation
- Searchable event archives
- Efficient edge-AI processing

without requiring internet connectivity, cloud services, subscriptions, or vendor lock-in.

---

## License & Acknowledgements

BIPOD includes and interacts with software, models, and components released under a variety of licenses.

Users are responsible for reviewing the licensing requirements of individual models, dependencies, and third-party components prior to commercial deployment.

See the repository LICENSE files and third-party licensing notices for details.

### Acknowledgements

BIPOD is built with or inspired by:

- Roboflow RF-DETR
- Ultralytics
- OpenVINO
- NVIDIA TensorRT
- Rockchip RKNN
- ByteTrack
- OpenCV
- FFmpeg / PyAV

Many thanks also to the open-source community and the developers, testers, and contributors who help make projects like this possible.

---

## Disclaimer

This software is provided as-is without warranty.

Users are responsible for complying with all applicable local laws, regulations, surveillance legislation, privacy requirements, and consent obligations in their jurisdiction.

Use responsibly, and do good things.
