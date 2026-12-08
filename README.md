<img width="1280" height="640" alt="bipodlogo" src="https://github.com/user-attachments/assets/67b74535-6da5-45ed-8173-96d62dd8f9fb" />


# BIPOD

**Bulk Image & Video Processor with Object Detection**

Help humans spend less time watching footage and more time reviewing events.

Bipod is built to work well on any computer that can competently run Windows 11, and less. And with any camera you can connect to a PC.

BIPOD is a cross-platform computer vision toolkit for home security, homelabs, wildlife monitoring, rural properties, small businesses, research, and video forensics. 

It can monitor live streams, analyze bulk video folders and take snapshots, and sort large image collections,while running entirely on local hardware.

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
- <img width="1353" height="441" alt="picturefolders" src="https://github.com/user-attachments/assets/c4cb8807-8489-4719-a03f-b4d90487bf2b" />
- Resize, tile, auto, and hybrid processing modes
- Dry-run previews
- Failure logging
- Large-scale batch processing

Typical uses:

- Time-lapse photography
- Security camera snapshots
- Trail and wildlife cameras
- 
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
- <img width="1343" height="153" alt="logs" src="https://github.com/user-attachments/assets/da059860-01d3-4733-a24b-34e771791ffd" />

- Corruption handling and failure logging
- Peak-confidence snapshots
- <img width="160" height="161" alt="cam_40_20261206_143645_31d850fe4938_8f81bc4e3b_track5_person" src="https://github.com/user-attachments/assets/4c85ccee-4ae6-424b-9303-11082ceac65d" /> <img width="96" height="198" alt="cam_40_20261206_143645_31d850fe4938_8f81bc4e3b_track-1_person" src="https://github.com/user-attachments/assets/18f8d32e-eb1c-46b9-b001-e9b31ab0e04f" /> <img width="42" height="43" alt="cam_30_20261207_071007_1ee62e9b5a9d_42a0b4b1de_track-1_bird" src="https://github.com/user-attachments/assets/366d6e0c-7064-4a63-97bb-301e81542903" /><img width="68" height="75" alt="recordings_2026-11_30_REC__20261130_044530_9623e26949_track0_cat" src="https://github.com/user-attachments/assets/eddc6ea4-99b5-4b48-a028-667d5b6b3349" /><img width="205" height="425" alt="cam_50_20261206_150756_7b7796646d25_9947bb4e23_track5_person" src="https://github.com/user-attachments/assets/e39610e2-ea44-41a7-8bce-7bf6d9175e7d" />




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
- <img width="1380" height="550" alt="cameravideos" src="https://github.com/user-attachments/assets/51bbbbf8-d647-4f57-b362-c3c57aac5f6d" />

- Object tracking
- SQLite indexing
- <img width="1451" height="370" alt="camerasql" src="https://github.com/user-attachments/assets/9f5ba059-9365-42a1-a4f1-0d2171404ef9" />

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
