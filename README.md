# AI BIPOD

**Artificial Intelligence Bulk Image & Video Processor with Object Detection**

AI BIPOD is a cross-platform computer vision suite using object detection and ByteTrack to convert photos, archived videos, and live feeds into searchable events across NVIDIA GPUs, Rockchip NPUs, Intel/AMD CPUs, and Raspberry Pi hardware.

---

## Included Applications

* **`bipod-image`**: Bulk image analyzer that scans photo libraries, detects objects, and sorts files based on priority classes with features like tile/resize modes and dry-run previews.
* **`bipod-video`**: Offline video extractor that samples archived footage, tracks objects over time, and generates CSV timelines with cropped peak-confidence snapshots.
* **`bipod-live`**: Real-time multi-camera recorder monitoring RTSP, USB/OpenCV, or HTTP MJPEG streams, saving clips upon activity detection with ring buffers and SQLite WAL indexing.

---

## Hardware Editions (Repositories)

| Edition / Repository | Target Hardware | Detection Stack | Included Tools | Status |
| :--- | :--- | :--- | :--- | :--- |
| **[bipod-rtx](https://github.com/baboeska/bipod-rtx)** | **NVIDIA GPUs** (CUDA 12.x / RTX) | RF-DETR Large + TensorRT | Image, video, and live tools | Active |
| **[bipod-ov](https://github.com/baboeska/bipod-ov)** | **Intel & AMD CPUs** (AVX2) / **iGPUs** | YOLO26s + OpenVINO | Image, video, and live tools | Active |
| **[bipod-rknn](https://github.com/baboeska/bipod-rknn)** | **Rockchip NPUs** (RK3588, RK3588S, RK3568) | YOLO11 / YOLO26 + RKNN | Image, video, and live tools | Active |
| **bipod-pi** | **Raspberry Pi 4 / 5** | YOLO26n + OpenVINO | *Code written — testing pending* | *Coming Soon* |

---

## License & Acknowledgements

* **Licenses:** Mixed licenses (**Apache 2.0**, **AGPL 3.0**, and **RKNN-Toolkit License**). See `LICENSE*` files in each repository.
* **Acknowledgements:** Built with or inspired by Ultralytics, Roboflow, NVIDIA TensorRT, OpenVINO, Rockchip, ByteTrack, OpenCV, FFmpeg/PyAV, and AI assistants.

## Disclaimer

Provided as-is. Users are responsible for complying with local surveillance, privacy, and legal regulations.
