BIPOD

AI-Powered Computer Vision Tools for Image, Video, and Live Camera Processing

License: Apache 2.0
Python 3.10+
ByteTrack
🌟 What is BIPOD?

BIPOD is a collection of practical computer vision utilities designed to help you turn hours of footage and thousands of photos into searchable, sorted events. Built with RF-DETR, YOLO, and ByteTrack, BIPOD runs on various hardware platforms including NVIDIA GPUs, Intel CPUs, and Rockchip NPUs.
🎯 The Goal

    Help humans spend less time watching footage and more time reviewing events.

Whether you're sorting thousands of wildlife photos, searching security footage for a vehicle, or monitoring multiple cameras in real time, BIPOD aims to transform unstructured visual data into actionable information.
🚀 What Can BIPOD Do?
📷 Image Sorting

Batch process thousands of photos and automatically organize them into folders based on detected objects like people, animals, vehicles, and more.
🎬 Video Event Extraction

Scan video archives and generate searchable event logs. Instead of watching ten hours of footage, search for "Person", "Car", "Dog", or "Truck" and jump straight to relevant timestamps.
📹 Live Camera Monitoring

Monitor multiple cameras in real-time and record only when meaningful activity occurs. Perfect for home security, farm monitoring, or wildlife observation.
💡 Key Features

    Hardware-Accelerated Inference - NVIDIA TensorRT, OpenVINO, and RKNN support
    ByteTrack Object Tracking - Persistent object IDs across frames
    Priority-Based Classification - Person > Dog > Cat > Bird > Vehicle > etc.
    CSV Event Databases - Searchable event logs for quick analysis
    Snapshot Extraction - Automatic cropped images at peak detection confidence
    Fault-Tolerant Processing - Handles corrupted files without stopping
    SQLite Indexing - Fast database lookups for live monitoring
    Automatic Recovery - Handles camera disconnects and interrupted recordings

🖼️ Visual Examples
Image Sorting
text

Before: ~/Pictures/ (5000+ unorganized photos)
After: ~/Pictures_Sorted/
├── person/
├── dog/
├── cat/
├── bird/
├── car/
└── truck/

Video Event Log
text

events.csv:
video_file,video_primary_class,class_name,start_time_sec,end_time_sec,duration_sec,peak_confidence,track_id,snapshot_file
cam_front.mp4,person,person,145.2,167.8,22.6,0.89,track12,cam_front_track12_person.jpg

Live Monitoring
text

┌─────────────────────────────────────────────────────────┐
│  📹 Camera 1 (Driveway)  📹 Camera 2 (Workshop)          │
│  Status: 🟢 Active       Status: 🟢 Active               │
│  Objects: 2 tracks      Objects: 0 tracks                │
│  Last Event: 5 min ago  Last Event: 30 min ago          │
└─────────────────────────────────────────────────────────┘

🏗️ Architecture Overview
text

┌─────────────────┐
│   Camera Input  │  ← RTSP, MJPEG, OpenCV, USB
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Camera Workers │  ← Stream handling, frozen-frame detection
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Inference      │  ← Shared model, tiling, NMS
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  ByteTrack      │  ← Persistent object tracking
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Event Logic    │  ← Detection, recording decisions
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  SQLite Archive │  ← Event indexing, track logging
└─────────────────┘

📊 Supported Hardware & Performance
Backend 	Hardware 	Speed 	Best For
TensorRT 	NVIDIA RTX/GPU 	60-80 img/s 	High-performance
OpenVINO 	Intel iGPU/CPU 	30-40 FPS 	CPU efficiency
RKNN 	Rockchip NPU 	6-15 img/s 	Edge devices
📁 Project Structure
text

bipod/
├── bipod-image.py      # Image processing
├── bipod-video.py      # Video event extraction
├── bipod-live.py       # Live camera monitoring
├── bipod-image-recovery.py  # Video recovery (Linux)
├── install-bipod.sh    # Automated installer
├── bipod-live-config.yaml  # Live monitoring config
└── LICENSE             # Apache 2.0

🔗 Quick Links

    GitHub Repository
    Installation Guide
    Model Documentation
    Troubleshooting

📚 Table of Contents

    What is BIPOD?
    What Can BIPOD Do?
    Key Features
    Supported Hardware
    Installation
    Usage Examples
    Model Information
    Detection Priority
    Performance Tuning
    Troubleshooting
    License

Installation
Requirements

    Python 3.10+
    GPU with hardware acceleration support (or CPU/iGPU)
    WSL2 (Ubuntu/Debian) or native Linux
    8GB RAM recommended

Quick Start
bash

# Automated installation
./install-bipod.sh
source bipod-env/bin/activate

Manual Setup
Linux / Ubuntu / WSL2
bash

# 1. Install OS dependencies
sudo apt update && sudo apt upgrade -y
sudo apt install -y python3-pycuda python3-venv ffmpeg libgl1 chrony

# 2. Create virtual environment
cd ~
python3 -m venv bipod-env
source bipod-env/bin/activate

# 3. Install Python packages
pip install --upgrade pip
pip install tqdm opencv-python-headless av supervision PyYAML psutil

# 4. Pin PyTorch to compatible version
pip uninstall -y torch torchvision
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121

# 5. Verify installation
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"

# 6. Build inference engine
cd ~
python - <<'EOF'
from rfdetr import RFDETRLarge
model = RFDETRLarge()
engine_path = model.export(format="trt", output_dir="bipod_model")
print("Engine:", engine_path)
EOF

Windows
powershell

# Using PowerShell
python -m venv bipod-env
.\bipod-env\Scripts\activate

# Using Command Prompt (cmd)
python -m venv bipod-env
bipod-env\Scripts\activate.bat

Then continue with packages:
powershell

pip install --upgrade pip
pip install tqdm opencv-python-headless av supervision PyYAML psutil
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121

🎬 Usage Examples
Image Processing
bash

# Preview routing decisions (no files copied)
python bipod-image.py -i ~/Pictures -o ~/Pictures_Sorted --mode both --dry-run

# Sort images with TensorRT
python bipod-image.py -i ~/Pictures -o ~/Pictures_Sorted \
    -m ~/bipod_model/rfdetr-large_fp16.trt --mode both

# Sort images with OpenVINO
python bipod-image.py -i ~/Pictures -o ~/Pictures_Sorted \
    -m ./yolo26s_openvino_model --mode both

# Sort images with RKNN
python bipod-image.py -i ~/Pictures -o ~/Pictures_Sorted \
    -m ./yolo11s.rknn --mode both

Video Processing
bash

# Standard video event extraction
python bipod-video.py -i ~/Videos -o ~/Video_Events \
    -m ~/bipod_model/rfdetr-large_fp16.trt

# Faster scan (sample every 5 seconds)
python bipod-video.py -i ~/Videos -o ~/Video_Events \
    --sample-sec 5

# Recover interrupted clips (Linux/WSL2)
python bipod-video-recovery.py -i ~/Videos -o ~/Video_Events \
    --sample-sec 0.5

Live Camera Monitoring
bash

# Start live multi-camera monitoring
python bipod-live.py -c bipod-live-config.yaml

Useful flags:

    --check-config: Validate configuration
    --self-test: Run reliability tests
    --version: Print version info

🧠 Models
RF-DETR (TensorRT)
Model 	Size 	Speed 	Accuracy 	Use Case
RF-DETR Large 	~800MB 	60-80 img/s 	Highest 	Production
RF-DETR Medium 	~400MB 	150-200 img/s 	Good 	Faster
RF-DETR Small 	~200MB 	300-400 img/s 	Basic 	Real-time
YOLO26s (OpenVINO)
Model 	Size 	Speed 	Accuracy 	Use Case
YOLO26s 	~20MB 	30-40 FPS 	Good 	General
YOLO26m 	~50MB 	10-20 FPS 	Better 	High accuracy
YOLO26n 	~10MB 	50-70 FPS 	Basic 	Fast
YOLO11 (RKNN)
Model 	Size 	Speed 	Accuracy 	Use Case
YOLO11s.rknn 	~15MB 	6-15 FPS 	Good 	Balanced
YOLO11n.rknn 	~8MB 	10-20 FPS 	Basic 	Fast
YOLO11m.rknn 	~30MB 	3-5 FPS 	Better 	High accuracy
Model Activation
TensorRT (NVIDIA)
bash

python - <<'EOF'
from rfdetr import RFDETRLarge
model = RFDETRLarge()
engine_path = model.export(format="trt", output_dir="bipod_model")
print("Engine:", engine_path)
EOF

OpenVINO (Intel/AMD)
bash

python - <<'EOF'
from ultralytics import YOLO
model = YOLO("yolo26s.pt")
model.export(format="openvino", imgsz=640, nms=False)
EOF

RKNN (Rockchip)
bash

# Requires rknn-toolkit-lite2
python - <<'EOF'
import rknn_api
from rknn.api import RKNN
rknn = RKNN()
rknn.build_network(target_platform="rknn", network_file="yolo11s.onnx")
rknn.export_rknn("yolo11s.rknn")
EOF

🎯 Detection Priority Order

Objects are classified by highest-priority detection:

    Person
    Dog
    Cat
    Bird
    Horse
    Sheep
    Cow
    Motorcycle
    Bicycle
    Car
    Truck
    Bus
    Train
    Boat

Example: A video with both "Dog" and "Car" will be classified as "Dog".
⚡ Performance Tuning
Tiling Mode

For high-resolution stills (1080p/4K), tile mode improves small/distant object detection by ~1.45× at ~4× processing time.
bash

--mode resize (fastest, default)
--mode tile (max accuracy)
--mode auto (adaptive)

Video Processing

    Sample interval: Default 2.0 seconds (increase for speed, decrease for precision)
    Maximum frame edge: 1920px recommended for 4K footage
    Processing modes: resize (fastest), tile (max accuracy), auto (adaptive)

⚠️ Known Pitfalls & Troubleshooting

    WSL2 Storage Location: Keep media on native Linux filesystem, not /mnt/c/ (throughput drops 10-16×)
    GPU-Specific Engines: Rebuild inference engines on the exact machine and version
    Version Pinning: Keep torch==2.5.1+cu121 to prevent conflicts
    Headless Linux: Use opencv-python-headless rather than opencv-python
    File Failures: Check failures.csv, test in VLC, verify drivers

📄 License & Acknowledgements

Apache 2.0 — Do good things, share and share alike. Provided without warranty; work in progress.

Many thanks to Roboflow, NVIDIA, ByteTrack, Ultralytics, OpenVINO, Rockchip, DeepSeek, Copilot, ChatGPT, Gemini, and Google Search AI.
⚖️ Disclaimer

This software is provided as-is without warranty. Users are responsible for complying with all local laws, regulations, privacy requirements and surveillance legislation applicable in their jurisdiction.
