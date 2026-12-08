# How to Make BIPOD Work for You

A practical guide to getting BIPOD installed, configured, and processing your first images, videos, or camera streams.

---

# Before You Begin

## Recommended System Requirements

- Python 3.10 or newer
- 8 GB RAM or more if you intend to do much else with your computer after installing bipod-live as an always-on service. 4 GB realistic minimum.
- SSD storage
- One of:
  - NVIDIA GPU (TensorRT)
  - Intel CPU or Intel iGPU (OpenVINO)
  - AMD CPU (OpenVINO)
  - Rockchip NPU (RKNN)

Supported platforms:

- Windows 10 / 11
- Ubuntu
- Debian
- WSL2
- Rockchip Linux

---

# Step 1: Create a Python Virtual Environment

Using a virtual environment prevents package conflicts and makes troubleshooting much easier.

## Linux / Ubuntu / Debian / WSL

```bash
python3 -m venv bipod-env
source bipod-env/bin/activate
```

---

## Windows PowerShell

```powershell
python -m venv bipod-env
.\bipod-env\Scripts\Activate.ps1
```

---

## Windows Command Prompt

```cmd
python -m venv bipod-env
bipod-env\Scripts\activate.bat
```

---

## Verify

```bash
python --version
```

Recommended:

```text
Python 3.12
```

You should also see:

```text
(bipod-env)
```

at the beginning of your terminal prompt.

---

# Step 2: Install Common Dependencies

Linux / WSL:

```bash
sudo apt update
sudo apt install -y python3-venv ffmpeg libgl1 chrony

pip install --upgrade pip
pip install tqdm opencv-python-headless av supervision PyYAML psutil
```

Windows:

```powershell
pip install --upgrade pip
pip install tqdm opencv-python-headless av supervision PyYAML psutil
```

---

# Step 3: Choose a Backend

BIPOD supports multiple hardware platforms.

| Backend | Hardware | Best For |
|----------|----------|----------|
| TensorRT | NVIDIA GPUs | Maximum performance |
| OpenVINO | Intel CPUs, Intel iGPU, AMD CPUs | General-purpose systems |
| RKNN | RK3588, RK3588S, RK3568 | Low-power edge deployments |

---

# TensorRT Setup (NVIDIA)

## Install Required Packages

```bash
pip install "inference-models[trt10]"
pip install "rfdetr[tensorrt]"
```

## Recommended Torch Version

```bash
pip uninstall -y torch torchvision

pip install torch==2.5.1 torchvision==0.20.1 \
    --index-url https://download.pytorch.org/whl/cu121
```

## Verify Installation

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python -c "import tensorrt as trt; print('TensorRT OK')"
python -c "import pycuda.autoinit; print('pyCUDA OK')"
```

Expected:

```text
2.5.1+cu121 True
TensorRT OK
pyCUDA OK
```

## Build an RF-DETR Engine

```python {preview="false"}
from rfdetr import RFDETRLarge

model = RFDETRLarge()
engine_path = model.export(
    format="trt",
    output_dir="bipod_model"
)

print(engine_path)
```

---

# OpenVINO Setup (Intel / AMD)

## Install Packages

```bash
pip install ultralytics openvino supervision trackers av
```

Optional INT8 optimization:

```bash
pip install nncf
```

## Export a Model

```python {preview="false"}
from ultralytics import YOLO

model = YOLO("yolo26s.pt")

model.export(
    format="openvino",
    imgsz=640,
    nms=False
)
```

This creates:

```text
yolo26s_openvino_model/
```

Use the directory, not the XML file.

---

# RKNN Setup (Rockchip)

## Install Runtime

```bash
pip install rknn-toolkit-lite2
```

Ensure:

```text
librknnrt.so
```

is correctly installed and versions match your RKNN toolkit.

Verify:

```bash
ldconfig -p | grep rknnrt
```

Verify NPU detection:

```bash
dmesg | grep rknpu
```

---

# Step 4: Process Your First Images

Preview without copying files:

```bash
python bipod-image.py \
    -i ~/Pictures \
    -o ~/Pictures_Sorted \
    --dry-run
```

Process normally:

```bash
python bipod-image.py \
    -i ~/Pictures \
    -o ~/Pictures_Sorted
```

Typical output:

```text
Pictures_Sorted/
├── person/
├── dog/
├── cat/
├── bird/
├── car/
└── truck/
```

---

# Step 5: Process Your First Videos

```bash
python bipod-video.py \
    -i ~/Videos \
    -o ~/Video_Events
```

Outputs:

```text
events.csv
video_summary.csv
snapshots/
failures.csv
```

---

# Step 6: Start Live Monitoring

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

# Example Live Configuration

```yaml {preview="false"}
cameras:

  driveway:
    source: rtsp://192.168.1.10:554/stream1

  workshop:
    source: rtsp://192.168.1.20:554/stream1

detection:
  model: ./bipod_model/rfdetr-large_fp16.trt
  confidence: 0.40

recording:
  output_dir: ./bipod_events

storage:
  enabled: true
  max_size_gb: 100
  minimum_free_disk_gb: 10
```

---

# Understanding the Output

## Image Processing

```text
Pictures_Sorted/
├── person/
├── dog/
├── car/
├── failures.csv
└── class_summary.txt
```

---

## Video Processing

```text
Video_Events/
├── events.csv
├── video_summary.csv
├── snapshots/
└── failures.csv
```

---

## Live Monitoring

```text
bipod_events/
├── bipod-index.sqlite3
├── tracks.csv
├── bipod.log
├── camera1_*.mp4
└── recovered_*.mp4
```

---

# Common Problems

## "Module not found"

Activate your virtual environment.

Linux:

```bash
source ~/bipod-env/bin/activate
```

PowerShell:

```powershell
.\bipod-env\Scripts\Activate.ps1
```

Command Prompt:

```cmd
bipod-env\Scripts\activate.bat
```

---

## WSL2 Is Slow

Store media on:

```text
/home/user/
```

not:

```text
/mnt/c/
```

Windows-mounted storage can significantly reduce performance.

---

## TensorRT Engine Fails

TensorRT engines are often specific to:

- GPU model
- TensorRT version

Rebuild the engine on the machine that will run it.

---

## Video Processing Failed

Check:

```text
failures.csv
```

Test the file in VLC and verify FFmpeg can decode it.

---

# Performance Tips

## Faster Processing

```text
--mode resize
--sample-sec 5.0
```

Use smaller models.

---

## Better Accuracy

```text
--mode tile
--sample-sec 1.0
```

Use larger models.

---

## Recommended Defaults

```text
--mode auto
--sample-sec 2.0
```

These settings provide a good balance of speed and accuracy for most users.

---

# Next Steps

1. Review generated snapshots and CSV outputs.
2. Adjust confidence thresholds if required.
3. Configure live monitoring.
4. Experiment with different models and processing modes.
5. Share improvements with the community.

---

# License

Apache 2.0

Do good things. Share and share alike.

---

# Disclaimer

This software is provided as-is without warranty.

Users are responsible for complying with all applicable laws, privacy requirements, surveillance legislation, and consent requirements in their jurisdiction.
