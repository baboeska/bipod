# How to Make BIPOD Work for You

A practical guide to getting BIPOD installed, configured, and processing your first images, videos, or camera streams.

---

# Before You Begin

## Recommended System Requirements

- Python 3.10 or newer
- 8 GB RAM or more if you intend to do much else with your computer after installing bipod-live as an always-on service. 4 GB realistic minimum.
- SSD storage
- A model/backend combination supported by the device:
  - NVIDIA GPU with a compatible TensorRT engine
  - CPU, GPU, or NPU supported by the installed OpenVINO runtime
  - Rockchip NPU with a compatible RKNN model

Supported platforms:

- Windows 10 / 11
- Ubuntu
- Debian
- WSL2
- Rockchip Linux

---

# Step 1: Choose an Installation Path

The repository includes backend-specific installers. They create and configure their own environments; if you use one, skip the manual virtual-environment and dependency-install steps below.

For a manual installation, create a Python virtual environment:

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

# Step 2: Install Common Dependencies (Manual Setup)

Backend runtimes have different, version-sensitive dependencies; do not install every backend into the same environment. The commands below are only common packages for a manual setup.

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
| OpenVINO | Supported CPU, GPU, and NPU devices | General-purpose systems |
| RKNN | RK3588, RK3588S, RK3568 | Low-power edge deployments |

---

# TensorRT Setup (NVIDIA)

## Install Required Packages

```bash
pip install "inference-models[trt10]"
pip install "rfdetr[tensorrt]==1.12.0"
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

# OpenVINO Setup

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
    --config config.yaml
```

The checked-in configuration file is `config.yaml`. Edit its `cameras`, `detection`, and `recording` sections before using it with your own cameras and model. The live CLI accepts `--config`, `--log-level`, and `--help`.

The current example writes to `./events`. Change `recording.output_dir` to choose another output root.

## Optional Web Interface

In a second terminal, start the web interface:

```bash
python bipod-server.py
```

Open `http://localhost:6195/`. The server displays configured camera details, selected configuration values, logs, and saved media; it does not start or control the recorder. It has no authentication and listens on all interfaces by default, so keep it on a trusted network. See [`docs/bipod-server.md`](./docs/bipod-server.md).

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
  output_dir: ./events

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
├── empty_or_unknown/
├── failures.csv
├── sorted_ledger.csv
├── run_summary.txt
└── sorted_forensics_<timestamp>.json
```

The ledger and forensic manifest depend on the forensic settings; a dry run writes none of these output files.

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
<recording.output_dir>/
├── bipod-index.sqlite3
├── tracks.csv
├── bipod.log
├── <label>/<date>/<camera>/
│   ├── <event>.mp4
│   ├── <event>.audio.<format>       # if camera audio is enabled
│   └── <event>_track_*.jpg          # if event snapshots are enabled
└── Bipod_Timelapse/<camera>/<date>/ # if timelapse is enabled
```

Audio sidecars are retained next to their event videos. If FFmpeg is installed with the needed codecs, Bipod also muxes the audio into the MP4.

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

For offline video, analyze frames less often:
```text
--sample-sec 5.0
--mode resize
```

For live monitoring, increase `detection.interval` or use `detection.frame_mode: resize`. Both reduce work but can miss brief or small-object events.

---

## Better Small-Object Detail

For offline video:
```text
--mode tile
--sample-sec 1.0
```

For image processing, `--mode tile` or `--mode hybrid` may improve small-object detection at extra processing cost. Live uses `detection.frame_mode: tile` or `auto`. Use a model trained for the relevant classes and scene.

---

## Reasonable Starting Point

For offline video:
```text
--mode auto
--sample-sec 1.0
```

The best sampling interval depends on how quickly the event can occur. A longer interval is faster but can skip short events.

---

# Next Steps

1. Review generated snapshots and CSV outputs.
2. Adjust confidence thresholds if required.
3. Configure live monitoring.
4. Experiment with different models and processing modes.
5. Share improvements with the community.

---

# Disclaimer

This software is provided as-is without warranty.

Users are responsible for complying with all applicable laws, privacy requirements, surveillance legislation, and consent requirements in their jurisdiction.
