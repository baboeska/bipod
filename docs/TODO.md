# 📋 Bipod Roadmap: Bugs, Features & UX

---

## 🔴 Bipod Live (`bipod-live`)

### Stability, Storage & Core Reliability
- [ ] **Fix dynamic camera resolution glitch:** Lock inference engine to initial input resolution once running; if camera output resolution changes, cleanly restart `bipod-live` afterward for unattended operation.
- [ ] **Audit inference restart criteria & input filters:** Double-check edge cases that trigger unnecessary engine restarts or drop valid frames.
- [ ] **Fix self-test failure on synthetic junk frame:** Cosmetic fix so startup self-tests pass cleanly without false-alarm noise.
- [ ] **Decouple timelapse storage limit from event detection:** Ensure hitting the timelapse disk quota doesn't silently halt video event detection.
- [ ] **Verify surgical auto-deletion of old data:** Confirm retention cleanup targets only expired files safely (requires valid system clock via NTP/RTC).
- [ ] **Design/refine junk filter:** Reduce false-positive detections and noisy triggers.

### Recording & Capture Modes
- [ ] **Flexible detection output (`jpg`, `video`, or `both`):** Allow saving tracked objects as still JPEGs, video clips, or both into the detection folder.
- [ ] **Peak-confidence native snapshot:** Grab a full camera-resolution JPEG at the exact frame of highest tracking confidence (both standalone and alongside video clips).
- [ ] **Burst capture mode:** Add option to capture a rapid burst of frames around peak detection confidence.

### Notifications & Off-Grid Comms
- [ ] **MeshCore / Reticulum notifications:** Add per-camera notification routing with class inclusions/exclusions and time schedules.
- [ ] **Meshtastic** - setup per camera notification categories
- [ ] **GPS time sync via Meshtastic / MeshCore:** Pull accurate timestamps from connected LoRa/mesh GPS hardware when offline.
- [ ] **Additional alert channels:** Explore Email, SMS, Telegram, and Signal notifications for object detections.
- [ ] **Cloud upload & low-bandwidth mode:** Support uploading detections to cloud storage, with a bandwidth-limited text-only or peak-confidence snapshot mode.

---

## 🖼️ Bipod Image
- [x] Feature complete for now.

---

## 🎬 Bipod Video
- [ ] **Add nicer pause/resume button** to playback controls.
- [ ] Sort snapshots into category and time stamp folders during processing

---

## ⚙️ Inference Backends
- [ ] **Vulkan support for `bipod-live`:** Enable cross-vendor GPU acceleration (especially for older/non-CUDA cards like RX 580).
- [ ] **ROCm support:** Evaluate ROCm backend support for compatible AMD GPUs.
- [ ] **Google Coral Edge TPU support:** Investigate adding Coral USB/M.2 inference backend.

---

## 🚀 UX & Installer Improvements (Zero-Venv Launch & Service Setup)

Eliminate manual `venv` activation and streamline x86 setup so users can launch `bipod` as a single command or background NVR service.

### 1. Generate "Zero-Activation" Launchers in Installer
- [ ] **Linux/macOS launcher (`bipod`):** Have the installer generate an executable wrapper calling `.venv/bin/python` directly with `"$@"` flag passthrough:
  ```bash
  #!/usr/bin/env bash
  SCRIPT_DIR="\$(cd "(dirname "{BASH_SOURCE[0]}")" && pwd)"
  exec "\$SCRIPT_DIR/.venv/bin/python" "\(SCRIPT_DIR/bipod.py" "\)@"
  ```
- [ ] **Global PATH symlink (Linux/macOS):** Optionally symlink `./bipod` to `~/.local/bin/bipod` (or `/usr/local/bin/bipod`) so `bipod` runs from any directory.
- [ ] **Windows launcher (`bipod.bat`):** Have the installer generate a batch wrapper calling `.venv\Scripts\python.exe` with `%*` flag passthrough:
  ```bat
  @echo off
  "%~dp0.venv\Scripts\python.exe" "%~dp0bipod.py" %*
  ```

### 2. Upgrade Installer Internals with `uv` (x86 Speed & Python Isolation)
- [ ] Bootstrap `uv` in the installer script if not already installed.
- [ ] Use `uv venv --python 3.11` (or target version) to automatically fetch a consistent Python runtime regardless of host OS defaults.
- [ ] Replace `pip install` with `uv pip install` for fast dependency installation (OpenCV, ONNX Runtime, OpenVINO, etc.).
- [ ] Split hardware-specific dependencies into optional extras/requirements files (e.g., `openvino`, `onnx`, `rknpu`).

### 3. Add Headless Auto-Start / Background Service Option
- [ ] **Linux (`systemd`):** Add an installer prompt or `--install-service` flag to generate `~/.config/systemd/user/bipod.service` pointing `ExecStart=` to `.venv/bin/python bipod.py` with `Restart=always`.
- [ ] **Windows:** Add Task Scheduler (`schtasks`) or Startup folder registration for headless auto-start on boot/login.
- [ ] Update installer completion output to show simple run commands (`bipod --help` or `systemctl --user status bipod`) instead of `source .venv/bin/activate`.
