# BIPOD — To-Do & Roadmap

Working backlog. Categories follow the repo structure: `bipod-live`, `bipod-image`, `bipod-video`, `bipod-server`, `backends`, plus cross-cutting items under **All**.

---

## Bipod-live

### Stability, storage & core reliability

- [ ] **Fix dynamic camera resolution glitch**: lock inference engine to initial input resolution once running; if camera output resolution changes, cleanly restart `bipod-live` afterward for unattended operation
- [ ] **Audit inference restart criteria & input filters**: double-check edge cases that trigger unnecessary engine restarts or drop valid frames
- [ ] **Fix self-test failure on synthetic junk frame**: cosmetic fix so startup self-tests pass cleanly without false-alarm noise
- [ ] **Decouple timelapse storage limit from event detection**: ensure hitting the timelapse disk quota doesn't silently halt video event detection
- [ ] **Verify surgical auto-deletion of old data**: confirm retention cleanup targets only expired files safely (requires valid system clock via NTP/RTC)
- [ ] **Design/refine junk filter**: reduce false-positive detections and noisy triggers
- [ ] **Camera concurrent session awareness**: before adding real-time video wall or multi-viewer functionality, confirm each camera's RTSP concurrent session limit (check manufacturer documentation — do not test on in-use cameras). Current architecture (single pull + local distribution) is the safer default. If per-browser streams are needed later, use server-side multiplexing (one session pulled, distributed to clients) rather than direct camera connections. Session-limit failures can take the camera offline entirely, including BIPOD's own recording feed.

### Recording & capture modes

- [ ] **Flexible detection output (jpg, video, or both)**: allow saving tracked objects as still JPEGs, video clips, or both into the detection folder
- [ ] **Peak-confidence native snapshot**: grab a full camera-resolution JPEG at the exact frame of highest tracking confidence (both standalone and alongside video clips)
- [ ] **Burst capture mode**: add option to capture a rapid burst of frames around peak detection confidence
- [ ] **Peak-confidence thumbnails for web display**: enable `forensics.best_track_snapshots_enabled` by default so each event writes a representative still into `snapshots/` for the media browser to display

### Notifications & off-grid comms

- [ ] **MeshCore / Reticulum notifications**: add per-camera notification routing with class inclusions/exclusions and time schedules
- [ ] **Meshtastic — per-camera notification categories**
- [ ] **GPS time sync via Meshtastic / MeshCore**: pull accurate timestamps from connected LoRa/mesh GPS hardware when offline
- [ ] **Additional alert channels**: explore Email, SMS, Telegram, and Signal notifications for object detections
- [ ] **Cloud upload & low-bandwidth mode**: support uploading detections to cloud storage, with a bandwidth-limited text-only or peak-confidence snapshot mode

---

## Bipod-image

- [ ] Feature complete for now.

---

## Bipod-video

- [ ] **Nicer pause/resume button** for playback controls
- [ ] **Sort snapshots into category and timestamp folders** during processing
- [ ] **Browser-playable output**: re-encode recorded MP4s to H.264 (OpenCV's `mp4v` codec is not browser-playable). Either post-process with `ffmpeg -c:v libx264 -preset ultrafast -movflags +faststart` after event close, or use `h264_nvenc` if an NVIDIA GPU is available. Add a config flag to enable/disable.

---

## Bipod-server

### Docs & repo structure

- [ ] Add a **"Web interface"** section to `README.md` covering `bipod-server.py`:
  - What it is and what it does
  - Port `6195`
  - The pages (Home, Cameras, Config, Log, Browse)
  - That it runs alongside `bipod-live.py`
- [ ] Mention **`start-bipod.bat`** as the recommended way to launch both together
- [ ] Note the **config redaction** behaviour (HMAC key env + `origin.*` fields hidden in the web view)
- [ ] Optionally add `docs/bipod-server.md` with the route table:
  - `/` — Home
  - `/cams` — Cameras
  - `/config` — Config (redacted)
  - `/log` — Log tail
  - `/snapshot/<cam>` — RTSP snapshot proxy
  - `/browse`, `/media` — Media browser
- [ ] Add screenshot or short description of the pages to the README

### Media browser

- [x] `send_file` with `conditional=True` for Range/seek support
- [x] `_safe_join` path-traversal guard
- [x] `/browse`, `/browse/<root>`, `/browse/<root>/<path>` directory listing
- [x] `/media/<root>/<path>` file serving
- [x] `browse.html` with breadcrumbs, root switcher, image thumbnails, video players
- [x] `Browse` nav link in `base.html`
- [ ] **Peak-confidence thumbnail display**: `_best_thumbnail_for` helper + `thumb_rel` on video dicts (server-side wired, pending confirmation that recorder is producing snapshots)
- [ ] **Open decisions**:
  - [ ] Hide `Bipod_Timelapse` from the `events` root listing? (It's nested inside.)
  - [ ] Filter `.protect` marker files out of "Other files"?
  - [ ] Delete route — defer until browsing is confirmed working
- [ ] **Camera session awareness for snapshots**: the snapshot proxy caches one `VideoCapture` per camera. Confirm this doesn't collide with `bipod-live`'s own session limit — see Bipod-live § "Camera concurrent session awareness".

### Deferred / nice-to-have

- [ ] Live log tail on `/log` via the existing `/stream-logs` SSE route (6-line JS addition)
- [ ] Status card on Home parsing the latest `Health snapshot` log line (camera count, inference-ready, disk free)
- [ ] HTTP Basic Auth if the server is ever bound to `0.0.0.0`
- [ ] Auto-open browser on startup (already added — verify it works cleanly)

---

## Backends

- [ ] **Vulkan support for `bipod-live`**: enable cross-vendor GPU acceleration (especially for older/non-CUDA cards like RX 580)
- [ ] **ROCm support**: evaluate ROCm backend support for compatible AMD GPUs
- [ ] **Google Coral Edge TPU support**: investigate adding Coral USB/M.2 inference backend

---

## All

### Installer & UX (zero-venv launch & service setup)

Eliminate manual venv activation and streamline x86 setup so users can launch BIPOD as a single command or background NVR service.

- [ ] **Ensure `autoinstall_bipod.bat` uses `call install-bipod-rtx.bat` / `call install-bipod-ov.bat`** (not bare invocation) so control returns to the dispatcher
- [ ] **Append launcher-generation block** to the tail of both `install-bipod-ov.bat` and `install-bipod-rtx.bat`:
  - [ ] `set "VENV=bipod-ov-env"` or `bipod-rtx-env` respectively
  - [ ] Timestamped backup of existing `start-bipod.bat` using `powershell -NoProfile -Command "Get-Date -Format yyyyMMdd_HHmmss"` (avoids deprecated `wmic`)
  - [ ] Optional: prune backups beyond the 5 most recent
  - [ ] Optional: skip regeneration if the existing launcher already targets the same `VENV`
- [ ] **Confirm venv name consistency** — earlier prompt showed `rfdetr-env`, README says `bipod-rtx-env` / `bipod-ov-env`. Pick one and align installers + launcher.
- [ ] **Verify final installer output** shows the backup + creation messages cleanly

### Mention `start-bipod.bat`

- [ ] Add a **"Quick start"** line to `README.md`: "Double-click `start-bipod.bat` to launch the live recorder and web server together."
- [ ] Note what each window is ("Bipod Live" and "Bipod Server") and that closing a window stops that process
- [ ] Mention the timestamped `.bak` files that appear when the launcher is regenerated
- [ ] If the launcher is generated by the installer, say so — so users know it appears *after* install, not before

### Zero-activation launchers

- [ ] **Linux/macOS launcher (`bipod`)**: installer generates an executable wrapper calling `.venv/bin/python` directly with `"$@"` passthrough:
  ```bash
  #!/usr/bin/env bash
  SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  exec "$SCRIPT_DIR/.venv/bin/python" "$SCRIPT_DIR/bipod.py" "$@"
