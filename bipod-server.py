from flask import (
    Flask, render_template, request, Response,
    send_file, abort, redirect, url_for,
)
from pathlib import Path
from typing import Optional
import yaml
import time
import os
import re
import cv2

BASE = Path(__file__).resolve().parent
CONFIG_PATH = BASE / "config.yaml"

def _resolve_config_path(value) -> Path:
    path = Path(os.path.expandvars(str(value))).expanduser()
    return (path if path.is_absolute() else BASE / path).resolve()

def _log_path() -> Path:
    """Resolve log path from config, falling back to default."""
    try:
        cfg = yaml.safe_load(CONFIG_PATH.read_text()) or {}
        log_cfg = cfg.get("logging", {})
        if isinstance(log_cfg, dict) and log_cfg.get("file"):
            return _resolve_config_path(log_cfg["file"])
        rec_cfg = cfg.get("recording", {})
        output_dir = rec_cfg.get("output_dir", "Bipod_Events") if isinstance(rec_cfg, dict) else "Bipod_Events"
        return _resolve_config_path(Path(output_dir) / "bipod.log")
    except Exception:
        return _resolve_config_path("Bipod_Events/bipod.log")

LOG_PATH = _log_path()

app = Flask(__name__,
            template_folder=str(BASE / "templates"),
            static_folder=str(BASE / "static"))

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def read_last_lines(path: Path, n: int, block_size: int = 8192) -> list[str]:
    """Return the last `n` lines without loading the whole file."""
    if n <= 0 or not path.exists():
        return []
    with path.open("rb") as f:
        f.seek(0, os.SEEK_END)
        position = f.tell()
        newlines = 0
        blocks: list[bytes] = []
        while position > 0 and newlines <= n:
            read_size = min(block_size, position)
            position -= read_size
            f.seek(position)
            block = f.read(read_size)
            newlines += block.count(b"\n")
            blocks.append(block)
    data = b"".join(reversed(blocks))
    return data.decode("utf-8", errors="replace").splitlines()[-n:]

def _load_cameras():
    try:
        cfg = yaml.safe_load(CONFIG_PATH.read_text()) or {}
        return cfg.get("cameras", {})
    except Exception:
        return {}

def _redact_config_text(text: str) -> str:
    """Blank out sensitive keys in the raw YAML text before display."""
    sensitive_keys = ("hmac_key", "hmac_key_env", "site", "operator", "location")
    out = []
    for line in text.splitlines():
        m = re.match(r'^(\s*)([A-Za-z0-9_]+)(\s*:\s*)(.*)$', line)
        if m:
            indent, key, colon, value = m.groups()
            if key in sensitive_keys and value.strip():
                out.append(f'{indent}{key}{colon}""  # redacted')
                continue
        out.append(line)
    return "\n".join(out)

def _safe_join(root: Path, rel: str) -> Optional[Path]:
    """Join `rel` under `root`, returning None if it escapes the root."""
    try:
        candidate = (root / rel).resolve()
    except (OSError, ValueError):
        return None
    try:
        candidate.relative_to(root.resolve())
    except ValueError:
        return None
    return candidate

def _media_roots() -> dict[str, Path]:
    """Return named roots the browser is allowed to walk."""
    cfg = {}
    try:
        cfg = yaml.safe_load(CONFIG_PATH.read_text()) or {}
    except Exception:
        pass
    rec_cfg = cfg.get("recording", {})
    output_dir = rec_cfg.get("output_dir", "Bipod_Events") if isinstance(rec_cfg, dict) else "Bipod_Events"
    events = _resolve_config_path(output_dir)
    timelapse = (events / "Bipod_Timelapse").resolve()
    return {"events": events, "timelapse": timelapse}

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXT = {".mp4", ".mkv", ".avi", ".mov", ".webm"}

# Cache of open VideoCapture objects, keyed by camera name.
_snapshot_caps: dict[str, cv2.VideoCapture] = {}

# ---------------------------------------------------------------------------
# Core pages
# ---------------------------------------------------------------------------
@app.route("/")
def index():
    return render_template("index.html", cameras=_load_cameras())

@app.route("/cams")
def cams():
    return render_template("cams.html", cameras=_load_cameras())

@app.route("/config")
def view_config():
    try:
        text = CONFIG_PATH.read_text()
        text = _redact_config_text(text)
    except OSError as exc:
        text = f"# Could not read config: {exc}"
    return render_template("config.html", config_text=text)

@app.route("/log")
def view_log():
    n = request.args.get("lines", default=200, type=int)
    n = max(10, min(n, 10000))
    return render_template("log.html", lines=read_last_lines(LOG_PATH, n), lines_count=n)

@app.route("/stream-logs")
def stream_logs():
    def generate():
        try:
            with LOG_PATH.open("r", encoding="utf-8", errors="replace") as f:
                f.seek(0, 2)
                while True:
                    line = f.readline()
                    if line:
                        yield f"data: {line.rstrip()}\n\n"
                    else:
                        time.sleep(0.5)
        except GeneratorExit:
            return
        except Exception as exc:
            yield f"data: [stream error: {exc}]\n\n"
    return Response(generate(), mimetype="text/event-stream")

# ---------------------------------------------------------------------------
# Snapshot proxy
# ---------------------------------------------------------------------------
@app.route("/snapshot/<camera_name>")
def camera_snapshot(camera_name):
    cameras = _load_cameras()
    cam_cfg = cameras.get(camera_name)
    if not cam_cfg or not cam_cfg.get("source"):
        return Response("Camera not found", status=404)

    source = cam_cfg["source"]
    if isinstance(source, str) and source.lower().startswith(("http://", "https://")):
        return Response("Source is already an HTTP stream", status=400)

    cap = _snapshot_caps.get(camera_name)
    if cap is None or not cap.isOpened():
        cap = cv2.VideoCapture(source)
        _snapshot_caps[camera_name] = cap

    ret, frame = cap.read()
    if not ret or frame is None:
        cap.release()
        cap = cv2.VideoCapture(source)
        _snapshot_caps[camera_name] = cap
        ret, frame = cap.read()

    if not ret or frame is None:
        return Response("Could not read frame", status=503)

    ret, jpeg = cv2.imencode(".jpg", frame)
    if not ret:
        return Response("Could not encode frame", status=500)

    return Response(jpeg.tobytes(), mimetype="image/jpeg")

_CONF_RE = re.compile(r"_conf(\d+)p(\d+)\.jpg$", re.IGNORECASE)

def _best_thumbnail_for(video_path: Path) -> Optional[Path]:
    """Return the path of the highest-confidence snapshot belonging to this
    video, or None."""
    snap_dir = video_path.parent / "snapshots"
    if not snap_dir.is_dir():
        return None
    stem = video_path.stem
    candidates = []
    try:
        for p in snap_dir.iterdir():
            if not p.is_file() or p.suffix.lower() not in IMAGE_EXT:
                continue
            if not p.name.startswith(stem + "_"):
                continue
            m = _CONF_RE.search(p.name)
            if m:
                conf = float(f"{m.group(1)}.{m.group(2)}")
            else:
                conf = 0.0
            candidates.append((conf, p))
    except OSError:
        return None
    if not candidates:
        return None
    candidates.sort(key=lambda t: t[0], reverse=True)
    return candidates[0][1]

# ---------------------------------------------------------------------------
# Media browser
# ---------------------------------------------------------------------------
@app.route("/browse")
@app.route("/browse/<root_name>")
@app.route("/browse/<root_name>/<path:subpath>")
def browse(root_name: str = "events", subpath: str = ""):
    roots = _media_roots()
    if root_name not in roots:
        abort(404)
    root = roots[root_name]
    target = _safe_join(root, subpath)
    if target is None or not target.exists():
        abort(404)

    if target.is_file():
        return redirect(url_for("serve_media", root_name=root_name, subpath=subpath))

    dirs, images, videos, others = [], [], [], []
    try:
        for entry in sorted(target.iterdir(), key=lambda p: p.name.lower()):
            rel = entry.relative_to(root).as_posix()
            if entry.is_dir():
                dirs.append({"name": entry.name, "rel": rel})
            elif entry.suffix.lower() in IMAGE_EXT:
                images.append({
                    "name": entry.name, "rel": rel,
                    "size": entry.stat().st_size,
                })
            elif entry.suffix.lower() in VIDEO_EXT:
                thumb = _best_thumbnail_for(entry)
                videos.append({
                    "name": entry.name,
                    "rel": rel,
                    "size": entry.stat().st_size,
                    "thumb_rel": (thumb.relative_to(root).as_posix() if thumb else None),
                })
            else:
                others.append({"name": entry.name, "rel": rel})
    except OSError as exc:
        abort(500, description=str(exc))

    parts = [p for p in subpath.split("/") if p]
    crumbs = []
    acc = ""
    for p in parts:
        acc = f"{acc}/{p}" if acc else p
        crumbs.append({"name": p, "rel": acc})

    return render_template(
        "browse.html",
        root_name=root_name,
        roots=list(roots.keys()),
        subpath=subpath,
        crumbs=crumbs,
        dirs=dirs, images=images, videos=videos, others=others,
    )

@app.route("/media/<root_name>/<path:subpath>")
def serve_media(root_name: str, subpath: str):
    roots = _media_roots()
    if root_name not in roots:
        abort(404)
    root = roots[root_name]
    target = _safe_join(root, subpath)
    if target is None or not target.is_file():
        abort(404)
    return send_file(
        str(target),
        mimetype=None,           # Flask guesses from extension → video/mp4 / image/jpeg
        conditional=True,        # enables Range / If-Modified-Since
    )

# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import webbrowser
    import threading
    threading.Timer(1.5, lambda: webbrowser.open("[http://0.0.0.0:6195/](http://0.0.0.0:6195/)")).start()
    app.run(host="0.0.0.0", port=6195, debug=False)
