from flask import Flask, render_template, request, Response
from pathlib import Path
import yaml
import time
import os
import cv2
import numpy as np

BASE = Path(__file__).resolve().parent
CONFIG_PATH = BASE / "config.yaml"

def _log_path() -> Path:
    """Resolve log path from config, falling back to default."""
    try:
        cfg = yaml.safe_load(CONFIG_PATH.read_text()) or {}
        out = cfg.get("recording", {}).get("output_dir", "Bipod_Events")
        return (BASE / out / "bipod.log").resolve()
    except Exception:
        return (BASE / "Bipod_Events" / "bipod.log").resolve()

LOG_PATH = _log_path()

app = Flask(__name__,
            template_folder=str(BASE / "templates"),
            static_folder=str(BASE / "static"))

def _redact_config_text(text: str) -> str:
    """Blank out sensitive keys in the raw YAML text before display."""
    import re

    # Keys whose *values* should be replaced with ""
    sensitive_keys = ("hmac_key", "hmac_key_env", "site", "operator", "location")

    lines = text.splitlines()
    out = []
    for line in lines:
        # Match: optional indent, key, colon, then value
        m = re.match(r'^(\s*)([A-Za-z0-9_]+)(\s*:\s*)(.*)$', line)
        if m:
            indent, key, colon, value = m.groups()
            if key in sensitive_keys and value.strip():
                # Preserve any trailing comment?  Drop it — comments could leak info.
                out.append(f'{indent}{key}{colon}""  # redacted')
                continue
        out.append(line)
    return "\n".join(out)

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
                f.seek(0, 2)  # end of file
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

# Add this new route to your bipod-server.py
@app.route("/snapshot/<camera_name>")
def camera_snapshot(camera_name):
    """Grabs a single frame from an RTSP stream and serves it as JPEG."""
    cameras = _load_cameras()
    cam_cfg = cameras.get(camera_name)
    if not cam_cfg or not cam_cfg.get("source"):
        return Response("Camera not found", status=404)

    source = cam_cfg["source"]
    # If the source is already an HTTP stream, you could redirect to it,
    # but for simplicity, we'll assume it's an RTSP or local source.
    if isinstance(source, str) and source.lower().startswith(("http://", "https://")):
        # It's already a web-friendly stream, no need to proxy a snapshot
        return Response("Source is already an HTTP stream", status=400)

    # Try to grab a frame
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        return Response("Could not open stream", status=503)
    
    # Read a frame (trying a few times can help with some IP cameras)
    ret, frame = cap.read()
    if not ret or frame is None:
        cap.release()
        return Response("Could not read frame", status=503)
    cap.release()

    # Encode as JPEG
    ret, jpeg = cv2.imencode('.jpg', frame)
    if not ret:
        return Response("Could not encode frame", status=500)
    
    return Response(jpeg.tobytes(), mimetype='image/jpeg')

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=6195, debug=False)
