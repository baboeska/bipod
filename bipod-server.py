from flask import Flask, render_template, request, Response
from pathlib import Path
import yaml
import time
import os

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

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=6195, debug=False)