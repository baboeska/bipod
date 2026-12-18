# BIPOD Server

`bipod-server.py` is a small Flask web interface for inspecting a BIPOD Live installation. It runs separately from `bipod-live.py`: the server does not start, stop, or configure the recorder.

## Start it

From the project directory, run:

```bash
python bipod-server.py
```

By default, the server listens on port `6195`. Open:

```text
http://localhost:6195/
```

Run `bipod-live.py` separately for capture and recording. The server reads the repository's `config.yaml`; to keep camera, log, and media paths aligned, use that same file with the live recorder.

## Pages and routes

| Route | Purpose |
|---|---|
| `/` | Home page with the configured camera list |
| `/cams` | Camera information and snapshot links |
| `/config` | Displays the YAML config with selected values redacted |
| `/log` | Shows the latest lines from the configured log file |
| `/stream-logs` | Streams new log lines while the page is open |
| `/snapshot/<camera>` | Requests a JPEG frame from an OpenCV-compatible non-HTTP source; this is not an HTTP/MJPEG stream proxy |
| `/browse` | Browses the configured event-media root |
| `/browse/timelapse` | Browses the timelapse directory under the event-media root |

The browser can display and serve media files from those configured roots. It does not expose an arbitrary filesystem browser.

## Which files it reads

- Camera definitions come from `config.yaml`.
- The log viewer reads `logging.file` when set; otherwise it reads `<recording.output_dir>/bipod.log`.
- The event browser uses `recording.output_dir`.
- The timelapse browser uses the `Bipod_Timelapse` directory beneath that output root.

The server resolves its configuration and log path when the Python module starts. Restart it after changing `config.yaml` or the log-file location.

## Network and privacy

The current server binds to `0.0.0.0:6195`, has no authentication, and does not provide HTTPS. Anyone who can reach the port may be able to view camera configuration, logs, and saved media. Use it only on a trusted network, restrict access with the host firewall, and do not forward the port or expose it directly to the internet.

The config page redacts selected provenance keys such as `hmac_key`, `site`, `operator`, and `location`. It does **not** redact camera source URLs or their embedded usernames/passwords. Treat the page and server logs as potentially sensitive.
