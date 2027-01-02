"""Forensic configuration, EXIF/GPS/XMP preservation, watermarking, and sorted-image writer."""
from __future__ import annotations

import getpass
import hashlib
import json
import os
import platform
import re
import shutil
import socket
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from modules.config import _now_stamped, _resolve_tzinfo

JPEG_EXTENSIONS: set[str] = {".jpg", ".jpeg"}

# JPEG markers that carry metadata we want to preserve from the source
# APP0=JFIF, APP1=EXIF/XMP, APP2=ICC, APP13=IPTC/Photoshop, APP14=Adobe, APP15=JPEG
_JPEG_METADATA_MARKERS = {
    0xE0, 0xE1, 0xE2, 0xED, 0xEE, 0xEF,
}
_JPEG_SINGLETON_MARKERS = {0xE0}


class StandaloneForensicConfig:
    """Self-contained forensic settings replacing bipod_forensic.ForensicConfig."""

    def __init__(
        self,
        watermark_enabled: bool = False,
        watermark_position: str = "bottom_left",
        watermark_compact: str | bool = "auto",
        watermark_transparency: float = 0.85,
        jpeg_quality: int = 92,
        jpeg_metadata_enabled: bool = True,
        processor_metadata_enabled: bool = True,
        snapshot_hash_enabled: bool = True,
        source_video_hash_enabled: bool = False,
        write_sidecar: bool = True,
    ) -> None:
        self.watermark_enabled = bool(watermark_enabled)
        self.watermark_position = str(watermark_position or "bottom_left")
        self.watermark_compact = watermark_compact
        self.watermark_transparency = max(0.0, min(1.0, float(watermark_transparency)))
        self.jpeg_quality = max(1, min(100, int(jpeg_quality)))
        self.jpeg_metadata_enabled = bool(jpeg_metadata_enabled)
        self.processor_metadata_enabled = bool(processor_metadata_enabled)
        self.snapshot_hash_enabled = bool(snapshot_hash_enabled)
        self.source_video_hash_enabled = bool(source_video_hash_enabled)
        self.write_sidecar = bool(write_sidecar)


def build_forensic_config(forensics_cfg: dict) -> StandaloneForensicConfig:
    """Build a standalone forensic configuration from `forensics:`."""
    return StandaloneForensicConfig(
        watermark_enabled=bool(forensics_cfg.get("watermark_enabled", False)),
        watermark_position=forensics_cfg.get("watermark_position", "bottom_left"),
        watermark_compact=forensics_cfg.get("watermark_compact", "auto"),
        watermark_transparency=float(forensics_cfg.get("watermark_transparency", 0.85)),
        jpeg_quality=int(forensics_cfg.get("jpeg_quality", 92)),
        jpeg_metadata_enabled=bool(forensics_cfg.get("jpeg_metadata_enabled", True)),
        processor_metadata_enabled=True,
        snapshot_hash_enabled=bool(forensics_cfg.get("sha256_enabled", True)),
        source_video_hash_enabled=False,
        write_sidecar=bool(forensics_cfg.get("write_sidecar", True)),
    )


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _gps_to_deg(coord, ref) -> float | None:
    """Convert EXIF GPS ((d,1),(m,1),(s,100)) + ref to signed decimal degrees."""
    if not coord:
        return None
    try:
        def _f(x):
            if isinstance(x, tuple) and len(x) == 2:
                num, den = x
                return float(num) / float(den) if den else 0.0
            return float(x)
        d, m, s = (_f(coord[0]), _f(coord[1]), _f(coord[2]))
        deg = d + m / 60.0 + s / 3600.0
        if ref and str(ref).upper() in {"S", "W"}:
            deg = -deg
        return round(deg, 7)
    except Exception:
        return None


def _read_source_exif_from_handle(im: Image.Image) -> dict:
    """Extract EXIF/GPS/XMP from an already-open PIL image handle."""
    out: dict = {}
    try:
        exif = im.getexif()
        if not exif:
            return out
        for tag_id, key in (
            (271, "Make"), (272, "Model"), (305, "Software"),
            (315, "Artist"), (33432, "Copyright"),
        ):
            val = exif.get(tag_id)
            if val not in (None, ""):
                out[key] = str(val).strip()
        try:
            exif_ifd = exif.get_ifd(0x8769) or {}
        except Exception:
            exif_ifd = {}
        dt_orig = exif_ifd.get(36867) or exif.get(306)
        if dt_orig:
            out["DateTimeOriginal"] = str(dt_orig).strip()
        off_orig = exif_ifd.get(36881)
        if off_orig:
            out["OffsetTimeOriginal"] = str(off_orig).strip()
        try:
            gps_ifd = exif.get_ifd(0x8825) or {}
        except Exception:
            gps_ifd = {}
        if gps_ifd:
            try:
                from PIL.ExifTags import GPSTAGS
                gps = {GPSTAGS.get(k, str(k)): v for k, v in gps_ifd.items()}
                lat = _gps_to_deg(gps.get("GPSLatitude"),
                                  gps.get("GPSLatitudeRef"))
                lon = _gps_to_deg(gps.get("GPSLongitude"),
                                  gps.get("GPSLongitudeRef"))
                if lat is not None and lon is not None:
                    out["GPSLatitude"] = lat
                    out["GPSLongitude"] = lon
            except Exception:
                pass
        info = getattr(im, "info", {}) or {}
        xmp = info.get("xmp") or info.get("XML:com.adobe.xmp")
        if xmp:
            if isinstance(xmp, bytes):
                xmp = xmp.decode("utf-8", "replace")
            for tag, label in (
                ("dc:creator", "xmp_creator"),
                ("xmp:CreatorTool", "xmp_creator_tool"),
                ("photoshop:Headline", "xmp_headline"),
                ("dc:description", "xmp_description"),
            ):
                m = re.search(
                    rf"<{re.escape(tag)}[^>]*>(.*?)</{re.escape(tag)}>",
                    xmp, re.DOTALL,
                )
                if m:
                    out[label] = re.sub(r"<[^>]+>", "", m.group(1)).strip()
        if info.get("icc_profile"):
            out["has_icc_profile"] = True
    except Exception:
        pass
    return out


def _read_source_exif(src_path: str) -> dict:
    """Path-based variant, kept for callers that don't already have a handle."""
    try:
        with Image.open(src_path) as im:
            return _read_source_exif_from_handle(im)
    except Exception:
        return {}


def _collect_origin_context(forensics_cfg: dict) -> dict:
    try:
        user = getpass.getuser()
    except Exception:
        user = os.environ.get("USER", "")
    ctx: dict = {
        "hostname": socket.gethostname(),
        "fqdn": socket.getfqdn(),
        "username": user,
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "python": platform.python_version(),
    }
    origin = forensics_cfg.get("origin") if isinstance(forensics_cfg.get("origin"), dict) else {}
    for key in ("site", "operator", "location"):
        val = origin.get(key)
        if isinstance(val, str) and val.strip():
            ctx[f"origin_{key}"] = val.strip()
    return ctx


def _build_sort_meta(
    src_path: str, dest_path: str, categories: list[str],
    stamp: str, tz_spec: str | None, origin: dict,
    backend: str, model: str, src_creation_time: str,
    src_exif: dict | None = None,
    detection_meta: dict | None = None,
) -> dict:
    src_exif = src_exif or {}
    detection_meta = detection_meta or {}

    when = src_exif.get("DateTimeOriginal") or src_creation_time
    tz_origin = src_exif.get("OffsetTimeOriginal") or str(_resolve_tzinfo(tz_spec))

    meta = {
        "software": "Bipod",
        "brand": "Bipod",
        "software_version": "standalone",
        "event_id": "",
        "source_filename": os.path.basename(src_path),
        "source_relpath": src_path,
        "source_creation_time": when,
        "source_creation_time_utc": detection_meta.get("source_creation_time_utc", "unknown"),
        "source_creation_timezone": tz_origin,
        "source_creation_source": "exif_datetimeoriginal" if src_exif.get("DateTimeOriginal") else "filesystem",
        "source_video_sha256": "",
        "detection_timestamp": detection_meta.get("detection_timestamp", "00:00:00.00"),
        "detection_timestamp_sec": float(detection_meta.get("detection_timestamp_sec", 0.0)),
        "processing_timestamp": stamp,
        "processing_timezone": str(_resolve_tzinfo(tz_spec)),
        "detection_class": ",".join(categories),
        "track_id": int(detection_meta.get("track_id", 0)),
        "confidence": float(detection_meta.get("confidence", 1.0)),
        "backend": backend,
        "device": detection_meta.get("device", "AUTO"),
        "model": model,
        "precision": detection_meta.get("precision", "unknown"),
        "model_input_size": detection_meta.get("model_input_size", "unknown"),
        "snapshot_dimensions": detection_meta.get("snapshot_dimensions", "unknown"),
        "processor_hostname": origin.get("hostname", ""),
        "processor_fqdn": origin.get("fqdn", ""),
        "processor_username": origin.get("username", ""),
        "processor_system": origin.get("system", ""),
        "processor_release": origin.get("release", ""),
        "processor_machine": origin.get("machine", ""),
        "processor_python": origin.get("python", ""),
        "origin_site": origin.get("origin_site", ""),
        "origin_operator": origin.get("origin_operator", ""),
        "origin_location": origin.get("origin_location", ""),
        "source_exif_make": src_exif.get("Make", ""),
        "source_exif_model": src_exif.get("Model", ""),
        "source_exif_software": src_exif.get("Software", ""),
        "source_exif_artist": src_exif.get("Artist", ""),
        "source_exif_copyright": src_exif.get("Copyright", ""),
        "source_exif_datetime_original": src_exif.get("DateTimeOriginal", ""),
        "source_exif_offset_time_original": src_exif.get("OffsetTimeOriginal", ""),
        "source_gps_latitude": src_exif.get("GPSLatitude", None),
        "source_gps_longitude": src_exif.get("GPSLongitude", None),
        "source_xmp_creator": src_exif.get("xmp_creator", ""),
        "source_xmp_creator_tool": src_exif.get("xmp_creator_tool", ""),
        "source_xmp_headline": src_exif.get("xmp_headline", ""),
        "source_xmp_description": src_exif.get("xmp_description", ""),
    }
    return meta


def _apply_watermark_bgr(img_bgr: np.ndarray, meta: dict, fcfg: StandaloneForensicConfig) -> np.ndarray:
    """Render a clean corner stamp onto a BGR image without external modules."""
    alpha = fcfg.watermark_transparency
    if alpha <= 0.0 or img_bgr is None or img_bgr.size == 0:
        return img_bgr

    h, w = img_bgr.shape[:2]
    compact_mode = fcfg.watermark_compact
    if compact_mode == "auto":
        is_compact = min(w, h) < 480
    else:
        is_compact = bool(compact_mode)

    cls_str = meta.get("detection_class") or "unknown"
    stamp_str = meta.get("processing_timestamp") or ""
    if is_compact:
        lines = [f"Bipod | {cls_str}", stamp_str]
    else:
        lines = [
            f"Bipod | {cls_str}",
            f"Src: {meta.get('source_filename', '')}",
            f"Time: {stamp_str}",
        ]
    lines = [ln for ln in lines if ln.strip()]
    if not lines:
        return img_bgr

    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    overlay = Image.new("RGBA", pil_img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    font = ImageFont.load_default()

    pad_x = 8
    pad_y = 5
    line_gap = 3
    measured = []
    max_line_w = 0
    total_h = 0
    for ln in lines:
        bbox = draw.textbbox((0, 0), ln, font=font)
        lw = max(1, bbox[2] - bbox[0])
        lh = max(10, bbox[3] - bbox[1])
        measured.append((ln, lw, lh))
        max_line_w = max(max_line_w, lw)
        total_h += lh

    total_h += line_gap * max(0, len(measured) - 1)
    box_w = min(w - 8, max_line_w + pad_x * 2)
    box_h = min(h - 8, total_h + pad_y * 2)
    margin = 8

    pos = (fcfg.watermark_position or "bottom_left").lower()
    if pos == "top_left":
        x0, y0 = margin, margin
    elif pos == "top_right":
        x0, y0 = max(margin, w - box_w - margin), margin
    elif pos == "bottom_right":
        x0, y0 = max(margin, w - box_w - margin), max(margin, h - box_h - margin)
    else:
        x0, y0 = margin, max(margin, h - box_h - margin)

    x1 = min(w, x0 + box_w)
    y1 = min(h, y0 + box_h)
    bg_alpha = int(round(alpha * 185))
    draw.rectangle([x0, y0, x1, y1], fill=(15, 18, 22, bg_alpha))

    cur_y = y0 + pad_y
    for ln, _lw, lh in measured:
        if cur_y + lh > y1:
            break
        draw.text((x0 + pad_x, cur_y), ln, fill=(245, 248, 250, 255), font=font)
        cur_y += lh + line_gap

    combined = Image.alpha_composite(pil_img.convert("RGBA"), overlay).convert("RGB")
    return cv2.cvtColor(np.array(combined), cv2.COLOR_RGB2BGR)


def _split_jpeg_segments(data: bytes):
    """Split a JPEG into (marker, payload) pairs, stopping at SOS.
    Returns (header_segments, stop_marker, scan_bytes)."""
    if not data or data[:2] != b"\xff\xd8":
        raise ValueError("not a JPEG")
    segs: list[tuple[int, bytes]] = []
    i = 2
    n = len(data)
    while i < n - 1:
        if data[i] != 0xFF:
            raise ValueError(f"expected marker at offset {i}")
        while i < n - 1 and data[i + 1] == 0xFF:
            i += 1
        marker = data[i + 1]
        i += 2
        if marker == 0xD8:
            continue
        if marker in (0xD9, 0xDA):
            return segs, marker, data[i - 2:]
        if 0xD0 <= marker <= 0xD7:
            segs.append((marker, b""))
            continue
        if i + 2 > n:
            raise ValueError("truncated segment length")
        seg_len = (data[i] << 8) | data[i + 1]
        if seg_len < 2 or i + seg_len > n:
            raise ValueError(f"bad segment length {seg_len} at {i}")
        segs.append((marker, data[i + 2:i + seg_len]))
        i += seg_len
    raise ValueError("no SOS found")


def _emit_segment(marker: int, payload: bytes) -> bytes:
    return bytes([0xFF, marker]) + (len(payload) + 2).to_bytes(2, "big") + payload


def _patch_source_exif_segment(
    src_segs: list[tuple[int, bytes]], extra_payload: str,
) -> bytes | None:
    """Find the source's APP1 EXIF segment, decode it, patch ImageDescription
    (270) and Software (305) with our payload, re-encode as a fresh APP1.
    Every other EXIF tag (Make, Model, DateTimeOriginal, GPS IFD, Artist,
    Copyright, etc.) survives untouched."""
    exif_payload = None
    for marker, payload in src_segs:
        if marker == 0xE1 and payload[:6] == b"Exif\x00\x00":
            exif_payload = payload
            break
    if exif_payload is None:
        return None
    try:
        exif = Image.Exif()
        exif.load(exif_payload)
        exif[270] = extra_payload
        exif[305] = "Bipod (standalone)"
        new_bytes = exif.tobytes()
        if not new_bytes.startswith(b"Exif\x00\x00"):
            new_bytes = b"Exif\x00\x00" + new_bytes
        return _emit_segment(0xE1, new_bytes)
    except Exception:
        return _emit_segment(0xE1, exif_payload)


def _merge_via_pillow(source_path: str, target_bytes: bytes, extra_payload: str) -> bytes:
    """Fallback for non-JPEG sources (PNG/TIFF/WebP). Re-save the target using
    Pillow with the source's EXIF/ICC if Pillow can read it."""
    try:
        from io import BytesIO
        with Image.open(source_path) as src:
            src_exif = src.getexif()
            if not src_exif:
                return target_bytes
            src_exif[270] = extra_payload
            src_exif[305] = "Bipod (standalone)"
            with Image.open(BytesIO(target_bytes)) as tgt:
                out = BytesIO()
                save_kwargs = {"format": "JPEG", "quality": "keep"}
                if src_exif:
                    save_kwargs["exif"] = src_exif.tobytes()
                icc = getattr(src, "info", {}).get("icc_profile")
                if icc:
                    save_kwargs["icc_profile"] = icc
                tgt.save(out, **save_kwargs)
                return out.getvalue()
    except Exception:
        return target_bytes


def _merge_jpeg_segments(
    source_path: str, target_bytes: bytes, extra_exif_payload: str,
) -> bytes:
    """Take a freshly-encoded (metadata-less) JPEG and merge in the source
    image's APPn metadata segments (EXIF, XMP, ICC, IPTC, Adobe). Preserves
    every original tag because we splice the source's APPn segments
    wholesale, patching only ImageDescription (270) and Software (305)."""
    tgt_segs, _tgt_stop, tgt_scan = _split_jpeg_segments(target_bytes)
    try:
        with open(source_path, "rb") as f:
            src_bytes = f.read()
    except OSError:
        return target_bytes
    try:
        src_segs, _src_stop, _src_scan = _split_jpeg_segments(src_bytes)
    except ValueError:
        return _merge_via_pillow(source_path, target_bytes, extra_exif_payload)

    tgt_markers = {m for m, _ in tgt_segs}
    carry: list[tuple[int, bytes]] = []
    for marker, payload in src_segs:
        if marker in _JPEG_METADATA_MARKERS:
            if marker in _JPEG_SINGLETON_MARKERS and marker in tgt_markers:
                continue
            carry.append((marker, payload))

    patched_exif_seg = _patch_source_exif_segment(src_segs, extra_exif_payload)

    out = bytearray(b"\xff\xd8")
    emitted_exif = False

    for marker, payload in tgt_segs:
        if marker == 0xE0:
            out += _emit_segment(marker, payload)

    if patched_exif_seg is not None:
        out += patched_exif_seg
        emitted_exif = True
    else:
        for marker, payload in carry:
            if marker == 0xE1 and payload[:6] == b"Exif\x00\x00":
                out += _emit_segment(marker, payload)
                emitted_exif = True
                break

    for marker, payload in carry:
        if marker == 0xE1 and emitted_exif and payload[:6] == b"Exif\x00\x00":
            continue
        if marker == 0xE0:
            continue
        out += _emit_segment(marker, payload)

    for marker, payload in tgt_segs:
        if marker == 0xE0:
            continue
        if marker in _JPEG_METADATA_MARKERS and marker != 0xE1:
            continue
        if marker == 0xE1 and emitted_exif:
            continue
        out += _emit_segment(marker, payload)

    out += tgt_scan
    return bytes(out)


def _inject_jpeg_metadata(
    jpeg_bytes: bytes, meta: dict, source_path: str | None = None,
) -> tuple[bytes, str | None]:
    """Embed structured provenance JSON into a JPEG, preserving every metadata
    segment from the source image. Returns (new_bytes, error_str_or_None)."""
    payload = json.dumps(meta, ensure_ascii=False, separators=(",", ":"))
    if len(payload.encode("utf-8")) > 60000:
        payload = payload[:58000]

    try:
        if source_path is not None and Path(source_path).is_file():
            merged = _merge_jpeg_segments(source_path, jpeg_bytes, payload)
            return merged, None
        from io import BytesIO
        with Image.open(BytesIO(jpeg_bytes)) as im:
            exif = im.getexif()
            exif[270] = payload
            exif[305] = f"{meta.get('software', 'Bipod')} ({meta.get('backend', '')})"
            out = BytesIO()
            save_kwargs = {"format": "JPEG", "quality": "keep"}
            if exif:
                save_kwargs["exif"] = exif.tobytes()
            icc = getattr(im, "info", {}).get("icc_profile")
            if icc:
                save_kwargs["icc_profile"] = icc
            im.save(out, **save_kwargs)
            return out.getvalue(), None
    except Exception as exc:
        return jpeg_bytes, f"{type(exc).__name__}: {exc}"


def write_sorted_image(
    src_path: str,
    dest_path: str,
    categories: list[str],
    tz_spec: str | None,
    forensics_cfg: dict,
    fcfg: StandaloneForensicConfig | None,
    img_bgr,
    backend_name: str,
    model_path: str,
    origin: dict,
    detection_meta: dict | None = None,
    src_exif: dict | None = None,
) -> dict:
    """
    Write the sorted output. When watermark is enabled, re-encode with the
    watermark. Otherwise copy bytes losslessly. Then merge source EXIF/GPS/
    XMP/IPTC/ICC and embed our JSON provenance (ImageDescription). Finally
    optionally hash the result.

    `src_exif` may be pre-supplied by the caller (from load_and_validate_image)
    to avoid re-opening the source file.
    """
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    enabled = bool(forensics_cfg.get("enabled", False))
    sort_enabled = enabled and bool(forensics_cfg.get("sort_enabled", False))
    want_meta = sort_enabled and bool(
        forensics_cfg.get("jpeg_metadata_enabled",
                          forensics_cfg.get("embed_container_metadata", True))
    )
    want_hash = sort_enabled and bool(
        forensics_cfg.get("sha256_snapshot_enabled",
                          forensics_cfg.get("sha256_enabled", True))
    )
    want_watermark = bool(fcfg is not None and fcfg.watermark_enabled)

    try:
        src_creation_time = datetime.fromtimestamp(
            os.path.getmtime(src_path), _resolve_tzinfo(tz_spec)
        ).isoformat(timespec="seconds")
    except Exception:
        src_creation_time = "unknown"

    stamp = _now_stamped(tz_spec).isoformat(timespec="seconds")
    src_sha = ""
    if want_hash:
        try:
            src_sha = sha256_file(src_path)
        except Exception:
            src_sha = ""

    if src_exif is None:
        src_exif = _read_source_exif(src_path)
    dm = dict(detection_meta or {})
    if img_bgr is not None and hasattr(img_bgr, "shape"):
        dm.setdefault("snapshot_dimensions", f"{img_bgr.shape[1]}x{img_bgr.shape[0]}")
    if backend_name:
        dm.setdefault("device", "AUTO")
        dm.setdefault("precision", "fp16" if "fp16" in model_path.lower() else "unknown")

    meta = _build_sort_meta(
        src_path, dest_path, categories, stamp, tz_spec, origin,
        backend_name, model_path, src_creation_time,
        src_exif=src_exif,
        detection_meta=dm,
    )

    watermarked = False
    metadata_embedded = False
    metadata_error: str | None = None

    if want_watermark and img_bgr is not None:
        try:
            wm_img = _apply_watermark_bgr(img_bgr, meta, fcfg)
            q = fcfg.jpeg_quality if fcfg is not None else 92
            ok, buf = cv2.imencode(".jpg", wm_img, [cv2.IMWRITE_JPEG_QUALITY, q])
            if not ok:
                raise RuntimeError("cv2.imencode failed")
            with open(dest_path, "wb") as f:
                f.write(buf.tobytes())
            watermarked = True
            if Path(dest_path).suffix.lower() not in JPEG_EXTENSIONS:
                new_dest = os.path.splitext(dest_path)[0] + ".jpg"
                os.replace(dest_path, new_dest)
                dest_path = new_dest
        except Exception as exc:
            print(f"\n[watermark-warn] {src_path}: {exc}", file=sys.stderr)
            shutil.copy2(src_path, dest_path)
    else:
        shutil.copy2(src_path, dest_path)

    if want_meta and Path(dest_path).suffix.lower() in JPEG_EXTENSIONS:
        try:
            raw_bytes = Path(dest_path).read_bytes()
            injected, err = _inject_jpeg_metadata(raw_bytes, meta, source_path=src_path)
            if err:
                metadata_error = err
                print(f"\n[metadata-warn] {dest_path}: {err}", file=sys.stderr)
            if injected != raw_bytes:
                tmp = dest_path + ".meta.tmp"
                with open(tmp, "wb") as f:
                    f.write(injected)
                os.replace(tmp, dest_path)
                metadata_embedded = True
        except Exception as exc:
            metadata_error = f"{type(exc).__name__}: {exc}"
            print(f"\n[metadata-warn] {dest_path}: {exc}", file=sys.stderr)
            try:
                if os.path.exists(dest_path + ".meta.tmp"):
                    os.remove(dest_path + ".meta.tmp")
            except OSError:
                pass

    dest_sha = ""
    if want_hash:
        try:
            # Perf #3: hash what we already have in memory rather than re-reading
            if metadata_embedded or watermarked:
                dest_sha = hashlib.sha256(injected).hexdigest()
            elif not watermarked and not metadata_embedded and src_sha:
                # Verbatim copy — dest bytes identical to source bytes
                dest_sha = src_sha
            else:
                dest_sha = sha256_file(dest_path)
        except Exception:
            dest_sha = ""

    return {
        "dest_path": dest_path,
        "src_sha256": src_sha,
        "dest_sha256": dest_sha,
        "watermarked": watermarked,
        "metadata_embedded": metadata_embedded,
        "metadata_error": metadata_error,
        "stamp": stamp,
        "src_creation_time": src_creation_time,
        "src_exif": src_exif,
    }


# ---------------------------------------------------------------------------
# Video forensic provenance, watermarking, and snapshot export helpers
# ---------------------------------------------------------------------------


@dataclass
class ForensicConfig:
    enabled: bool = True
    videos_enabled: bool = True
    snapshots_enabled: bool = True
    watermark_enabled: bool = False
    watermark_position: str = "bottom_left"
    watermark_compact: str | bool = "auto"
    watermark_transparency: float = 0.85
    jpeg_quality: int = 90
    jpeg_metadata_enabled: bool = True
    processor_metadata_enabled: bool = True
    snapshot_hash_enabled: bool = True
    source_video_hash_enabled: bool = False
    write_sidecar: bool = True
    origin: dict[str, str] = field(default_factory=dict)


@dataclass
class VideoProvenance:
    source_creation_time: str = ""
    source_creation_time_utc: str = ""
    source_creation_source: str = "filesystem"
    source_video_sha256: str = ""
    extra: dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {
            "source_creation_time": self.source_creation_time,
            "source_creation_time_utc": self.source_creation_time_utc,
            "source_creation_source": self.source_creation_source,
            "source_video_sha256": self.source_video_sha256,
            **self.extra,
        }


def safe_component(value: str, max_len: int = 100) -> str:
    value = re.sub(r"[^A-Za-z0-9_+-]+", "_", value).strip("_+")
    return (value or "unknown")[:max_len]


def collect_processor_context(
    backend_name: str,
    model_path: str,
    device: str | None = None,
    tile_size: int | None = None,
    max_edge: int | None = None,
    mode: str | None = None,
    model_info: dict | None = None,
    default_device: str = "AUTO",
) -> dict[str, str]:
    try:
        user = getpass.getuser()
    except Exception:
        user = os.environ.get("USER", "")
    now_local = datetime.now().astimezone()
    info = model_info or {}
    return {
        "processor_hostname": socket.gethostname(),
        "processor_fqdn": socket.getfqdn(),
        "processor_username": user,
        "processor_system": platform.system(),
        "processor_release": platform.release(),
        "processor_machine": platform.machine(),
        "processor_python": platform.python_version(),
        "processing_timezone": str(now_local.tzinfo or ""),
        "backend": info.get("backend", backend_name),
        "device": str(device or default_device),
        "model": info.get("model", os.path.basename(model_path)),
        "precision": str(info.get("precision", "unknown")),
        "model_input_size": str(info.get("model_input_size", f"{tile_size}x{tile_size}" if tile_size else "unknown")),
        "mode": str(mode or ""),
        "max_edge": str(max_edge or ""),
    }


def make_event_id(prefix: str, track_id: int, class_name: str) -> str:
    import time
    raw = f"{prefix}:{track_id}:{class_name}:{time.monotonic_ns()}"
    # blake2b is ~3x faster than sha1 for short inputs; same uniqueness
    digest = hashlib.blake2b(raw.encode("utf-8"), digest_size=6).hexdigest()
    return f"evt_{safe_component(prefix, 32)}_t{track_id}_{digest}"


def build_video_provenance(
    container,
    stream,
    video_path: str,
    video_rel: str,
    duration_sec: float | None,
    hash_source_video: bool = False,
) -> VideoProvenance:
    creation_dt: datetime | None = None
    source = "filesystem"

    meta_tags = getattr(container, "metadata", None) or {}
    stream_tags = getattr(stream, "metadata", None) or {}
    raw_ts = (
        meta_tags.get("creation_time")
        or stream_tags.get("creation_time")
        or ""
    )
    if isinstance(raw_ts, str) and raw_ts.strip():
        try:
            creation_dt = datetime.fromisoformat(raw_ts.strip().replace("Z", "+00:00"))
            if creation_dt.tzinfo is None:
                creation_dt = creation_dt.replace(tzinfo=timezone.utc)
            source = "container_metadata"
        except Exception:
            creation_dt = None

    if creation_dt is None:
        try:
            mtime = os.path.getmtime(video_path)
            creation_dt = datetime.fromtimestamp(mtime).astimezone()
            source = "filesystem_mtime"
        except Exception:
            creation_dt = datetime.now().astimezone()

    local_dt = creation_dt.astimezone()
    utc_dt = creation_dt.astimezone(timezone.utc)
    video_sha = sha256_file(video_path) if hash_source_video else ""

    return VideoProvenance(
        source_creation_time=local_dt.isoformat(timespec="seconds"),
        source_creation_time_utc=utc_dt.isoformat(timespec="seconds"),
        source_creation_source=source,
        source_video_sha256=video_sha,
        extra={
            "video_path": video_path,
            "video_rel": video_rel,
            "duration_sec": round(duration_sec, 3) if duration_sec is not None else None,
        },
    )


def build_snapshot_provenance(
    event_id: str,
    video_prov: VideoProvenance,
    processor_ctx: dict[str, str],
    detection_class: str,
    track_id: int,
    confidence: float,
    detection_timestamp_sec: float,
    snapshot_shape: tuple[int, ...],
) -> dict[str, object]:
    now_local = datetime.now().astimezone()
    h, w = snapshot_shape[:2] if len(snapshot_shape) >= 2 else (0, 0)
    return {
        "event_id": event_id,
        "source_creation_time": video_prov.source_creation_time,
        "source_creation_time_utc": video_prov.source_creation_time_utc,
        "source_creation_source": video_prov.source_creation_source,
        "source_video_sha256": video_prov.source_video_sha256,
        "detection_class": detection_class,
        "track_id": track_id,
        "confidence": round(float(confidence), 4),
        "detection_timestamp_sec": round(float(detection_timestamp_sec), 2),
        "detection_timestamp": f"{float(detection_timestamp_sec):.2f}s",
        "processing_timestamp": now_local.isoformat(timespec="seconds"),
        "processing_timezone": processor_ctx.get("processing_timezone", str(now_local.tzinfo or "")),
        "snapshot_dimensions": f"{w}x{h}",
        "snapshot_sha256": "",
        "backend": processor_ctx.get("backend", ""),
        "model": processor_ctx.get("model", ""),
        "precision": processor_ctx.get("precision", ""),
        "model_input_size": processor_ctx.get("model_input_size", ""),
        "processor_hostname": processor_ctx.get("processor_hostname", ""),
        "processor_username": processor_ctx.get("processor_username", ""),
        "processor_system": processor_ctx.get("processor_system", ""),
    }


def _render_snapshot_watermark(
    crop_bgr: np.ndarray,
    provenance: dict[str, object],
    config: ForensicConfig,
) -> np.ndarray:
    alpha = max(0.0, min(1.0, float(config.watermark_transparency)))
    if alpha <= 0.0 or crop_bgr is None or crop_bgr.size == 0:
        return crop_bgr

    h, w = crop_bgr.shape[:2]
    if config.watermark_compact == "auto":
        compact = min(w, h) < 240
    else:
        compact = bool(config.watermark_compact)

    cls_name = str(provenance.get("detection_class", ""))
    conf_val = provenance.get("confidence", "")
    ts_val = provenance.get("detection_timestamp", "")
    tid_val = provenance.get("track_id", "")

    if compact:
        lines = [f"{cls_name} t{tid_val} ({conf_val})", f"@ {ts_val}"]
    else:
        lines = [
            f"Bipod | {cls_name} (t{tid_val}) conf={conf_val}",
            f"t={ts_val} | {provenance.get('event_id', '')}",
        ]
    lines = [ln.strip() for ln in lines if ln.strip()]
    if not lines:
        return crop_bgr

    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    overlay = Image.new("RGBA", pil_img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    font = ImageFont.load_default()

    pad_x, pad_y, gap = 6, 4, 2
    items = []
    max_w = 0
    total_h = 0
    for ln in lines:
        bbox = draw.textbbox((0, 0), ln, font=font)
        lw = max(1, bbox[2] - bbox[0])
        lh = max(10, bbox[3] - bbox[1])
        items.append((ln, lw, lh))
        max_w = max(max_w, lw)
        total_h += lh
    total_h += gap * max(0, len(items) - 1)

    box_w = min(max(1, w - 4), max_w + pad_x * 2)
    box_h = min(max(1, h - 4), total_h + pad_y * 2)
    margin = 4

    pos = (config.watermark_position or "bottom_left").lower()
    if pos == "top_left":
        x0, y0 = margin, margin
    elif pos == "top_right":
        x0, y0 = max(margin, w - box_w - margin), margin
    elif pos == "bottom_right":
        x0, y0 = max(margin, w - box_w - margin), max(margin, h - box_h - margin)
    else:
        x0, y0 = margin, max(margin, h - box_h - margin)

    draw.rectangle(
        [x0, y0, min(w, x0 + box_w), min(h, y0 + box_h)],
        fill=(15, 18, 22, int(round(alpha * 190))),
    )
    cur_y = y0 + pad_y
    for ln, _lw, lh in items:
        if cur_y + lh > y0 + box_h:
            break
        draw.text((x0 + pad_x, cur_y), ln, fill=(245, 248, 250, 255), font=font)
        cur_y += lh + gap

    out = Image.alpha_composite(pil_img.convert("RGBA"), overlay).convert("RGB")
    return cv2.cvtColor(np.array(out), cv2.COLOR_RGB2BGR)


def export_forensic_snapshot(
    snapshot_dir: str,
    filename: str,
    crop_bgr: np.ndarray,
    provenance: dict[str, object],
    config: ForensicConfig,
    subject_box_in_crop=None,
    logger=None,
) -> tuple[bool, str, dict[str, object]]:
    out_img = crop_bgr
    if config.watermark_enabled:
        out_img = _render_snapshot_watermark(crop_bgr, provenance, config)

    out_path = Path(snapshot_dir) / filename
    tmp_path = Path(snapshot_dir) / f".{filename}.tmp"
    quality = max(1, min(100, int(config.jpeg_quality)))

    ok, buf = cv2.imencode(".jpg", out_img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        if logger:
            logger(f"[WARNING] Failed to encode snapshot {out_path}")
        return False, "", provenance

    jpeg_bytes = buf.tobytes()
    if config.jpeg_metadata_enabled:
        try:
            desc = json.dumps(provenance, ensure_ascii=False, separators=(",", ":"))
            with Image.open(BytesIO(jpeg_bytes)) as im:
                exif = im.getexif()
                exif[270] = desc[:60000]
                exif[305] = f"Bipod ({provenance.get('backend', '')})"
                bio = BytesIO()
                im.save(bio, format="JPEG", quality="keep", exif=exif.tobytes())
                jpeg_bytes = bio.getvalue()
        except Exception as exc:
            if logger:
                logger(f"[WARNING] Snapshot EXIF write skipped for {filename}: {exc}")

    tmp_path.write_bytes(jpeg_bytes)
    os.replace(tmp_path, out_path)

    # Perf #7: hash the in-memory bytes rather than re-reading from disk
    snap_sha = hashlib.sha256(jpeg_bytes).hexdigest() if config.snapshot_hash_enabled else ""
    h, w = out_img.shape[:2] if len(out_img.shape) >= 2 else (0, 0)
    updated_prov = dict(provenance)
    updated_prov["snapshot_sha256"] = snap_sha
    updated_prov["snapshot_dimensions"] = f"{w}x{h}"
    return True, snap_sha, updated_prov


def write_jpeg_sidecar(
    jpeg_path: str,
    provenance: dict[str, object],
    extra_fields: dict[str, object] | None = None,
    logger=None,
) -> None:
    try:
        sidecar_path = Path(f"{jpeg_path}.json")
        payload = {
            **provenance,
            **(extra_fields or {}),
        }
        sidecar_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    except Exception as exc:
        if logger:
            logger(f"[WARNING] Failed writing sidecar for {jpeg_path}: {exc}")
