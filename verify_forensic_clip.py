#!/usr/bin/env python3
"""
Verify a Bipod event .mp4 clip against its .forensic.json sidecar manifest.

===========================================================================
ADDENDUM & USER GUIDE
===========================================================================
Addendum:
  - Added a top-level operator/auditor guide explaining verification modes,
    exit codes, and key resolution order.
  - Preserved sidecar auto-discovery and optional explicit `--sidecar` override.
  - Delegates cryptographic/digest verification to `bipod_forensic.py`
    (or whatever module is passed via `--forensics-py`).

Sidecar auto-discovery order:
  1. `<name>.forensic.json`   (e.g. clip.mp4.forensic.json)
       -> what bipod_forensic.process_video_with_forensics() actually writes
  2. `<stem>.forensic.json`   (e.g. clip.forensic.json)
       -> legacy / alternate form

Key resolution order for `--key`:
  * If `--key` points at an existing file, the first stripped line is used.
  * Otherwise `--key` is treated as a literal secret string.
  * If `--key` is omitted, `resolve_signing_secret()` in bipod_forensic.py
    reads the `BIPOD_FORENSIC_HMAC_KEY` environment variable.

Quick Usage Guide:
  1. Verify using BIPOD_FORENSIC_HMAC_KEY from the environment:
       BIPOD_FORENSIC_HMAC_KEY="your-secret" python3 verify_forensic_clip.py clip.mp4

  2. Verify with an explicit sidecar manifest and key file:
       python3 verify_forensic_clip.py clip.mp4 \
         --sidecar clip.forensic.json \
         --key /etc/bipod/forensic.key

  3. Verify against a custom forensic module path:
       python3 verify_forensic_clip.py clip.mp4 --forensics-py /opt/bipod/bipod_forensic.py

Exit Codes:
  0  -> PASS: File SHA-256 and manifest/HMAC checks succeeded.
  1  -> FAIL: Integrity mismatch, missing/invalid signature, or key required.
  2  -> ERROR: Missing input file, missing sidecar, or malformed JSON.
===========================================================================
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path


def _load_forensics(forensics_path: Path):
    spec = importlib.util.spec_from_file_location("bipod_forensics_verify", str(forensics_path))
    if not spec or not spec.loader:
        raise RuntimeError(f"Could not load spec from {forensics_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _resolve_sidecar(video_path: Path, explicit_sidecar: str | None) -> Path:
    if explicit_sidecar:
        return Path(explicit_sidecar).expanduser().resolve()
    # Primary: what process_video_with_forensics() actually writes.
    cand_name = video_path.with_name(f"{video_path.name}.forensic.json")
    if cand_name.exists():
        return cand_name
    # Fallback: legacy <stem>.forensic.json form.
    return video_path.with_name(f"{video_path.stem}.forensic.json")


def _resolve_key_arg(raw: str | None) -> str | None:
    """Resolve --key: treat as file path if it exists, else as literal secret."""
    if not raw:
        return None
    candidate = Path(raw).expanduser()
    try:
        if candidate.is_file():
            first = candidate.read_text(encoding="utf-8").splitlines()
            if first:
                val = first[0].strip()
                return val or None
    except OSError:
        pass
    return raw


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Verify .mp4 integrity against .forensic.json"
    )
    parser.add_argument("video", help="Path to exported .mp4 video file")
    parser.add_argument("--sidecar", default=None, help="Optional path to .forensic.json file")
    parser.add_argument(
        "--forensics-py",
        default="bipod_forensic.py",
        help="Path to the Bipod forensic module (default: bipod_forensic.py)",
    )
    parser.add_argument(
        "--key",
        default=None,
        help="Optional explicit secret or path to a file whose first line is the secret",
    )
    args = parser.parse_args()

    video_path = Path(args.video).expanduser().resolve()
    forensics_path = Path(args.forensics_py).expanduser().resolve()
    if not video_path.is_file():
        print(f"[FAIL] Video not found: {video_path}", file=sys.stderr)
        return 2
    if not forensics_path.is_file():
        print(f"[FAIL] Forensic module not found: {forensics_path}", file=sys.stderr)
        return 2

    sidecar_path = _resolve_sidecar(video_path, args.sidecar)
    if not sidecar_path.is_file():
        print(f"[FAIL] Sidecar manifest not found: {sidecar_path}", file=sys.stderr)
        return 2

    try:
        manifest = json.loads(sidecar_path.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"[FAIL] Invalid JSON in {sidecar_path}: {exc}", file=sys.stderr)
        return 2

    fmod = _load_forensics(forensics_path)

    # Resolve the signing secret according to the documented order:
    #   explicit --key (literal or file) -> env var (handled inside bipod_forensic).
    explicit_secret = _resolve_key_arg(args.key)
    signing_secret = explicit_secret
    if signing_secret is None and hasattr(fmod, "resolve_signing_secret"):
        try:
            signing_secret = fmod.resolve_signing_secret(
                None, env_var=getattr(fmod, "BIPOD_FORENSIC_HMAC_KEY", "BIPOD_FORENSIC_HMAC_KEY")
            )
        except Exception:
            signing_secret = None

    # Prefer the module's native verifier (bipod_forensic.verify_video_evidence).
    if hasattr(fmod, "verify_video_evidence"):
        ok, status = fmod.verify_video_evidence(
            str(video_path),
            sidecar_path=str(sidecar_path),
            signing_secret=signing_secret,
        )
    elif hasattr(fmod, "verify_forensic_manifest"):
        # Alternate forensics.py-style API.
        ok, status = fmod.verify_forensic_manifest(
            manifest=manifest,
            file_path=str(video_path),
            signing_secret=signing_secret,
        )
    else:
        print(
            f"[FAIL] {forensics_path} exposes neither verify_video_evidence "
            f"nor verify_forensic_manifest",
            file=sys.stderr,
        )
        return 2

    # Report using the real manifest keys emitted by bipod_forensic.py.
    origin = manifest.get("origin") or {}
    det_sum = manifest.get("detection_summary") or {}
    event_id = manifest.get("event_id") or det_sum.get("event_id") or "-"
    primary_class = det_sum.get("primary_class") or "-"
    camera = det_sum.get("camera") or origin.get("camera") or "-"
    sig_alg = manifest.get("hmac_alg") or ("HMAC-SHA256" if manifest.get("hmac_signed") else "unsigned")

    print(f"Video:      {video_path}")
    print(f"Sidecar:    {sidecar_path}")
    print(f"Event/Class:{event_id} / {primary_class}")
    print(
        f"Origin:     site={origin.get('site') or '-'} "
        f"host={origin.get('host') or origin.get('hostname') or '-'} "
        f"cam={camera}"
    )
    print(f"Algorithm:  {sig_alg}")
    print(f"Result:     {'PASS' if ok else 'FAIL'} — {status}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
