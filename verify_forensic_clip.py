#!/usr/bin/env python3
"""
Verify a Bipod event .mp4 clip against its .forensic.json sidecar manifest.

===========================================================================
ADDENDUM & USER GUIDE
===========================================================================
Addendum:
  - Added a top-level operator/auditor guide explaining verification modes,
    exit codes, and key resolution order.
  - Preserved sidecar auto-discovery (`<stem>.forensic.json` first, then
    `<name>.forensic.json`) and optional explicit `--sidecar` override.
  - Delegates cryptographic/digest verification directly to
    `verify_forensic_manifest(...)` in `forensics.py`.

Quick Usage Guide:
  1. Verify using BIPOD_FORENSIC_HMAC_KEY from the environment:
       BIPOD_FORENSIC_HMAC_KEY="your-secret" python3 verify_forensic_clip.py clip.mp4

  2. Verify with an explicit sidecar manifest and key file:
       python3 verify_forensic_clip.py clip.mp4 \
         --sidecar clip.forensic.json \
         --key /etc/bipod/forensic.key

  3. Verify against a custom forensics.py path:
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
    # Matches `<stem>.forensic.json` written by process_video_with_forensics
    cand1 = video_path.with_name(f"{video_path.stem}.forensic.json")
    if cand1.exists():
        return cand1
    # Fallback `<name>.forensic.json`
    return video_path.with_name(f"{video_path.name}.forensic.json")


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify .mp4 integrity against .forensic.json")
    parser.add_argument("video", help="Path to exported .mp4 video file")
    parser.add_argument("--sidecar", default=None, help="Optional path to .forensic.json file")
    parser.add_argument(
    "--forensics-py", default="bipod_forensic.py",
    help="Path to bipod_forensic.py",
    )
    parser.add_argument("--key", default=None, help="Optional explicit or file path to HMAC signing key")
    args = parser.parse_args()

    video_path = Path(args.video).expanduser().resolve()
    forensics_path = Path(args.forensics_py).expanduser().resolve()
    if not video_path.is_file():
        print(f"[FAIL] Video not found: {video_path}", file=sys.stderr)
        return 2
    if not forensics_path.is_file():
        print(f"[FAIL] forensics.py not found: {forensics_path}", file=sys.stderr)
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
    ok, status = fmod.verify_forensic_manifest(
        manifest=manifest,
        file_path=str(video_path),
        signing_secret=args.key,
    )

    origin = manifest.get("origin") or {}
    det = manifest.get("detection") or {}
    print(f"Video:      {video_path}")
    print(f"Sidecar:    {sidecar_path}")
    print(f"Event/Class:{det.get('event_id') or '-'} / {det.get('primary_class') or '-'}")
    print(f"Origin:     site={origin.get('site') or '-'} host={origin.get('host') or '-'} cam={origin.get('camera') or '-'}")
    print(f"Algorithm:  {manifest.get('signature_alg', 'unknown')}")
    print(f"Result:     {'PASS' if ok else 'FAIL'} — {status}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
