#!/usr/bin/env python3
"""
Verify a Bipod event .mp4 clip against its .forensic.json sidecar manifest.

===========================================================================
ADDENDUM & USER GUIDE
===========================================================================

Sidecar auto-discovery order:
  1. <name>.forensic.json
       Example:
         clip.mp4.forensic.json

  2. <stem>.forensic.json
       Example:
         clip.forensic.json

Key resolution order for --key:
  * If --key points to a file, the first line is used.
  * Otherwise --key is treated as a literal secret.
  * If omitted, bipod_forensic.resolve_signing_secret()
    will attempt to read BIPOD_FORENSIC_HMAC_KEY.

Quick Usage:

  Verify using environment variable:

    export BIPOD_FORENSIC_HMAC_KEY="my-secret"
    python3 verifybipodclip.py clip.mp4

  Verify using a key file:

    python3 verifybipodclip.py clip.mp4 \
        --key /etc/bipod/forensic.key

  Verify using a custom forensic module:

    python3 verifybipodclip.py clip.mp4 \
        --forensics-py /opt/bipod/bipod_forensic.py

Exit Codes:

  0 = PASS
  1 = FAIL
  2 = ERROR

===========================================================================
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path


def _load_forensics(forensics_path: Path):
    """
    Dynamically load the forensic module.

    Python 3.9 dataclasses require the module to be present
    in sys.modules before execution.
    """

    spec = importlib.util.spec_from_file_location(
        "bipod_forensics_verify",
        str(forensics_path),
    )

    if not spec or not spec.loader:
        raise RuntimeError(f"Could not load spec from {forensics_path}")

    mod = importlib.util.module_from_spec(spec)

    # Python 3.9 dataclass compatibility fix
    sys.modules[spec.name] = mod

    spec.loader.exec_module(mod)

    return mod


def _resolve_sidecar(video_path: Path, explicit_sidecar: str | None) -> Path:
    if explicit_sidecar:
        return Path(explicit_sidecar).expanduser().resolve()

    cand_name = video_path.with_name(
        f"{video_path.name}.forensic.json"
    )

    if cand_name.exists():
        return cand_name

    return video_path.with_name(
        f"{video_path.stem}.forensic.json"
    )


def _resolve_key_arg(raw: str | None) -> str | None:
    """
    Resolve --key:
      * existing file => first line
      * otherwise => literal secret
    """

    if not raw:
        return None

    candidate = Path(raw).expanduser()

    try:
        if candidate.is_file():
            lines = candidate.read_text(
                encoding="utf-8"
            ).splitlines()

            if lines:
                key = lines[0].strip()
                return key or None

    except OSError:
        pass

    return raw


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Verify .mp4 integrity against .forensic.json"
    )

    parser.add_argument(
        "video",
        help="Path to .mp4 file"
    )

    parser.add_argument(
        "--sidecar",
        default=None,
        help="Optional forensic manifest"
    )

    parser.add_argument(
        "--forensics-py",
        default="bipod_forensic.py",
        help="Path to forensic module"
    )

    parser.add_argument(
        "--key",
        default=None,
        help="Signing secret or path to file"
    )

    args = parser.parse_args()

    video_path = Path(args.video).expanduser().resolve()
    forensics_path = Path(args.forensics_py).expanduser().resolve()

    if not video_path.is_file():
        print(
            f"[FAIL] Video not found: {video_path}",
            file=sys.stderr,
        )
        return 2

    if not forensics_path.is_file():
        print(
            f"[FAIL] Forensic module not found: {forensics_path}",
            file=sys.stderr,
        )
        return 2

    sidecar_path = _resolve_sidecar(
        video_path,
        args.sidecar,
    )

    if not sidecar_path.is_file():
        print(
            f"[FAIL] Sidecar manifest not found: {sidecar_path}",
            file=sys.stderr,
        )
        return 2

    try:
        manifest = json.loads(
            sidecar_path.read_text(
                encoding="utf-8"
            )
        )

    except Exception as exc:
        print(
            f"[FAIL] Invalid JSON in {sidecar_path}: {exc}",
            file=sys.stderr,
        )
        return 2

    fmod = _load_forensics(forensics_path)

    explicit_secret = _resolve_key_arg(args.key)
    signing_secret = explicit_secret

    if signing_secret is None and hasattr(
        fmod,
        "resolve_signing_secret"
    ):
        try:
            signing_secret = fmod.resolve_signing_secret(
                None,
                env_var=getattr(
                    fmod,
                    "BIPOD_FORENSIC_HMAC_KEY",
                    "BIPOD_FORENSIC_HMAC_KEY",
                ),
            )
        except Exception:
            signing_secret = None

    if hasattr(fmod, "verify_video_evidence"):

        ok, status = fmod.verify_video_evidence(
            str(video_path),
            sidecar_path=str(sidecar_path),
            signing_secret=signing_secret,
        )

    elif hasattr(fmod, "verify_forensic_manifest"):

        ok, status = fmod.verify_forensic_manifest(
            manifest=manifest,
            file_path=str(video_path),
            signing_secret=signing_secret,
        )

    else:
        print(
            f"[FAIL] {forensics_path} exposes neither "
            f"verify_video_evidence nor "
            f"verify_forensic_manifest",
            file=sys.stderr,
        )
        return 2

    origin = manifest.get("origin") or {}
    det_sum = manifest.get("detection_summary") or {}

    event_id = (
        manifest.get("event_id")
        or det_sum.get("event_id")
        or "-"
    )

    primary_class = (
        det_sum.get("primary_class")
        or "-"
    )

    camera = (
        det_sum.get("camera")
        or origin.get("camera")
        or "-"
    )

    sig_alg = (
        manifest.get("hmac_alg")
        or (
            "HMAC-SHA256"
            if manifest.get("hmac_signed")
            else "unsigned"
        )
    )

    print(f"Video:      {video_path}")
    print(f"Sidecar:    {sidecar_path}")
    print(
        f"Event/Class:{event_id} / {primary_class}"
    )

    print(
        f"Origin:     "
        f"site={origin.get('site') or '-'} "
        f"host={origin.get('host') or origin.get('hostname') or '-'} "
        f"cam={camera}"
    )

    print(f"Algorithm:  {sig_alg}")

    print(
        f"Result:     "
        f"{'PASS' if ok else 'FAIL'} - {status}"
    )

    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
