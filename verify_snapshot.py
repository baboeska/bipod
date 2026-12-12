#!/usr/bin/env python3
"""
Verify a Bipod JPEG snapshot against its embedded forensic metadata
and (optionally) against an external ledger SHA-256.

What this verifies:
  * The file is a valid JPEG.
  * Bipod EXIF/XMP provenance is present.
  * The recomputed SHA-256 matches the embedded <bipod:SnapshotSHA256>.
  * If --expected-sha256 is supplied, the recomputed hash matches it too.
  * If --require-capture is supplied, the ESP32 capture-provenance block
    (bipod-capture namespace) must be present and must not report
    TamperState=stolen.

Where to get --expected-sha256:
  * bipod-image.py   → sorted_ledger.csv, column `dest_sha256`
  * bipod-video.py   → events.csv, column `snapshot_sha256`
  * bipod-live.py    → SQLite `events.objects` tail (after `| sha256=`) or
                       the `.protect` sidecar if you write one

Quick usage:
  # Verify integrity only (uses embedded hash if present)
  python verify_bipod_snapshot.py C:\\Sorted\\person\\img.jpg

  # Verify against a ledger hash
  python verify_bipod_snapshot.py C:\\Sorted\\person\\img.jpg \\
      --expected-sha256 3b1f2c...

  # Require the ESP32 capture-provenance block to be present
  python verify_bipod_snapshot.py C:\\Sorted\\person\\img.jpg --require-capture

  # Print all extracted metadata
  python verify_bipod_snapshot.py C:\\Sorted\\person\\img.jpg --print-metadata

  # Batch-verify a whole tree, cross-check against a ledger CSV
  python verify_bipod_snapshot.py --ledger sorted_ledger.csv C:\\Sorted

Exit codes:
  0  PASS: file intact, metadata present, all hashes match.
  1  FAIL: hash mismatch or no Bipod metadata in the file.
  2  ERROR: file missing, unreadable, or bad CLI arguments.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

try:
    import bipod_forensic as fmod
except ImportError as exc:
    print(f"[FATAL] cannot import bipod_forensic: {exc}", file=sys.stderr)
    sys.exit(2)


JPEG_EXTENSIONS = {".jpg", ".jpeg"}


def _verify_one(
    path: Path,
    expected_sha: str | None,
    print_metadata: bool,
    require_capture: bool,
) -> int:
    ok, msg = fmod.verify_jpeg_snapshot(
        str(path),
        expected_sha256=expected_sha,
        require_capture=require_capture,
    )
    status = "PASS" if ok else "FAIL"
    print(f"[{status}] {path} — {msg}")
    if print_metadata:
        try:
            data = path.read_bytes()
            meta = fmod.extract_jpeg_metadata_bytes(data)
            if meta:
                print(json.dumps(meta, indent=2, sort_keys=True))
            cap = fmod.extract_capture_provenance(data)
            if cap:
                print("--- ESP32 capture provenance ---")
                print(json.dumps(cap, indent=2, sort_keys=True))
        except OSError as exc:
            print(f"        (could not re-read for metadata dump: {exc})")
    return 0 if ok else 1


def _load_ledger_hashes(ledger_path: Path) -> dict[str, str]:
    """
    Load a `dest_sha256` (or `snapshot_sha256`) → path map from a Bipod CSV.
    Accepts either sorted_ledger.csv or events.csv.
    """
    out: dict[str, str] = {}
    try:
        with ledger_path.open("r", newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                sha = (row.get("dest_sha256") or row.get("snapshot_sha256") or "").strip().lower()
                path_val = (row.get("dest_path") or row.get("snapshot_path") or "").strip()
                if sha and path_val:
                    out[path_val] = sha
    except OSError as exc:
        print(f"[FATAL] cannot read ledger {ledger_path}: {exc}", file=sys.stderr)
        sys.exit(2)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify Bipod JPEG snapshots (optionally against a ledger).",
    )
    parser.add_argument(
        "paths",
        nargs="+",
        help="JPEG file(s) or directory tree to verify",
    )
    parser.add_argument(
        "--expected-sha256",
        type=str,
        default=None,
        help="Expected SHA-256 for a single-file verification",
    )
    parser.add_argument(
        "--print-metadata",
        action="store_true",
        help="Print extracted XMP/EXIF (and ESP32 capture) metadata",
    )
    parser.add_argument(
        "--ledger",
        type=Path,
        default=None,
        help="CSV ledger (sorted_ledger.csv or events.csv) to cross-check hashes",
    )
    parser.add_argument(
        "--require-capture",
        action="store_true",
        help="Fail if the ESP32 capture-provenance block is missing",
    )
    args = parser.parse_args(argv)

    ledger: dict[str, str] = {}
    if args.ledger is not None:
        ledger = _load_ledger_hashes(args.ledger)

    exit_code = 0
    for raw in args.paths:
        p = Path(raw)
        if not p.exists():
            print(f"[ERROR] path does not exist: {p}", file=sys.stderr)
            exit_code = 2
            continue

        if p.is_dir():
            for jpg in sorted(
                f for f in p.rglob("*") if f.is_file() and f.suffix.lower() in JPEG_EXTENSIONS
            ):
                exp = ledger.get(str(jpg)) or ledger.get(str(jpg.resolve()))
                rc = _verify_one(jpg, exp, args.print_metadata, args.require_capture)
                if rc != 0:
                    exit_code = max(exit_code, rc)
        else:
            if p.suffix.lower() not in JPEG_EXTENSIONS:
                print(f"[SKIP] not a JPEG: {p}", file=sys.stderr)
                continue
            exp = args.expected_sha256
            if exp is None and ledger:
                exp = ledger.get(str(p)) or ledger.get(str(p.resolve()))
            rc = _verify_one(p, exp, args.print_metadata, args.require_capture)
            if rc != 0:
                exit_code = max(exit_code, rc)

    return exit_code


if __name__ == "__main__":
    sys.exit(main())
