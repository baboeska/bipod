#!/usr/bin/env python3
"""
Verify a Bipod JPEG snapshot against its embedded forensic metadata
and (optionally) against an external ledger SHA-256.

What this verifies:
  * The file is a valid JPEG.
  * Bipod EXIF/XMP provenance is present.
  * The recomputed SHA-256 matches the embedded <bipod:SnapshotSHA256>.
  * If --expected-sha256 is supplied, the recomputed hash matches it too.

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


def _verify_one(path: Path, expected_sha: str | None, print_metadata: bool) -> int:
    ok, msg = fmod.verify_jpeg_snapshot(str(path), expected_sha256=expected_sha)
    status = "PASS" if ok else "FAIL"
    print(f"[{status}] {path} — {msg}")
    if print_metadata:
        try:
            data = path.read_bytes()
            meta = fmod.extract_jpeg_metadata_bytes(data)
            if meta:
                print(json.dumps(meta, indent=2, sort_keys=True))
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
        with ledger_path.open("r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            # Resolve the two known column pairs
            sha_col = None
            path_col = None
            for cand in ("dest_sha256", "snapshot_sha256", "sha256", "source_sha256"):
                if cand in (reader.fieldnames or []):
                    sha_col = cand
                    break
            for cand in ("dest_path", "source_path", "snapshot_file", "path"):
                if cand in (reader.fieldnames or []):
                    path_col = cand
                    break
            if not sha_col or not path_col:
                return out
            for row in reader:
                sha = (row.get(sha_col) or "").strip().lower()
                path = (row.get(path_col) or "").strip()
                if sha and path:
                    out[path] = sha
    except OSError as exc:
        print(f"[WARN] could not read ledger {ledger_path}: {exc}", file=sys.stderr)
    return out


def _normalize_path(p: str) -> str:
    """Normalise for key comparison (case-insensitive on Windows)."""
    try:
        return str(Path(p).resolve())
    except Exception:
        return p


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Verify a Bipod JPEG snapshot against its embedded forensic metadata.",
    )
    parser.add_argument(
        "target",
        help="A single JPEG file, or a directory to scan recursively.",
    )
    parser.add_argument(
        "--expected-sha256", default=None,
        help="External SHA-256 to compare against (e.g. from sorted_ledger.csv).",
    )
    parser.add_argument(
        "--ledger", default=None,
        help="CSV ledger (sorted_ledger.csv or events.csv) to cross-check hashes.",
    )
    parser.add_argument(
        "--print-metadata", action="store_true",
        help="Dump all extracted XMP/EXIF fields as JSON.",
    )
    parser.add_argument(
        "--strict", action="store_true",
        help="In directory mode, fail (exit 1) if any file lacks --ledger hash.",
    )
    args = parser.parse_args()

    target = Path(args.target).expanduser().resolve()
    if not target.exists():
        print(f"[FAIL] Not found: {target}", file=sys.stderr)
        return 2

    # Build expected-hash map from a ledger, if given
    ledger_hashes: dict[str, str] = {}
    if args.ledger:
        ledger_path = Path(args.ledger).expanduser().resolve()
        if not ledger_path.is_file():
            print(f"[FAIL] Ledger not found: {ledger_path}", file=sys.stderr)
            return 2
        ledger_hashes = _load_ledger_hashes(ledger_path)
        if not ledger_hashes:
            print(
                f"[WARN] Ledger {ledger_path} contained no usable SHA-256 rows.",
                file=sys.stderr,
            )

    # Single-file mode
    if target.is_file():
        if target.suffix.lower() not in JPEG_EXTENSIONS:
            print(
                f"[FAIL] {target} is not a JPEG (.jpg / .jpeg). "
                f"This verifier checks JPEG snapshots only.",
                file=sys.stderr,
            )
            return 2
        expected = args.expected_sha256
        if not expected and ledger_hashes:
            expected = ledger_hashes.get(_normalize_path(str(target)))
        return _verify_one(target, expected, args.print_metadata)

    # Directory mode
    if not target.is_dir():
        print(f"[FAIL] Not a file or directory: {target}", file=sys.stderr)
        return 2

    files = sorted(
        p for p in target.rglob("*")
        if p.is_file() and p.suffix.lower() in JPEG_EXTENSIONS
    )
    if not files:
        print(f"[FAIL] No JPEG files found under {target}", file=sys.stderr)
        return 2

    fails = 0
    for p in files:
        expected = args.expected_sha256
        if not expected and ledger_hashes:
            expected = ledger_hashes.get(_normalize_path(str(p)))
            if not expected and args.strict:
                fails += 1
                print(f"[FAIL] {p} — no hash in ledger (strict mode)")
                continue
        fails += _verify_one(p, expected, args.print_metadata)

    print(
        f"\n{'PASS' if fails == 0 else 'FAIL'} — "
        f"{len(files) - fails}/{len(files)} files verified."
    )
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
