#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def validate_manifest(path: Path) -> list[str]:
    if not path.is_file():
        return [f"manifest not found: {path}"]

    data = json.loads(path.read_text(encoding="utf-8"))
    errors: list[str] = []

    if not bool(data.get("require_depth", False)):
        errors.append("require_depth is false")
    if not bool(data.get("require_plan_success", False)):
        errors.append("require_plan_success is false")
    if int(data.get("saved_frames", 0)) <= 0:
        errors.append("saved_frames <= 0")
    if int(data.get("saved_with_depth", 0)) <= 0:
        errors.append("saved_with_depth <= 0")
    if int(data.get("saved_with_depth", 0)) != int(data.get("saved_frames", 0)):
        errors.append("saved_with_depth != saved_frames")

    raw_dir = data.get("raw_dir")
    if not raw_dir:
        errors.append("raw_dir missing")
    else:
        raw_path = Path(raw_dir)
        if not raw_path.exists():
            errors.append(f"raw_dir missing on disk: {raw_path}")

    return errors


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate that recorded data manifests come from real depth-backed recordings.")
    parser.add_argument("manifest", nargs="+", help="One or more manifest.json paths to validate.")
    args = parser.parse_args()

    failed = False
    for manifest_arg in args.manifest:
        manifest_path = Path(manifest_arg).expanduser().resolve()
        errors = validate_manifest(manifest_path)
        if errors:
            failed = True
            print(f"[invalid] {manifest_path}")
            for error in errors:
                print(f"  - {error}")
        else:
            print(f"[ok] {manifest_path}")

    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
