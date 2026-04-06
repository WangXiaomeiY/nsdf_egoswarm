#!/home/wxm/miniconda3/envs/sdf/bin/python

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Aggregate sample files from multiple source directories into one pooled dataset."
    )
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--train-source-dir",
        type=Path,
        action="append",
        default=[],
        help="A train sample directory to pool. Can be provided multiple times.",
    )
    parser.add_argument(
        "--val-source-dir",
        type=Path,
        action="append",
        default=[],
        help="A val sample directory to pool. Can be provided multiple times.",
    )
    parser.add_argument(
        "--copy-mode",
        choices=("symlink", "copy"),
        default="symlink",
        help="How to stage pooled samples into the output dataset.",
    )
    return parser


def _sample_files(root: Path) -> list[Path]:
    if not root.is_dir():
        raise FileNotFoundError(f"Sample directory not found: {root}")
    files = sorted(path for path in root.iterdir() if path.suffix in {".pt", ".npz"})
    if not files:
        raise FileNotFoundError(f"No sample files found in {root}")
    return files


def _stage_file(source: Path, dest: Path, copy_mode: str) -> None:
    if dest.exists() or dest.is_symlink():
        dest.unlink()
    if copy_mode == "copy":
        shutil.copy2(source, dest)
        return
    dest.symlink_to(source.resolve())


def _build_split(
    split: str,
    source_dirs: list[Path],
    output_root: Path,
    copy_mode: str,
) -> dict[str, object]:
    out_dir = output_root / f"{split}_samples"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    staged_records: list[dict[str, object]] = []
    source_summaries: list[dict[str, object]] = []
    index = 0
    for source_dir in source_dirs:
        files = _sample_files(source_dir)
        source_summaries.append(
            {
                "source_dir": str(source_dir),
                "sample_count": len(files),
            }
        )
        for source in files:
            dest = out_dir / f"sample_{index:05d}{source.suffix}"
            _stage_file(source, dest, copy_mode)
            staged_records.append(
                {
                    "staged_name": dest.name,
                    "source_path": str(source.resolve()),
                }
            )
            index += 1

    metadata = {
        "split": split,
        "copy_mode": copy_mode,
        "source_dirs": [str(path) for path in source_dirs],
        "source_summaries": source_summaries,
        "total_sample_count": len(staged_records),
        "staged_records": staged_records,
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def main() -> None:
    args = build_parser().parse_args()
    output_root = args.output_root.expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    if not args.train_source_dir:
        raise ValueError("At least one --train-source-dir is required.")
    if not args.val_source_dir:
        raise ValueError("At least one --val-source-dir is required.")

    train_meta = _build_split(
        split="train",
        source_dirs=[path.expanduser().resolve() for path in args.train_source_dir],
        output_root=output_root,
        copy_mode=args.copy_mode,
    )
    val_meta = _build_split(
        split="val",
        source_dirs=[path.expanduser().resolve() for path in args.val_source_dir],
        output_root=output_root,
        copy_mode=args.copy_mode,
    )

    summary = {
        "output_root": str(output_root),
        "copy_mode": args.copy_mode,
        "train": train_meta,
        "val": val_meta,
    }
    (output_root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"built pooled dataset at {output_root} "
        f"train_total={train_meta['total_sample_count']} "
        f"val_total={val_meta['total_sample_count']}"
    )


if __name__ == "__main__":
    main()
