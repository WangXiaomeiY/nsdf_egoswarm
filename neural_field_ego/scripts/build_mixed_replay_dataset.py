#!/home/wxm/miniconda3/envs/sdf/bin/python

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build a mixed-replay dataset by combining a base split with replayed hard-case samples.")
    parser.add_argument("--base-train-dir", type=Path, required=True)
    parser.add_argument("--base-val-dir", type=Path, required=True)
    parser.add_argument("--replay-train-dir", type=Path, required=True)
    parser.add_argument("--replay-val-dir", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--train-replay-factor", type=int, default=8)
    parser.add_argument("--val-replay-factor", type=int, default=4)
    parser.add_argument(
        "--copy-mode",
        choices=("symlink", "copy"),
        default="symlink",
        help="How to stage combined samples into the output dataset.",
    )
    return parser


def _sample_files(root: Path) -> list[Path]:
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
    base_dir: Path,
    replay_dir: Path,
    replay_factor: int,
    output_root: Path,
    copy_mode: str,
) -> dict[str, object]:
    out_dir = output_root / f"{split}_samples"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    base_files = _sample_files(base_dir)
    replay_files = _sample_files(replay_dir)
    staged_files: list[str] = []
    index = 0

    for source in base_files:
        dest = out_dir / f"sample_{index:05d}{source.suffix}"
        _stage_file(source, dest, copy_mode)
        staged_files.append(dest.name)
        index += 1

    replay_factor = max(0, int(replay_factor))
    for _ in range(replay_factor):
        for source in replay_files:
            dest = out_dir / f"sample_{index:05d}{source.suffix}"
            _stage_file(source, dest, copy_mode)
            staged_files.append(dest.name)
            index += 1

    metadata = {
        "split": split,
        "base_dir": str(base_dir),
        "replay_dir": str(replay_dir),
        "copy_mode": copy_mode,
        "base_sample_count": len(base_files),
        "replay_sample_count": len(replay_files),
        "replay_factor": replay_factor,
        "total_sample_count": len(staged_files),
        "staged_files": staged_files,
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def main() -> None:
    args = build_parser().parse_args()
    output_root = args.output_root.expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    train_meta = _build_split(
        split="train",
        base_dir=args.base_train_dir.expanduser().resolve(),
        replay_dir=args.replay_train_dir.expanduser().resolve(),
        replay_factor=args.train_replay_factor,
        output_root=output_root,
        copy_mode=args.copy_mode,
    )
    val_meta = _build_split(
        split="val",
        base_dir=args.base_val_dir.expanduser().resolve(),
        replay_dir=args.replay_val_dir.expanduser().resolve(),
        replay_factor=args.val_replay_factor,
        output_root=output_root,
        copy_mode=args.copy_mode,
    )

    summary = {
        "output_root": str(output_root),
        "train": train_meta,
        "val": val_meta,
    }
    (output_root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"built mixed replay dataset at {output_root} "
        f"train_total={train_meta['total_sample_count']} "
        f"val_total={val_meta['total_sample_count']}"
    )


if __name__ == "__main__":
    main()
