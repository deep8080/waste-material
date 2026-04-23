"""
prepare_kaggle_garbage_dataset.py
==================================

Download `mostafaabla/garbage-classification` via **kagglehub** and lay out
images for this project's 3-class trainer::

    data/DATASET/TRAIN/{O,R,H}/
    data/DATASET/TEST/{O,R,H}/

Mapping (12 Kaggle folders -> 3 bins)
---------------------------------------
* **O (Organic)**   — biological
* **R (Recyclable)** — brown-glass, cardboard, clothes, green-glass, metal,
  paper, plastic (and typo folder ``plasic`` if present), shoes, white-glass
* **H (Hazardous)** — battery
* **skipped**       — ``trash`` (mixed / noisy; omit so the 3-way model stays clean)

Prerequisites
-------------
1. ``pip install kagglehub`` (also in ``requirements.txt``).
2. Kaggle API credentials (same as ``kaggle`` CLI)::

       Windows:  %USERPROFILE%\\.kaggle\\kaggle.json
       Linux:    ~/.kaggle/kaggle.json

   Create the file from Kaggle -> Account -> API -> Create New Token.

Run::

    python scripts/prepare_kaggle_garbage_dataset.py

Then train::

    python -m src.train
"""

from __future__ import annotations

import argparse
import os
import random
import shutil
import sys
from pathlib import Path

# Repo root (parent of scripts/)
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "data" / "DATASET"

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Normalise folder names: lower, strip, collapse separators
def _norm(name: str) -> str:
    return name.strip().lower().replace(" ", "-")


# Kaggle class folder -> project bucket ("O", "R", "H", or None to skip)
FOLDER_TO_BUCKET: dict[str, str | None] = {
    "biological": "O",
    "battery": "H",
    "brown-glass": "R",
    "cardboard": "R",
    "clothes": "R",
    "green-glass": "R",
    "metal": "R",
    "paper": "R",
    "plastic": "R",
    "plasic": "R",  # dataset typo seen in some mirrors
    "shoes": "R",
    "white-glass": "R",
    "trash": None,  # skip — hurts 3-class separation
}


def _find_image_class_roots(download_root: Path) -> dict[str, Path]:
    """Locate per-class directories: any folder with image files in *this* level."""
    by_name: dict[str, Path] = {}
    for dirpath, _dirnames, filenames in os.walk(download_root):
        path = Path(dirpath)
        n_imgs = sum(
            1 for f in filenames if Path(f).suffix.lower() in IMG_EXT
        )
        if n_imgs == 0:
            continue
        key = _norm(path.name)
        # If the same class name appears twice (nested dup), keep more images
        if key in by_name:
            prev = sum(
                1
                for f in by_name[key].iterdir()
                if f.is_file() and f.suffix.lower() in IMG_EXT
            )
            if prev >= n_imgs:
                continue
        by_name[key] = path

    if not by_name:
        raise FileNotFoundError(
            f"No image class folders found under {download_root}"
        )
    return by_name


def _collect_images(class_dir: Path) -> list[Path]:
    return sorted(
        f
        for f in class_dir.iterdir()
        if f.is_file() and f.suffix.lower() in IMG_EXT
    )


def prepare(
    download_root: Path,
    out_dir: Path,
    *,
    test_fraction: float,
    seed: int,
    dry_run: bool,
) -> None:
    found = _find_image_class_roots(download_root)
    print(f"[scan] Found {len(found)} class folders under {download_root}")

    train_root = out_dir / "TRAIN"
    test_root = out_dir / "TEST"
    if not dry_run:
        for split in (train_root, test_root):
            for bucket in ("O", "R", "H"):
                (split / bucket).mkdir(parents=True, exist_ok=True)

    stats: dict[str, int] = {"O": 0, "R": 0, "H": 0, "skipped": 0, "unknown": 0}
    rng = random.Random(seed)

    for folder_name, class_path in sorted(found.items()):
        bucket = FOLDER_TO_BUCKET.get(folder_name)
        if bucket is None:
            if folder_name in FOLDER_TO_BUCKET:
                print(f"  [skip] {folder_name}/ (configured skip)")
                stats["skipped"] += len(_collect_images(class_path))
            else:
                print(
                    f"  [warn] unknown folder {folder_name!r} at {class_path} — skipping"
                )
                stats["unknown"] += len(_collect_images(class_path))
            continue

        images = _collect_images(class_path)
        if not images:
            print(f"  [warn] {folder_name}/ empty")
            continue
        rng.shuffle(images)
        n_test = max(1, int(len(images) * test_fraction)) if len(images) >= 5 else 0
        if len(images) < 5:
            n_test = 0
        test_set = set(images[:n_test])
        train_set = [im for im in images if im not in test_set]

        def copy_many(paths: list[Path], dest_dir: Path) -> int:
            n = 0
            for src in paths:
                dest = dest_dir / f"{folder_name}__{src.name}"
                if dest.exists():
                    stem, suf = src.stem, src.suffix
                    dest = dest_dir / f"{folder_name}__{stem}_{n}{suf}"
                if not dry_run:
                    shutil.copy2(src, dest)
                n += 1
            return n

        nt = copy_many(list(test_set), test_root / bucket)
        ntr = copy_many(train_set, train_root / bucket)
        stats[bucket] += ntr + nt
        print(
            f"  [ok] {folder_name}/ -> {bucket}  "
            f"(train {ntr}, test {nt})"
        )

    print("\n[done] Summary (images copied):")
    for k in ("O", "R", "H"):
        print(f"       {k}: {stats[k]}")
    print(f"       skipped: {stats['skipped']}, unknown: {stats['unknown']}")
    print(f"\nOutput: {out_dir}")
    if dry_run:
        print("(dry-run: no files written)")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download Kaggle garbage-classification via kagglehub and "
        "prepare O/R/H folders for src.train."
    )
    parser.add_argument(
        "--dataset",
        default="mostafaabla/garbage-classification",
        help="Kaggle dataset slug for kagglehub",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT,
        help=f"Output DATASET root (default: {DEFAULT_OUT})",
    )
    parser.add_argument(
        "--test-fraction",
        type=float,
        default=0.15,
        help="Fraction per class for TEST (default 0.15)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only show what would be copied (after download)",
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=None,
        help="Use an existing extracted dataset path instead of downloading",
    )
    args = parser.parse_args()

    try:
        import kagglehub
    except ImportError:
        print("Install kagglehub:  pip install kagglehub", file=sys.stderr)
        return 1

    if args.source:
        src = args.source.resolve()
        if not src.exists():
            print(f"Source path does not exist: {src}", file=sys.stderr)
            return 1
    else:
        print(f"[kagglehub] downloading {args.dataset!r} …")
        src = Path(kagglehub.dataset_download(args.dataset))
        print(f"[kagglehub] path: {src}")

    if not args.dry_run and args.out.exists():
        # Fresh layout: remove old TRAIN/TEST to avoid duplicate mixes
        for sub in ("TRAIN", "TEST"):
            p = args.out / sub
            if p.exists():
                print(f"[clean] removing {p}")
                shutil.rmtree(p)

    prepare(
        src,
        args.out,
        test_fraction=args.test_fraction,
        seed=args.seed,
        dry_run=args.dry_run,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
