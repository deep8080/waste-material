"""
prepare_underwater_dataset.py
==============================

Convert the Roboflow / YOLO underwater garbage dataset into class folders
for ``tf.keras.utils.image_dataset_from_directory``.

Expected layout (after you extract the Kaggle download), relative to the
folder that contains ``data.yaml`` and sibling ``train/``, ``valid/``,
``test/``:

    train/images/*.jpg
    train/labels/*.txt     # YOLO: ``class_id x y w h`` per line
    valid/images, valid/labels
    test/images, test/labels   (optional)

**Windows:** the upstream zip can hit ``MAX_PATH`` during extraction.
Extract to a short path (e.g. ``C:\\data\\uw``) or enable long paths, then
pass ``--source`` to this script.

Usage:
    python -m src.prepare_underwater_dataset --source "C:\\path\\to\\Underwater_garbage"
"""

from __future__ import annotations

import argparse
import shutil
from collections import Counter
from pathlib import Path

from src.underwater_classes import UNDERWATER_FOLDER_NAMES


def _majority_class(label_path: Path) -> int | None:
    if not label_path.is_file():
        return None
    ids: list[int] = []
    for line in label_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        try:
            ids.append(int(float(parts[0])))
        except (ValueError, IndexError):
            continue
    if not ids:
        return None
    return Counter(ids).most_common(1)[0][0]


def _copy_split(
    source_root: Path,
    split: str,
    dest_root: Path,
    *,
    dry_run: bool,
) -> tuple[int, int]:
    """Return (images_copied, images_skipped)."""
    img_dir = source_root / split / "images"
    lbl_dir = source_root / split / "labels"
    if not img_dir.is_dir():
        return 0, 0

    copied = 0
    skipped = 0
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    for img_path in sorted(img_dir.iterdir()):
        if not img_path.is_file():
            continue
        if img_path.suffix.lower() not in exts:
            continue
        stem = img_path.stem
        lbl_path = lbl_dir / f"{stem}.txt"
        cid = _majority_class(lbl_path)
        if cid is None or cid < 0 or cid >= len(UNDERWATER_FOLDER_NAMES):
            skipped += 1
            continue
        cls_name = UNDERWATER_FOLDER_NAMES[cid]
        out_dir = dest_root / split / cls_name
        dest = out_dir / img_path.name
        if dry_run:
            copied += 1
            continue
        out_dir.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            skipped += 1
            continue
        shutil.copy2(img_path, dest)
        copied += 1
    return copied, skipped


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare underwater dataset class folders.")
    ap.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Path to Underwater_garbage (contains data.yaml, train/, valid/, ...).",
    )
    ap.add_argument(
        "--dest",
        type=Path,
        default=None,
        help="Output root (default: project data/UNDERWATER_CLASSIFICATION).",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Print counts only; do not copy files.",
    )
    args = ap.parse_args()

    source = args.source.resolve()
    if args.dest is not None:
        dest = args.dest.resolve()
    else:
        from src.config_underwater import DATA_DIR as dest

    if not (source / "train" / "images").is_dir():
        raise SystemExit(
            f"Missing {source / 'train' / 'images'}. "
            "Pass the folder that contains train/images and train/labels."
        )

    total_copied = 0
    total_skip = 0
    for split in ("train", "valid", "test"):
        if not (source / split / "images").is_dir():
            continue
        c, s = _copy_split(source, split, dest, dry_run=args.dry_run)
        print(f"[prepare_underwater] {split}: copied={c} skipped={s}")
        total_copied += c
        total_skip += s
    print(
        f"[prepare_underwater] done -> {dest} "
        f"(total copied={total_copied}, skipped={total_skip}, dry_run={args.dry_run})"
    )


if __name__ == "__main__":
    main()
