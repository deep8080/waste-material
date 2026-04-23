"""
prepare_dataset.py
==================

Download the Kaggle ``mostafaabla/garbage-classification`` dataset via
``kagglehub`` and re-bucket its 12 classes into the 3 classes this project
uses: Organic (O) / Recyclable (R) / Hazardous (H).

Usage:
    pip install kagglehub pillow
    python scripts/prepare_dataset.py

Result:
    data/
    └── DATASET/
        ├── TRAIN/
        │   ├── O/   (biological)
        │   ├── R/   (cardboard, glass x3, metal, paper, plastic)
        │   └── H/   (battery)
        └── TEST/
            ├── O/
            ├── R/
            └── H/

The 12-class layout on Kaggle looks like::

    garbage_classification/
        battery/
        biological/
        brown-glass/
        cardboard/
        clothes/         <- skipped (doesn't fit any of our 3 bins)
        green-glass/
        metal/
        paper/
        plastic/
        shoes/           <- skipped
        trash/           <- skipped (ambiguous)
        white-glass/

The script copies a DETERMINISTIC random 85 / 15 split from each source
folder into TRAIN / TEST. Re-running is safe -- existing files are skipped.
"""

from __future__ import annotations

import hashlib
import random
import shutil
import sys
from pathlib import Path


# --- Class mapping -----------------------------------------------------------

# Source folder name  ->  destination bucket letter in data/DATASET/TRAIN/<X>
CLASS_MAP: dict[str, str] = {
    # Organic (GREEN bin)
    "biological": "O",
    # Recyclable (BLUE bin)
    "cardboard":  "R",
    "paper":      "R",
    "plastic":    "R",
    "metal":      "R",
    "brown-glass": "R",
    "green-glass": "R",
    "white-glass": "R",
    # Hazardous (RED bin)
    "battery":    "H",
    # Skip: clothes, shoes, trash.
}

# Fraction of images held out as TEST set.
TEST_FRACTION = 0.15
SEED = 42

IMG_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = PROJECT_ROOT / "data" / "DATASET"


def _stable_hash(name: str) -> int:
    """Deterministic hash so the same filename always lands in the same split."""
    return int(hashlib.md5(name.encode("utf-8")).hexdigest(), 16)


def _find_source_root(base: Path) -> Path:
    """kagglehub sometimes nests the dataset one folder deep.  Return the
    directory that actually contains the class sub-folders."""
    candidates = [base] + [p for p in base.iterdir() if p.is_dir()]
    for c in candidates:
        hits = sum(1 for name in CLASS_MAP if (c / name).is_dir())
        if hits >= 3:
            return c
    raise FileNotFoundError(
        f"Could not find the 12-class layout under {base}. Contents: "
        f"{[p.name for p in base.iterdir()]}"
    )


def _safe_copy(src: Path, dst: Path) -> bool:
    """Copy src -> dst if dst does not exist. Returns True if a new copy was
    performed (False if already present or invalid)."""
    if dst.exists() and dst.stat().st_size == src.stat().st_size:
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return True


def _rebucket(source_root: Path) -> dict[str, dict[str, int]]:
    """Copy every image into data/DATASET/{TRAIN,TEST}/{O,R,H}/ with a
    deterministic 85/15 split. Returns a per-class summary of counts."""
    counts: dict[str, dict[str, int]] = {
        "O": {"train": 0, "test": 0},
        "R": {"train": 0, "test": 0},
        "H": {"train": 0, "test": 0},
    }

    rng = random.Random(SEED)

    for folder_name, bucket in CLASS_MAP.items():
        src_dir = source_root / folder_name
        if not src_dir.is_dir():
            print(f"  [warn] missing source folder: {folder_name}")
            continue

        # Stable ordering -> reproducible test-set membership.
        files = sorted(
            p for p in src_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMG_EXTENSIONS
        )
        print(f"  {folder_name:12s} -> bucket {bucket}  ({len(files)} images)")

        for src in files:
            # Use a hash of the filename for deterministic split assignment.
            bucket_is_test = (_stable_hash(src.name) % 10_000) / 10_000 < TEST_FRACTION
            split = "TEST" if bucket_is_test else "TRAIN"

            # Prefix filename with source class so naming collisions are
            # impossible across sub-folders (e.g. cardboard -> recyclable).
            new_name = f"{folder_name}__{src.name}"
            dst = DATA_ROOT / split / bucket / new_name
            if _safe_copy(src, dst):
                counts[bucket][split.lower()] += 1
            else:
                counts[bucket][split.lower()] += 0  # already present

    # After copy, recount from disk so resumed runs report the true totals.
    for bucket in ("O", "R", "H"):
        for split in ("TRAIN", "TEST"):
            d = DATA_ROOT / split / bucket
            counts[bucket][split.lower()] = (
                sum(1 for f in d.glob("*") if f.suffix.lower() in IMG_EXTENSIONS)
                if d.exists()
                else 0
            )

    # Touch empty placeholders so image_dataset_from_directory never fails.
    for split in ("TRAIN", "TEST"):
        for bucket in ("O", "R", "H"):
            (DATA_ROOT / split / bucket).mkdir(parents=True, exist_ok=True)

    return counts


def _kagglehub_download_with_retry() -> Path:
    """Call ``kagglehub.dataset_download`` with a one-shot retry that clears
    any partially-downloaded or corrupted cache files before retrying."""
    import kagglehub

    dataset_id = "mostafaabla/garbage-classification"
    try:
        return Path(kagglehub.dataset_download(dataset_id))
    except (PermissionError, OSError) as exc:
        print(f"       [warn] download failed: {exc}")

    # Clean the cache directory kagglehub uses on Windows (and Linux/macOS).
    cache_root = Path.home() / ".cache" / "kagglehub" / "datasets" / "mostafaabla" / "garbage-classification"
    if cache_root.exists():
        print(f"       [recover] wiping cache: {cache_root}")
        shutil.rmtree(cache_root, ignore_errors=True)

    print("       [retry] re-downloading...")
    return Path(kagglehub.dataset_download(dataset_id))


def main() -> int:
    # Random seed so the split is reproducible across machines.
    random.seed(SEED)

    try:
        import kagglehub  # noqa: F401
    except ImportError:
        print("[error] kagglehub is not installed.")
        print("        Run: pip install kagglehub")
        return 1

    print("[1/3] Downloading mostafaabla/garbage-classification via kagglehub...")
    dataset_path = _kagglehub_download_with_retry()
    print(f"       cached at: {dataset_path}")

    print("[2/3] Locating 12-class folder layout...")
    source_root = _find_source_root(dataset_path)
    print(f"       source root: {source_root}")

    print(f"[3/3] Re-bucketing into {DATA_ROOT} (deterministic 85/15 split)...")
    counts = _rebucket(source_root)

    print("\nDone. Class distribution:")
    print(f"  {'class':<12}{'TRAIN':>8}{'TEST':>8}")
    grand_train = grand_test = 0
    for bucket in ("O", "R", "H"):
        t = counts[bucket]["train"]
        v = counts[bucket]["test"]
        grand_train += t
        grand_test += v
        name = {"O": "Organic", "R": "Recyclable", "H": "Hazardous"}[bucket]
        print(f"  {name:<12}{t:>8}{v:>8}")
    print(f"  {'TOTAL':<12}{grand_train:>8}{grand_test:>8}")

    # Sanity guard: minority class should have at least a few hundred training
    # images for MobileNetV2 feature-extraction to learn anything useful.
    min_train = min(counts[c]["train"] for c in ("O", "R", "H"))
    if min_train < 200:
        print(
            f"\n[warn] Smallest TRAIN class has only {min_train} images. "
            "Hazardous tends to be the rarest -- consider adding supplementary "
            "battery / e-waste data for better recall."
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
