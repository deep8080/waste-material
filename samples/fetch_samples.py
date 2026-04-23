"""Download a handful of real waste images for quick testing of the web app.

It fetches the TrashNet dataset (~42 MB, MIT-licensed, hosted on GitHub) and
extracts a handful of representative images into ``samples/images/``.

All TrashNet classes (cardboard, glass, metal, paper, plastic) map to the
"Recyclable" label for this project's binary classifier. "trash" is kept as
"Other" reference.

For **Organic** samples, either:
  1. Take a phone photo of food scraps / leaves and save it to ``samples/images/``,
  2. Download the Kaggle dataset ``techsash/waste-classification-data`` (see
     ``samples/DATA_SOURCES.md``) — its ``DATASET/TEST/O/`` folder has
     thousands of organic images, or
  3. Use any image search for "banana peel" / "apple core" etc.

Run:
    python samples/fetch_samples.py
"""

from __future__ import annotations

import io
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "images"
CACHE_DIR = ROOT / ".cache"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)

ZIP_URL = "https://github.com/garythung/trashnet/raw/master/data/dataset-resized.zip"
ZIP_PATH = CACHE_DIR / "trashnet.zip"

SAMPLES_PER_CLASS = 2
CLASS_TO_LABEL = {
    "cardboard": "recyclable",
    "glass": "recyclable",
    "metal": "recyclable",
    "paper": "recyclable",
    "plastic": "recyclable",
    "trash": "other",
}


def _download(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 1_000_000:
        print(f"[cache] {dest.name} already present ({dest.stat().st_size/1e6:.1f} MB)")
        return

    print(f"[get ] {url}")
    print("        (~42 MB — this may take a moment)")
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 WasteClassifier/1.0"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        total = int(resp.headers.get("Content-Length", 0))
        chunk = 1 << 15
        downloaded = 0
        with open(dest, "wb") as fh:
            while True:
                data = resp.read(chunk)
                if not data:
                    break
                fh.write(data)
                downloaded += len(data)
                if total:
                    pct = downloaded * 100 / total
                    print(f"\r        {downloaded/1e6:6.1f} / {total/1e6:.1f} MB ({pct:5.1f}%)",
                          end="", flush=True)
    print()


def _extract_samples(zip_path: Path, out_dir: Path) -> int:
    saved = 0
    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
        for cls, label in CLASS_TO_LABEL.items():
            matches = [
                n for n in names
                if f"/{cls}/" in n and n.lower().endswith((".jpg", ".jpeg", ".png"))
            ]
            matches.sort()
            picks = matches[:SAMPLES_PER_CLASS]
            for i, member in enumerate(picks, start=1):
                ext = Path(member).suffix.lower()
                out_name = f"{label}__{cls}_{i:02d}{ext}"
                dest = out_dir / out_name
                if dest.exists():
                    print(f"  [keep] {out_name}")
                    saved += 1
                    continue
                with zf.open(member) as src, open(dest, "wb") as dst:
                    shutil.copyfileobj(src, dst)
                print(f"  [ok  ] {out_name}")
                saved += 1
    return saved


def main() -> int:
    print(f"Saving samples to: {OUT_DIR}\n")
    try:
        _download(ZIP_URL, ZIP_PATH)
    except Exception as exc:  # noqa: BLE001
        print(f"\n[error] Could not download TrashNet zip: {exc}")
        print("\nAlternative: see samples/DATA_SOURCES.md for manual options.")
        return 1

    n = _extract_samples(ZIP_PATH, OUT_DIR)
    print(f"\nDone. {n} sample images in {OUT_DIR}.")
    print("\nAll TrashNet items are RECYCLABLE. For ORGANIC samples, see")
    print("samples/DATA_SOURCES.md (Section 4) or just snap a phone photo of")
    print("a banana peel / apple core and drop it into the web UI.")
    print("\n-> Drag any file into http://localhost:5173/ to test the app.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
