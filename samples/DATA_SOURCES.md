# Waste-Classification Test Data — Sources

A curated list of datasets and image sources you can use to test or retrain the classifier. Roughly ordered from **"plug-and-play"** to **"deeper research"**.

---

## 1. Primary Recommended Dataset

### Waste Classification Data (Organic vs Recyclable)
- **Source:** Kaggle — `techsash/waste-classification-data`
- **URL:** <https://www.kaggle.com/datasets/techsash/waste-classification-data>
- **Size:** ~225 MB · ~25 k images
- **Classes:** `O` (Organic), `R` (Recyclable)
- **Matches this project's labels exactly.**

Download with the Kaggle CLI:

```bash
pip install kaggle

# Put your kaggle.json in:
#   Windows : C:\Users\<you>\.kaggle\kaggle.json
#   Linux   : ~/.kaggle/kaggle.json

kaggle datasets download -d techsash/waste-classification-data
Expand-Archive .\waste-classification-data.zip -DestinationPath .\data    # PowerShell
# or: unzip waste-classification-data.zip -d data/                         # bash
```

---

## 2. Multi-Class Alternatives

### TrashNet (6 classes: cardboard, glass, metal, paper, plastic, trash)
- **GitHub:** <https://github.com/garythung/trashnet>
- **Direct download:** <https://github.com/garythung/trashnet/blob/master/data/dataset-resized.zip> (~53 MB)
- Good for upgrading this model from 2-class to 6-class.

### TACO — Trash Annotations in Context
- **URL:** <http://tacodataset.org/>
- **GitHub:** <https://github.com/pedropro/TACO>
- Bounding-box annotated, ideal if you later add a detector (YOLO/Faster R-CNN).

### Drinking-Waste Classification (Kaggle)
- `arkadiyhacks/drinking-waste-classification`
- **URL:** <https://www.kaggle.com/datasets/arkadiyhacks/drinking-waste-classification>
- 4 classes: Aluminium Cans, Glass bottles, PET bottles, HDPE Milk Bottles.

### Garbage Classification (Kaggle)
- `mostafaabla/garbage-classification`
- **URL:** <https://www.kaggle.com/datasets/mostafaabla/garbage-classification>
- 12 detailed classes (battery, biological, brown-glass, cardboard, clothes, …).

---

## 3. Marine / Underwater Debris (for the SDG-14 extension)

| Dataset | Link | Notes |
|---|---|---|
| **TrashCan 1.0** | <https://conservancy.umn.edu/handle/11299/214865> | 7.2 k underwater ROV images with masks |
| **DeepTrash** | <https://github.com/gautamtata/DeepPlastic> | Plastic in lakes/rivers |
| **J-EDI (JAMSTEC)** | <https://www.godac.jamstec.go.jp/jedi/e/> | Deep-sea debris videos |
| **MARIDA** | <https://marine-debris.github.io/> | Sentinel-2 satellite patches |

---

## 4. Quick No-Auth Test Images (public domain / CC)

If you just want **a handful of pictures** to drop into the web UI — no Kaggle account needed — these free sources work in your browser:

- **Wikimedia Commons** — search "banana", "apple core", "plastic bottle", "aluminum can"
  <https://commons.wikimedia.org/wiki/Category:Waste>
- **Unsplash** (free commercial use) — <https://unsplash.com/s/photos/waste>
- **Pexels** — <https://www.pexels.com/search/recycling/>
- **Pixabay** — <https://pixabay.com/images/search/garbage/>

Right-click → "Save image as…" into the `samples/images/` folder, or use the helper script below.

---

## 5. Helper Script — Fetch a Few Samples Automatically

The script `samples/fetch_samples.py` (in this folder) downloads ~10 public-domain test images (mixed organic + recyclable) from Wikimedia Commons into `samples/images/`.

```bash
python samples/fetch_samples.py
```

Then drag-and-drop any of the saved files into the web app at <http://localhost:5173/>.

---

## 6. Download Just the TEST Folder (saves bandwidth)

If you only want to try inference (no retraining), you can pull **just the smaller TEST folder** from the Kaggle dataset:

```bash
# Downloads only the TEST/ folder (~25 MB vs ~225 MB for the full set)
kaggle datasets download -d techsash/waste-classification-data -p ./data --unzip
# Then delete ./data/DATASET/TRAIN/ if you want to save space
```

---

## 7. Dataset Layout Expected by This Project (3-class)

The classifier now supports **three classes**: Organic / Recyclable / Hazardous. Arrange your data like so before training:

```
data/
└── DATASET/
    ├── TRAIN/
    │   ├── O/   *.jpg   # organic   (GREEN bin)
    │   ├── R/   *.jpg   # recyclable(BLUE  bin)
    │   └── H/   *.jpg   # hazardous (RED   bin)
    └── TEST/
        ├── O/
        ├── R/
        └── H/
```

Folder names (`O`, `R`, `H`) come from `src/classes.py` — change them in one place if you add more categories.

---

## 8. Hazardous-Waste Datasets (for the third class `H/`)

Most public waste datasets only cover organic + recyclable. Populate the `H/` folder from these sources:

| Dataset | Link | What you can use |
|---|---|---|
| **Garbage Classification v2 (12-class)** | Kaggle: `mostafaabla/garbage-classification` | `battery/` folder → Hazardous |
| **Battery Image Dataset** | Kaggle: `vencerlanz09/battery-image-dataset` | All images → Hazardous |
| **E-Waste Image Dataset** | Kaggle: `akshat103/e-waste-image-dataset` | Phones, chargers, circuit boards → Hazardous |
| **Medical Waste Dataset** | Kaggle: `sanyamshinde/medical-waste-image-dataset` | Syringes, gloves → Hazardous |
| **Household Hazardous Waste** | [Roboflow Universe](https://universe.roboflow.com/) search "hazardous waste" | Mixed; relabel into `H/` |

### Quick build recipe (recommended — **kagglehub**)

Put `kaggle.json` in `%USERPROFILE%\.kaggle\` (Windows) or `~/.kaggle/` (Linux/macOS), then:

```bash
pip install kagglehub
python scripts/prepare_kaggle_garbage_dataset.py
```

This downloads `mostafaabla/garbage-classification`, maps folders to **O / R / H**, splits **train / test** (~85% / 15%), and writes `data/DATASET/TRAIN/{O,R,H}` and `data/DATASET/TEST/{O,R,H}`. The `trash` class is skipped to keep the 3-way problem clean.

Optional: `--source C:\path\to\already\extracted\dataset` if you downloaded the zip manually.

### Manual copy recipe (Kaggle CLI)

```bash
# 1. Grab the 12-class "garbage-classification" dataset
kaggle datasets download -d mostafaabla/garbage-classification -p ./_raw --unzip

# 2. Re-bucket into our 3 classes
mkdir -p data/DATASET/TRAIN/{O,R,H}
# Organic  -> biological/
cp _raw/garbage_classification/biological/*        data/DATASET/TRAIN/O/
# Recyclable -> cardboard, paper, plastic, metal, glass (combined)
cp _raw/garbage_classification/{cardboard,paper,plastic,metal,*-glass}/* data/DATASET/TRAIN/R/
# Hazardous -> battery/
cp _raw/garbage_classification/battery/*           data/DATASET/TRAIN/H/

# 3. Hold out 10% for TEST (or use the Kaggle split directly).
```

> **Tip:** Hazardous waste is usually under-represented. The training pipeline already computes inverse-frequency class weights; if you still see poor recall on `H`, oversample the class with `tf.data.Dataset.sample_from_datasets`.
