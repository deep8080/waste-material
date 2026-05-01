# MobileNet classifier runtime (`.keras` compatibility)

The file `models/mobilenetv2_waste.keras` (or `mobilenetv2_waste_final.keras`) is a **Keras v2–style** graph that includes a **`Lambda` preprocessing layer**. Those artefacts behave best with the stack they were built on:

| Piece | Recommended for existing checkpoints |
|--------|--------------------------------------|
| **Python** | **3.10 or 3.11** (not 3.12+ for TF 2.16 wheels; avoid 3.13 for old pickles) |
| **TensorFlow** | **2.16.1** (matches `requirements.txt` / training scripts) |
| **Keras** | Bundled `tf.keras` from that TensorFlow (Keras 2.x) |

## Why a newer stack breaks

1. **Keras 3** (shipped with TensorFlow 2.17+) uses different deserialization paths; you may see errors mentioning `keras.src.engine.functional`.
2. **`Lambda` layers** store a **pickle/marshal** of the Python function. That blob is **not portable across Python versions**. Loading on Python **3.13** can fail even if you install `tf_keras`, with errors like `ValueError: bad marshal data`.

So: **match Python + TensorFlow to how the file was produced**, or **produce a new file** on your current Python (retrain or run `make_dummy_model`).

---

## Option 1 — Conda environment (recommended)

From the repo root:

```bash
conda env create -f environment-classifier-tf216.yml
conda activate wasteMaterial-tf216
```

Run the ML API (and training) from this env:

```bash
python -m uvicorn api.main:app --reload --host 127.0.0.1 --port 8000
```

Your other terminals can stay as-is (Node on 3001, Vite in `web/`).

---

## Option 2 — `venv` with Python 3.11

Install [Python 3.11](https://www.python.org/downloads/) if you do not already have it.

```bash
py -3.11 -m venv .venv-tf216
# Windows
.\.venv-tf216\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

Then start Uvicorn as above.

---

## Option 3 — Stay on modern Python (3.12 / 3.13) and **regenerate** the checkpoint

There is no reliable one-click “upgrade” of an old `.keras` that contains a **`Lambda`** layer: the embedded function is tied to the **Python version** that created it.

If you want a single env on **Python 3.13** and **TensorFlow 2.21+**, train or bootstrap a **new** file on that same interpreter:

```bash
python -m src.make_dummy_model   # quick valid graph; random head
# or, with data prepared:
python -m src.train
```

That new `models/mobilenetv2_waste.keras` will load under the **same** TF/Keras you used to save it.

---

## If you do not have a trained file yet

- **Demo / UI only:** `python -m src.make_dummy_model` writes a valid 3-class graph (random head — not meaningful accuracy).
- **Real accuracy:** `python -m src.train` after preparing data (see root README).

Models saved **on the same machine** with `build_model` + `model.save()` will load in that same Python minor version.

---

## Municipal ensemble (MobileNet + EfficientNetV2-B0)

The API can blend **two** municipal checkpoints — same 3-bin head, distinct backbones:

| File | Role |
|------|------|
| `models/mobilenetv2_waste.keras` (or `_final`) | Tower A — existing graph |
| `models/efficientnetv2b0_waste.keras` (or `_final`) | Tower B — trained with Lambda EfficientNet preprocess |

Train EfficientNet tower: `python -m src.train --backbone efficientnet`  
Train both sequentially: `python -m src.train --backbone all`

**Inference**

- **`WASTE_MUNICIPAL_ENSEMBLE`** (default: unset = `auto`): if both towers load successfully, predictions use a weighted average of their softmax vectors. Use `off` to force MobileNet only; use `on` to **require** both (otherwise `503` with `ensemble_unavailable`).
- **`WASTE_ENSEMBLE_WEIGHT_MOBILENET`** / **`WASTE_ENSEMBLE_WEIGHT_EFFICIENTNET`** (optional; defaults `1` / `1`, then normalized).

**Health** exposes `efficientnet_municipal_loaded`, `municipal_ensemble_active`, etc.

Lambda-preprocess constraints above apply **per** SavedModel (`mobilenet_v2.preprocess_input` vs `efficientnet_v2.preprocess_input`).

---

## Reference

- Environment definition: [`environment-classifier-tf216.yml`](../environment-classifier-tf216.yml) (repo root)
- Architecture notes: [ARCHITECTURE.md](ARCHITECTURE.md)
