                # Waste Classification (3-class) — MobileNetV2 · EfficientNetV2-B0 ensemble

                A deep-learning project that classifies waste images into **three colour-coded bins**
                using **MobileNetV2** (primary, deployable) and optionally **EfficientNetV2-B0** trained as a **second municipal tower**.
                FastAPI blends both **softmax** outputs when both checkpoints exist (**ensemble inference**):

                - 🟢 **Green · Organic** (food scraps, garden trimmings, compostables)
                - 🔵 **Blue · Recyclable** (plastic, paper, metal, glass)
                - 🔴 **Red · Hazardous** (batteries, e-waste, chemicals, medical waste)

                The canonical class list is defined once in [`src/classes.py`](src/classes.py) and
                consumed by the training scripts, the FastAPI inference server, the Node.js history
                service, and the React UI so they always agree on colours / labels / bin metadata.

                ---

                ## 0. UN Sustainable Development Goals

                This project is designed around **three UN Sustainable Development Goals**:

                | SDG | Name | How this project contributes |
                | --- | --- | --- |
                | **SDG 14** *(primary)* | Life Below Water | 8–12 million tonnes of plastic reach the ocean every year. Most begins as mismanaged household or commercial waste. Every image the classifier labels **Recyclable** is one less item potentially leaking through storm drains and rivers into the sea. |
                | **SDG 11** *(secondary)* | Sustainable Cities and Communities | Automated sorting scales up municipal recycling programs without requiring citizens to be waste experts — directly supporting SDG 11.6 (reducing cities' per-capita environmental impact). |
                | **SDG 12** *(secondary)* | Responsible Consumption and Production | Counting diversion of recyclables from landfill is an explicit indicator under SDG 12.5 ("substantially reduce waste generation through prevention, reduction, recycling and reuse"). |

                ### Why classification matters for SDG 14

                Waste mismanagement is the **single largest pathway** by which land-generated plastic
                ends up in the marine environment. When recyclables are tossed in with organics:

                1. They contaminate compost streams and get rerouted to landfill.
                2. Open landfills leak via wind and surface water.
                3. Stormwater and rivers carry that debris to the coast, then out to sea.

                Reliable **Organic vs. Recyclable** classification interrupts this chain at step 0 —
                the recyclables are diverted into a recovery stream, never entering the mismanaged
                pipeline that feeds ocean pollution.

                ### Impact tracking

                The repo ships an SDG-aware impact tracker that estimates:

                - Number of recyclable items detected (SDG 12.5).
                - Mass of waste diverted from landfill.
                - Mass of plastic kept from reaching the ocean (SDG 14.1).
                - CO₂-equivalent emissions avoided (SDG 11.6).

                Python entry point:

                ```bash
                python src/sdg_impact.py          # prints a live demo summary
                ```

                Live dashboard: run the full stack and open
                [`http://localhost:5173/impact`](http://localhost:5173/impact) for real-time numbers
                computed from the stored prediction history in MongoDB.

                ---

                ## 1. Dataset

                **Name:** Waste Classification Data (Kaggle — by *techsash / Sashaank Sekar*)
                **URL:** [https://www.kaggle.com/datasets/techsash/waste-classification-data](https://www.kaggle.com/datasets/techsash/waste-classification-data)

                | Split | Organic (O) | Recyclable (R) | Total |
                |---|---|---|---|
                | Train | ~12,565 | ~9,999 | ~22,564 |
                | Test  | ~1,401 | ~1,112 | ~2,513 |

                **Characteristics**

                - RGB colour images, varying resolutions → resized to **224×224**.
                - Real-world variation in lighting, background, angle.
                - Two folders (`O/`, `R/`) per split — perfect for `image_dataset_from_directory`.

                **Download & extract**

                ```bash
                # (Option A) Using Kaggle CLI
                pip install kaggle
                kaggle datasets download -d techsash/waste-classification-data
                # Windows PowerShell
                Expand-Archive -Path .\waste-classification-data.zip -DestinationPath .\data

                # (Option B) Manual — download from the Kaggle URL above and extract to ./data
                ```

                Expected folder layout after extraction:

                ```
                data/
                └── DATASET/
                ├── TRAIN/
                │   ├── O/   # organic images
                │   └── R/   # recyclable images
                └── TEST/
                        ├── O/
                        └── R/
                ```

                ---

                ## 2. Model Architecture

                ### Municipal classifier (single tower)

                **Primary backbone:** `MobileNetV2` ImageNet weights (`include_top=False`, `alpha=1.0`).

                **Head:** shared pattern for municipal models — BatchNorm-assisted dense layers, **`NUM_CLASSES`** softmax (default **three** bins from [`src/classes.py`](src/classes.py)). Preprocessing (`mobilenet_v2.preprocess_input`) is baked in as a `Lambda` so saved `.keras` graphs are self-contained.

                ```
                Input (224 × 224 × 3)
                        │
                        ▼
                Data augmentation (flip, rotate, zoom, contrast, brightness)  [train only]
                        │
                        ▼
                Lambda: mobilenet_v2.preprocess_input  → scaled inputs for MobileNet
                        │
                        ▼
                MobileNetV2 base (frozen in Stage 1, last ~40 layers trainable in Stage 2)
                        │
                        ▼
                GlobalAveragePooling2D
                        │
                        ▼
                Dropout(0.35) → Dense(192, ReLU, L2) → BatchNorm → Dropout(0.35)
                        │
                        ▼
                Dense(NUM_CLASSES, softmax)
                ```

                ### Second tower + ensemble (optional)

                **Tower B:** identical head design in [`src/model.py`](src/model.py) with **`EfficientNetV2B0`** backbone and **`efficientnet_v2.preprocess_input`** (also inside the graph).

                Train the EfficientNet municipal weights separately, then FastAPI averages the two softmax vectors (weighted, configurable):

                ```bash
                python -m src.train --backbone efficientnet    # EfficientNet tower only
                python -m src.train --backbone all             # MobileNet then EfficientNet
                ```

                Checkpoints:

                | Role | Typical files |
                |------|----------------|
                | Municipal MobileNet | `models/mobilenetv2_waste.keras`, `mobilenetv2_waste_final.keras` |
                | Municipal EfficientNet | `models/efficientnetv2b0_waste.keras`, `efficientnetv2b0_waste_final.keras` |

                **Inference env (API):** `WASTE_MUNICIPAL_ENSEMBLE` (`auto` / `off` / `on`), `WASTE_ENSEMBLE_WEIGHT_MOBILENET`, `WASTE_ENSEMBLE_WEIGHT_EFFICIENTNET` — see [`docs/CLASSIFIER_RUNTIME.md`](docs/CLASSIFIER_RUNTIME.md).

                **Why MobileNetV2 as default?** Small footprint, fast CPU inference, good fit for Flutter TFLite and edge bins. EfficientNet improves diversity for ensemble quality at the cost of a second forward pass.

                ### Two-stage training (each backbone)

                1. **Stage 1:** backbone frozen; train head (`INITIAL_LR`, `INITIAL_EPOCHS`, see [`src/config.py`](src/config.py)).
                2. **Stage 2:** partially unfreeze the backbone (slice configured per architecture); cosine LR decay from `FINETUNE_LR`; `FINETUNE_EPOCHS`.

                ### Loss / metrics

                - Loss: categorical cross-entropy with **label smoothing** (0.05 by default).
                - Optimizer: Adam (+ optional mixed precision on GPU).
                - Metrics: categorical accuracy, top-k categorical accuracy during training.

                ---

                ## 3. Project Structure

                ```
                wasteMaterial/
                ├── data/                         # dataset (not committed)
                ├── models/                       # saved .keras / .h5 checkpoints
                ├── outputs/                      # plots, confusion matrix, reports
                ├── src/                          # Python training pipeline
                │   ├── config.py                 # paths & hyper-parameters
                │   ├── data_loader.py            # tf.data pipelines + augmentation
                │   ├── model.py                  # MobileNetV2 + EfficientNetV2-B0 builders
                │   ├── train.py                  # two-stage training (--backbone mobilenet|efficientnet|all)
                │   ├── evaluate.py               # metrics, confusion matrix, plots
                │   ├── predict.py                # single-image / folder prediction
                │   └── contamination.py          # secondary dry-stream QC scorer
                ├── api/                          # FastAPI ML inference (port 8000)
                │   ├── main.py                   # app factory, routes, exception handlers
                │   ├── config.py                 # limits, CORS, version
                │   ├── schemas.py                # Pydantic response models
                │   ├── errors.py                 # structured WasteApiError
                │   └── services/                 # uploads, inference pipeline, model registry (ensemble)
                ├── docs/
                │   ├── ARCHITECTURE.md           # system design & data flow
                │   └── CLASSIFIER_RUNTIME.md     # TF/.keras/Python compatibility + ensemble env
                ├── server/                       # Node.js + MongoDB (port 3001)
                │   ├── models/Prediction.js      # Mongoose schema
                │   ├── routes/                   # history, bins, impact
                │   ├── middleware/errorHandler.js
                │   ├── lib/                      # HttpError, prediction payload builder
                │   └── uploads/                  # images (/images/*)
                ├── web/                          # React + Vite frontend (port 5173)
                ├── mobile/waste_classifier/      # Flutter + on-device TFLite (see README there)
                ├── scripts/
                │   └── export_tflite.py          # export MobileNetV2 .keras → .tflite
                ├── requirements.txt
                └── README.md
                ```

                ### Architecture (high level)

                ```mermaid
                flowchart LR
                  subgraph client [Browser]
                    UI[React + Vite]
                  end
                  subgraph ml [Python :8000]
                    API[FastAPI]
                    MN[MobileNetV2]
                    EN[EfficientNetV2-B0 · optional]
                    QC[Contamination QC]
                  end
                  subgraph data [Node :3001]
                    HIST[History API]
                    BINS[Smart bins IoT sim]
                    MONGO[(MongoDB)]
                  end
                  UI -->|/api proxy| API
                  UI -->|/history /bins /impact| HIST
                  UI --> BINS
                  API --> MN
                  API -.-> EN
                  API --> QC
                  HIST --> MONGO
                  BINS --> MONGO
                ```

                See **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** for layers, error contracts, and deployment notes.

                ### Run all three services

                Three terminals:

                ```bash
                # 1) ML inference API (run from repo root)
                python -m uvicorn api.main:app --reload --host 127.0.0.1 --port 8000

                # 2) History service
                #    Zero-setup (embedded Mongo, no install required):
                cd server && npm install && npm run dev:memory
                #    Or point at a real MongoDB via MONGO_URI in server/.env and run `npm run dev`

                # 3) Frontend
                cd web && npm install && npm run dev
                ```

                Vite proxies `/api` → FastAPI and `/history` + `/images` → the Node service, so the React app can speak to both as if they were one origin.

                ### MobileNet `.keras` compatibility (Python / TensorFlow)

                Checkpoints under `models/` were built for **TensorFlow 2.16** with **Python 3.10 or 3.11**. On **Python 3.12+** (especially **3.13**), Keras 3 and `Lambda` layer pickles may prevent **`/predict`** from loading the file. Use the Conda env **[`environment-classifier-tf216.yml`](environment-classifier-tf216.yml)** or a **3.11 venv** — see **[`docs/CLASSIFIER_RUNTIME.md`](docs/CLASSIFIER_RUNTIME.md)**. The same guidance applies to **`efficientnetv2b0_waste*.keras`** (separate `Lambda` for EfficientNet preprocess).

                ---

                ## 4. Step-by-Step Implementation

                ### Step 1 — Create & activate a virtual environment

                ```bash
                python -m venv .venv
                # Windows
                .\.venv\Scripts\Activate.ps1
                # macOS / Linux
                source .venv/bin/activate
                ```

                ### Step 2 — Install dependencies

                ```bash
                pip install -r requirements.txt
                ```

                ### Step 3 — Download the dataset

                **Fast path (Kaggle + kagglehub):** put `kaggle.json` in
                `%USERPROFILE%\.kaggle\` (see [Kaggle API](https://www.kaggle.com/docs/api)),
                then:

                ```bash
                pip install kagglehub
                python scripts/prepare_kaggle_garbage_dataset.py
                ```

                **CPU training:** the trainer auto-uses **batch size 8** when no GPU is
                detected (and skips caching the full training set in RAM). Override with
                `set WASTE_BATCH_SIZE=4` if you still hit OOM, or `WASTE_BATCH_SIZE=32` on GPU.

                This pulls `mostafaabla/garbage-classification` and builds
                `data/DATASET/TRAIN/{O,R,H}` plus `TEST/` with a stratified split.

                Alternatively follow Section 1 (original Kaggle organic/recyclable set) or
                `samples/DATA_SOURCES.md` for other sources.

                ### Step 4 — Train the model (higher-tier pipeline)

                ```bash
                # Default: municipal MobileNetV2 only (writes models/mobilenetv2_waste*.keras)
                python -m src.train

                # EfficientNet municipal tower only
                python -m src.train --backbone efficientnet

                # Train MobileNet then EfficientNet (recommended before enabling API ensemble)
                python -m src.train --backbone all
                ```

                Our training pipeline is tuned for quality, not just speed. Every one of these knobs
                is defined in [`src/config.py`](src/config.py) so you can tweak them without touching
                the training loop.

                | Technique | Where | Why |
                |---|---|---|
                | **Two-stage training** (head → full fine-tune) | `train.py` | Stage-1 learns a stable classifier on frozen ImageNet features; Stage-2 gently adapts the last 40 backbone layers. |
                | **Cosine-decay LR + 1-epoch warm-up** | `_cosine_lr_schedule` in `train.py` | Smoother convergence than a plateau scheduler at the tail of training. |
                | **Mixed precision (float16)** | `_enable_mixed_precision` | Auto-enabled on GPUs. ~2x speedup, negligible accuracy change. |
                | **Label smoothing (0.05)** | `model.compile_model` | Prevents the model from becoming over-confident on noisy labels. |
                | **MixUp (α=0.2)** | `data_loader._mixup_batch` | Mixes pairs of images + labels. Strong regulariser, boosts calibration. |
                | **RandAugment-style stack** | `_augmentation_layer` | Flip, rotation, zoom, translation, contrast, brightness. |
                | **Class-weighted loss** | `compute_class_weights` | Keeps rare classes (typically Hazardous) from being ignored. |
                | **EarlyStopping + restore best** | callbacks | Never saves an over-fit model. |
                | **ModelCheckpoint (val-acc)** | callbacks | `models/mobilenetv2_waste.keras` is always the best-so-far. |
                | **CSVLogger + TensorBoard** | callbacks | Per backbone: ``outputs/<backbone>_history_stage*.csv``; TB under ``outputs/tb_logs/``. |
                | **Reproducible seeds** | `_seed_everything` | Re-run the exact same training. |

                EfficientNet batches use more VRAM — lower `WASTE_BATCH_SIZE` if GPU OOM during `--backbone efficientnet`.

                While training you can watch live metrics with:

                ```bash
                tensorboard --logdir outputs/tb_logs
                ```

                **Outputs (MobileNet · default)**

                - `models/mobilenetv2_waste.keras` — best model by val accuracy.
                - `models/mobilenetv2_waste_final.keras` — weights after Stage 2 save.
                - `outputs/history.csv` — full combined history (MobileNet default run).
                - `outputs/mobilenet_history_stage1.csv`, `outputs/mobilenet_history_stage2.csv` — per-stage logs.
                - `outputs/training_curves.png` — accuracy / loss plots.
                - `outputs/tb_logs/` — TensorBoard event files.

                **Outputs (EfficientNet tower)**

                - `models/efficientnetv2b0_waste.keras`, `models/efficientnetv2b0_waste_final.keras`
                - `outputs/history_efficientnet.csv`, `outputs/efficientnet_history_stage*.csv`, `outputs/training_curves_efficientnet.png`

                > **No dataset yet?** Run `python -m src.make_dummy_model` to generate a valid-but-untrained 3-class model so the API and UI boot end-to-end while you prepare real data.

                ### Step 5 — Evaluate on the test set

                ```bash
                python -m src.evaluate
                ```

                Produces:

                - Overall accuracy / precision / recall / F1.
                - `outputs/confusion_matrix.png`.
                - `outputs/classification_report.txt`.

                ### Step 6 — Predict on new images

                ```bash
                # single image
                python -m src.predict --image path/to/item.jpg

                # folder
                python -m src.predict --folder path/to/images/

                # combine both municipal towers when trained
                python -m src.predict --ensemble --image path/to/item.jpg
                ```

                Output example:

                ```
                item.jpg -> Recyclable  ♻️   Blue  bin  (conf 0.93)
                ```

                ---

                ## 5. Expected Results (reference run, RTX-class GPU, 20 total epochs)

                | Metric | Value |
                |---|---|
                | Train Accuracy | ~97% |
                | Validation Accuracy | ~94% |
                | Test Accuracy | ~93% |
                | Precision (R) | ~0.93 |
                | Recall (R) | ~0.92 |
                | F1 (R) | ~0.92 |
                | Inference Time (CPU) | ~25 ms / image |
                | Inference Time (GPU) | ~3 ms / image |

                ---

                ## 6. Deployment Ideas

                - **TensorFlow Lite** — `converter = tf.lite.TFLiteConverter.from_keras_model(model)` → deploy to Android / Raspberry Pi smart-bins.
                - **TensorFlow.js** — run in a browser-based cleanup app.
                - **REST API** — wrap the model with FastAPI / Flask.
                - **Edge devices** — Coral TPU or Jetson Nano for smart recycling bins.

                ---

                ## 7. Extending to More Classes

                The project is already wired for **multi-class softmax output** — adding a fourth or fifth class is a one-file change:

                1. Append a new `WasteClass(...)` entry to [`src/classes.py`](src/classes.py).
                2. Create the matching folder under `data/DATASET/TRAIN/<folder>/` and `TEST/<folder>/`.
                3. Retrain: `python -m src.train` (and `python -m src.train --backbone efficientnet` if you use the ensemble tower).

                The API's `/classes` endpoint, the React `lib/classes.js` map, the map-page bin legend, and the SDG impact calculator all read the canonical list at runtime, so the new category appears everywhere automatically (you just need to pick its colour and emoji in `classes.py`).

                **Ready-made multi-class datasets** are listed in [`samples/DATA_SOURCES.md`](samples/DATA_SOURCES.md), including **TrashNet** (6 classes), **TACO** (marine), and recipes for building a balanced Organic / Recyclable / Hazardous split from the Kaggle `mostafaabla/garbage-classification` bundle.
