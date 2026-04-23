# Waste Classifier — Flutter + TensorFlow Lite

On-device **MobileNetV2** waste classification (3 classes: Organic, Recyclable, Hazardous) with:

- **Camera** live preview + periodic inference (offline)
- **TFLite** asset model (`waste_mobilenet_v2.tflite`)
- **Bin colours**: Green / Blue / Red (same convention as `src/classes.py`)
- **History** persisted as JSON in app documents (no server)
- **CO₂ impact** panel using the same coefficients as `server/routes/impact.js`

## 1. Prerequisites

- [Flutter SDK](https://docs.flutter.dev/get-started/install) (stable, 3.22+ recommended)
- For iOS: Xcode + CocoaPods
- For Android: Android Studio / SDK with NDK not strictly required for CPU TFLite

## 2. Generate platform projects

This repo ships **Dart code + assets + `pubspec.yaml`** only. From this directory:

```bash
cd mobile/waste_classifier
flutter create . --project-name waste_classifier --org com.wastematerial.classifier
```

This adds `android/`, `ios/`, etc., without overwriting your existing `lib/` and `pubspec.yaml` (Flutter merges).

## 3. Export the TFLite model from Python

From the **repository root** (where `models/` and `src/` live):

```bash
python scripts/export_tflite.py --copy-assets mobile/waste_classifier/assets/models
```

You should get:

- `mobile/waste_classifier/assets/models/waste_mobilenet_v2.tflite`
- `labels.txt` (Organic / Recyclable / Hazardous — index order must match training)

If conversion fails (e.g. unsupported Lambda in an older TF build), upgrade TensorFlow or open an issue with the traceback.

Optional smaller model:

```bash
python scripts/export_tflite.py --float16 --copy-assets mobile/waste_classifier/assets/models
```

## 4. Android & iOS configuration

### Android (`android/app/src/main/AndroidManifest.xml`)

Ensure camera permission exists (often added by `permission_handler`; verify):

```xml
<uses-permission android:name="android.permission.CAMERA" />
```

Recommended `minSdkVersion` **21+** in `android/app/build.gradle`.

### iOS (`ios/Runner/Info.plist`)

Add:

```xml
<key>NSCameraUsageDescription</key>
<string>Camera is used to classify waste images on your device.</string>
```

## 5. Run

```bash
flutter pub get
flutter run
```

## Project layout

```text
mobile/waste_classifier/
  pubspec.yaml
  assets/models/          # waste_mobilenet_v2.tflite + labels.txt
  lib/
    main.dart
    app.dart
    core/impact_calculator.dart
    models/
    services/
      tflite_classifier_service.dart
      prediction_store.dart
    screens/
      home_screen.dart
      camera_screen.dart
      history_screen.dart
      impact_screen.dart
    utils/camera_image_utils.dart
    widgets/bin_recommendation_card.dart
```

## Behaviour notes

- **Input**: The Keras model includes MobileNet’s `preprocess_input` in-graph; the app feeds **RGB float 0–255** at **224×224** (same as the FastAPI backend).
- **Real-time**: The camera stream runs inference about **3× per second** to keep UI smooth; adjust `_minInferGap` in `camera_screen.dart`.
- **Save to history**: On the camera screen, tap the **bookmark** icon to append the latest result to on-device storage.
