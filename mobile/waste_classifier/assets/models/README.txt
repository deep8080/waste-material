Place your converted model here as:

  waste_mobilenet_v2.tflite

Generate it from the repo root:

  python scripts/export_tflite.py --copy-assets mobile/waste_classifier/assets/models

Or copy manually from models/mobilenetv2_waste.tflite and rename.

labels.txt is already committed; index order must stay Organic / Recyclable / Hazardous.
