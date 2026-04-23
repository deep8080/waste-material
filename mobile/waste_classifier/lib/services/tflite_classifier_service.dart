import 'dart:async';

import 'package:image/image.dart' as img;
import 'package:tflite_flutter/tflite_flutter.dart';

import '../models/waste_bin_info.dart';

/// Loads `assets/models/waste_mobilenet_v2.tflite` and runs softmax classification.
///
/// Input to the graph matches Keras training: float RGB **0–255** (preprocess is
/// inside the TFLite graph, same as the Lambda layer in `src/model.py`).
class ClassificationOutcome {
  ClassificationOutcome({
    required this.label,
    required this.confidence,
    required this.probabilities,
    required this.inferenceMs,
  });

  final WasteLabel label;
  final double confidence;
  final Map<String, double> probabilities;
  final double inferenceMs;
}

class TfliteClassifierService {
  Interpreter? _interpreter;
  Future<void>? _loadFuture;

  bool get isReady => _interpreter != null;

  /// Single shared load for the whole app (offline — asset only).
  Future<void> ensureLoaded() => _loadFuture ??= _loadOnce();

  Future<void> _loadOnce() async {
    try {
      final options = InterpreterOptions()..threads = 4;
      _interpreter = await Interpreter.fromAsset(
        'assets/models/waste_mobilenet_v2.tflite',
        options: options,
      );
    } catch (e) {
      _interpreter = null;
      _loadFuture = null;
      rethrow;
    }
  }

  void dispose() {
    _interpreter?.close();
    _interpreter = null;
  }

  /// Runs inference on a square-ish RGB image (any size — resized internally).
  ClassificationOutcome classifyImage(img.Image rgbImage) {
    final interpreter = _interpreter;
    if (interpreter == null) {
      throw StateError('Interpreter not loaded');
    }

    final resized = img.copyResize(
      rgbImage,
      width: 224,
      height: 224,
      interpolation: img.Interpolation.linear,
    );

    // Nested List [1][224][224][3] float — matches NHWC float32.
    final input = List.generate(
      1,
      (_) => List.generate(
        224,
        (y) => List.generate(
          224,
          (x) {
            final p = resized.getPixel(x, y);
            return [
              img.getRed(p).toDouble(),
              img.getGreen(p).toDouble(),
              img.getBlue(p).toDouble(),
            ];
          },
        ),
      ),
    );

    final output = List.generate(1, (_) => List.filled(3, 0.0));

    final sw = Stopwatch()..start();
    interpreter.run(input, output);
    sw.stop();

    final raw = output[0];
    final probs = List<double>.generate(
      raw.length,
      (i) => (raw[i] as num).toDouble(),
    );
    var bestI = 0;
    var bestP = probs[0];
    for (var i = 1; i < probs.length; i++) {
      if (probs[i] > bestP) {
        bestP = probs[i];
        bestI = i;
      }
    }

    final label = WasteLabel.fromModelIndex(bestI);
    final map = <String, double>{
      for (var i = 0; i < probs.length; i++)
        WasteLabel.fromModelIndex(i).displayName: probs[i],
    };

    return ClassificationOutcome(
      label: label,
      confidence: bestP,
      probabilities: map,
      inferenceMs: sw.elapsedMicroseconds / 1000.0,
    );
  }
}

/// App-wide singleton — one TFLite interpreter for all screens.
final TfliteClassifierService wasteClassifier = TfliteClassifierService();
