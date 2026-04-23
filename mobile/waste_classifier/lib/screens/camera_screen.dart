import 'dart:io';

import 'package:camera/camera.dart';
import 'package:flutter/material.dart';
import 'package:permission_handler/permission_handler.dart';

import '../models/prediction_record.dart';
import '../services/prediction_store.dart';
import '../services/tflite_classifier_service.dart';
import '../utils/camera_image_utils.dart';
import '../widgets/bin_recommendation_card.dart';

class CameraScreen extends StatefulWidget {
  const CameraScreen({super.key});

  static const routeName = '/camera';

  @override
  State<CameraScreen> createState() => _CameraScreenState();
}

class _CameraScreenState extends State<CameraScreen> {
  CameraController? _controller;
  ClassificationOutcome? _latest;
  Object? _streamError;
  bool _initializing = true;
  bool _savingFrame = false;
  DateTime _lastInfer = DateTime.fromMillisecondsSinceEpoch(0);
  static const _minInferGap = Duration(milliseconds: 350);

  @override
  void initState() {
    super.initState();
    _setup();
  }

  Future<void> _setup() async {
    setState(() {
      _initializing = true;
      _streamError = null;
    });

    final cam = await Permission.camera.request();
    if (!cam.isGranted) {
      if (mounted) {
        setState(() {
          _initializing = false;
          _streamError = 'Camera permission denied';
        });
      }
      return;
    }

    try {
      await wasteClassifier.ensureLoaded();
    } catch (e) {
      if (mounted) {
        setState(() {
          _initializing = false;
          _streamError = 'Model not loaded: $e';
        });
      }
      return;
    }

    final cameras = await availableCameras();
    if (cameras.isEmpty) {
      if (mounted) {
        setState(() {
          _initializing = false;
          _streamError = 'No cameras found';
        });
      }
      return;
    }

    final ctrl = CameraController(
      cameras.first,
      ResolutionPreset.medium,
      enableAudio: false,
      imageFormatGroup: Platform.isIOS
          ? ImageFormatGroup.bgra8888
          : ImageFormatGroup.yuv420,
    );

    try {
      await ctrl.initialize();
      await ctrl.startImageStream(_onCameraImage);
      _controller = ctrl;
    } catch (e) {
      await ctrl.dispose();
      if (mounted) {
        setState(() {
          _initializing = false;
          _streamError = e;
        });
      }
      return;
    }

    if (mounted) setState(() => _initializing = false);
  }

  Future<void> _onCameraImage(CameraImage image) async {
    if (!mounted || _savingFrame) return;
    final now = DateTime.now();
    if (now.difference(_lastInfer) < _minInferGap) return;
    _lastInfer = now;

    final rgb = yuv420ToRgbImage(image);
    if (rgb == null) return;

    try {
      final outcome = wasteClassifier.classifyImage(rgb);
      if (!mounted) return;
      setState(() {
        _latest = outcome;
        _streamError = null;
      });
    } catch (e) {
      if (!mounted) return;
      setState(() => _streamError = e);
    }
  }

  Future<void> _saveCurrentToHistory() async {
    final o = _latest;
    if (o == null) return;
    setState(() => _savingFrame = true);
    try {
      await PredictionStore.instance.append(
        PredictionRecord(
          label: o.label.displayName,
          confidence: o.confidence,
          createdAt: DateTime.now(),
          probabilities: o.probabilities,
          inferenceMs: o.inferenceMs,
        ),
      );
      if (mounted) {
        ScaffoldMessenger.of(context).showSnackBar(
          const SnackBar(content: Text('Saved to on-device history')),
        );
      }
    } finally {
      if (mounted) setState(() => _savingFrame = false);
    }
  }

  @override
  void dispose() {
    final c = _controller;
    _controller = null;
    if (c != null) {
      if (c.value.isStreamingImages) {
        c.stopImageStream().whenComplete(() => c.dispose());
      } else {
        c.dispose();
      }
    }
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final ctrl = _controller;

    return Scaffold(
      appBar: AppBar(
        title: const Text('Live classify'),
        actions: [
          IconButton(
            tooltip: 'Save last result',
            onPressed: _latest == null || _savingFrame ? null : _saveCurrentToHistory,
            icon: _savingFrame
                ? const SizedBox(
                    width: 22,
                    height: 22,
                    child: CircularProgressIndicator(strokeWidth: 2),
                  )
                : const Icon(Icons.bookmark_add_outlined),
          ),
        ],
      ),
      body: _initializing
          ? const Center(child: CircularProgressIndicator())
          : _streamError != null && ctrl == null
              ? Center(
                  child: Padding(
                    padding: const EdgeInsets.all(24),
                    child: Text(
                      _streamError.toString(),
                      textAlign: TextAlign.center,
                    ),
                  ),
                )
              : Column(
                  children: [
                    Expanded(
                      child: Stack(
                        fit: StackFit.expand,
                        children: [
                          if (ctrl != null && ctrl.value.isInitialized)
                            ColoredBox(
                              color: Colors.black,
                              child: Center(
                                child: AspectRatio(
                                  aspectRatio: ctrl.value.aspectRatio,
                                  child: CameraPreview(ctrl),
                                ),
                              ),
                            )
                          else
                            const Center(child: Text('Starting camera…')),
                          Positioned(
                            left: 12,
                            right: 12,
                            bottom: 12,
                            child: _latest == null
                                ? const Card(
                                    child: ListTile(
                                      title: Text('Point at waste…'),
                                      subtitle: Text(
                                        'Inference runs on-device; no network required.',
                                      ),
                                    ),
                                  )
                                : BinRecommendationCard(
                                    outcome: _latest!,
                                    compact: true,
                                  ),
                          ),
                        ],
                      ),
                    ),
                    if (_latest != null)
                      Padding(
                        padding: const EdgeInsets.fromLTRB(12, 0, 12, 12),
                        child: BinRecommendationCard(outcome: _latest!),
                      ),
                  ],
                ),
    );
  }
}
