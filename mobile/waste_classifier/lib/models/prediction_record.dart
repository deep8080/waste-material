class PredictionRecord {
  PredictionRecord({
    required this.label,
    required this.confidence,
    required this.createdAt,
    this.probabilities = const {},
    this.inferenceMs,
  });

  final String label;
  final double confidence;
  final DateTime createdAt;
  final Map<String, double> probabilities;
  final double? inferenceMs;

  Map<String, dynamic> toJson() => {
        'label': label,
        'confidence': confidence,
        'createdAt': createdAt.toIso8601String(),
        'probabilities': probabilities,
        'inferenceMs': inferenceMs,
      };

  factory PredictionRecord.fromJson(Map<String, dynamic> j) {
    final probs = <String, double>{};
    final raw = j['probabilities'];
    if (raw is Map) {
      raw.forEach((k, v) {
        if (k is String && v is num) probs[k] = v.toDouble();
      });
    }
    return PredictionRecord(
      label: j['label'] as String? ?? 'Organic',
      confidence: (j['confidence'] as num?)?.toDouble() ?? 0,
      createdAt: DateTime.tryParse(j['createdAt'] as String? ?? '') ??
          DateTime.now(),
      probabilities: probs,
      inferenceMs: (j['inferenceMs'] as num?)?.toDouble(),
    );
  }
}
