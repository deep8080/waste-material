import 'package:flutter/material.dart';

import '../models/waste_bin_info.dart';
import '../services/tflite_classifier_service.dart';

class BinRecommendationCard extends StatelessWidget {
  const BinRecommendationCard({
    super.key,
    required this.outcome,
    this.compact = false,
  });

  final ClassificationOutcome outcome;
  final bool compact;

  @override
  Widget build(BuildContext context) {
    final l = outcome.label;
    final border = l.accentColor;

    return Card(
      elevation: 6,
      color: const Color(0xFF0F172A),
      shape: RoundedRectangleBorder(
        borderRadius: BorderRadius.circular(16),
        side: BorderSide(color: border, width: 2),
      ),
      child: Padding(
        padding: EdgeInsets.all(compact ? 12 : 16),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          mainAxisSize: MainAxisSize.min,
          children: [
            Row(
              children: [
                Text(l.emoji, style: const TextStyle(fontSize: 28)),
                const SizedBox(width: 10),
                Expanded(
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Text(
                        l.displayName,
                        style: Theme.of(context).textTheme.titleLarge?.copyWith(
                              color: l.accentColor,
                              fontWeight: FontWeight.w800,
                            ),
                      ),
                      Text(
                        '${l.binColorName} bin',
                        style: Theme.of(context).textTheme.titleSmall?.copyWith(
                              color: Colors.white70,
                              fontWeight: FontWeight.w600,
                            ),
                      ),
                    ],
                  ),
                ),
                Container(
                  padding:
                      const EdgeInsets.symmetric(horizontal: 10, vertical: 6),
                  decoration: BoxDecoration(
                    color: border.withValues(alpha: 0.2),
                    borderRadius: BorderRadius.circular(999),
                  ),
                  child: Text(
                    '${(outcome.confidence * 100).toStringAsFixed(1)}%',
                    style: TextStyle(
                      color: border,
                      fontWeight: FontWeight.bold,
                    ),
                  ),
                ),
              ],
            ),
            if (!compact) ...[
              const SizedBox(height: 10),
              Text(
                l.instruction,
                style: Theme.of(context).textTheme.bodyMedium?.copyWith(
                      color: Colors.white70,
                      height: 1.35,
                    ),
              ),
            ],
            const SizedBox(height: 8),
            Text(
              'Inference ${outcome.inferenceMs.toStringAsFixed(1)} ms · on-device',
              style: Theme.of(context).textTheme.labelSmall?.copyWith(
                    color: Colors.white38,
                  ),
            ),
            if (!compact) ...[
              const SizedBox(height: 12),
              Wrap(
                spacing: 8,
                runSpacing: 6,
                children: outcome.probabilities.entries.map((e) {
                  final wl = WasteLabel.tryParseName(e.key);
                  final c = wl?.accentColor ?? Colors.grey;
                  return Chip(
                    label: Text(
                      '${e.key} ${(e.value * 100).toStringAsFixed(0)}%',
                      style: const TextStyle(fontSize: 12),
                    ),
                    backgroundColor: c.withValues(alpha: 0.15),
                    side: BorderSide(color: c.withValues(alpha: 0.5)),
                    visualDensity: VisualDensity.compact,
                  );
                }).toList(),
              ),
            ],
          ],
        ),
      ),
    );
  }
}
