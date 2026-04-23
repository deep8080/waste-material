import 'package:flutter/material.dart';

/// Canonical 3-bin routing — keep in sync with `src/classes.py`.
enum WasteLabel {
  organic,
  recyclable,
  hazardous;

  String get displayName => switch (this) {
        WasteLabel.organic => 'Organic',
        WasteLabel.recyclable => 'Recyclable',
        WasteLabel.hazardous => 'Hazardous',
      };

  String get binColorName => switch (this) {
        WasteLabel.organic => 'Green',
        WasteLabel.recyclable => 'Blue',
        WasteLabel.hazardous => 'Red',
      };

  Color get accentColor => switch (this) {
        WasteLabel.organic => const Color(0xFF22C55E),
        WasteLabel.recyclable => const Color(0xFF3B82F6),
        WasteLabel.hazardous => const Color(0xFFEF4444),
      };

  String get emoji => switch (this) {
        WasteLabel.organic => '🌱',
        WasteLabel.recyclable => '♻️',
        WasteLabel.hazardous => '⚠️',
      };

  String get instruction => switch (this) {
        WasteLabel.organic =>
          'Use the GREEN bin for wet / compostable organic waste.',
        WasteLabel.recyclable =>
          'Use the BLUE bin for dry recyclables (plastic, paper, metal, glass).',
        WasteLabel.hazardous =>
          'Use the RED bin for hazardous and e-waste — never mix with household trash.',
      };

  static WasteLabel fromModelIndex(int i) => switch (i) {
        0 => WasteLabel.organic,
        1 => WasteLabel.recyclable,
        2 => WasteLabel.hazardous,
        _ => WasteLabel.organic,
      };

  static WasteLabel? tryParseName(String name) {
    switch (name.toLowerCase()) {
      case 'organic':
        return WasteLabel.organic;
      case 'recyclable':
        return WasteLabel.recyclable;
      case 'hazardous':
        return WasteLabel.hazardous;
      default:
        return null;
    }
  }
}
