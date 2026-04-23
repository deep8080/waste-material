import '../models/waste_bin_info.dart';

/// Coefficients aligned with `server/routes/impact.js` and `src/sdg_impact.py`.
class ImpactSnapshot {
  ImpactSnapshot({
    required this.totalPredictions,
    required this.organicCount,
    required this.recyclableCount,
    required this.hazardousCount,
    required this.plasticDivertedGrams,
    required this.plasticKeptFromOceanGrams,
    required this.hazardousDivertedGrams,
    required this.co2SavedKg,
  });

  final int totalPredictions;
  final int organicCount;
  final int recyclableCount;
  final int hazardousCount;
  final double plasticDivertedGrams;
  final double plasticKeptFromOceanGrams;
  final double hazardousDivertedGrams;
  final double co2SavedKg;
}

class ImpactCalculator {
  static const double averageRecyclableItemGrams = 15.0;
  static const double averageHazardousItemGrams = 25.0;
  static const double oceanLeakageFraction = 0.30;
  static const double co2SavedPerKgRecycled = 1.5;
  static const double co2SavedPerKgHazardousDiverted = 3.0;

  static ImpactSnapshot fromCounts({
    required int organic,
    required int recyclable,
    required int hazardous,
  }) {
    final total = organic + recyclable + hazardous;
    final plasticDivertedGrams = recyclable * averageRecyclableItemGrams;
    final plasticKeptFromOceanGrams =
        plasticDivertedGrams * oceanLeakageFraction;
    final hazardousDivertedGrams = hazardous * averageHazardousItemGrams;
    final co2SavedKg = (plasticDivertedGrams / 1000) * co2SavedPerKgRecycled +
        (hazardousDivertedGrams / 1000) * co2SavedPerKgHazardousDiverted;

    return ImpactSnapshot(
      totalPredictions: total,
      organicCount: organic,
      recyclableCount: recyclable,
      hazardousCount: hazardous,
      plasticDivertedGrams: plasticDivertedGrams,
      plasticKeptFromOceanGrams: plasticKeptFromOceanGrams,
      hazardousDivertedGrams: hazardousDivertedGrams,
      co2SavedKg: co2SavedKg,
    );
  }

  static ImpactSnapshot fromHistory(Iterable<String> labels) {
    var o = 0, r = 0, h = 0;
    for (final name in labels) {
      final wl = WasteLabel.tryParseName(name);
      if (wl == null) continue;
      switch (wl) {
        case WasteLabel.organic:
          o++;
          break;
        case WasteLabel.recyclable:
          r++;
          break;
        case WasteLabel.hazardous:
          h++;
          break;
      }
    }
    return fromCounts(organic: o, recyclable: r, hazardous: h);
  }
}
