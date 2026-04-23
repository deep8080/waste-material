import 'dart:convert';
import 'dart:io';

import 'package:path/path.dart' as p;
import 'package:path_provider/path_provider.dart';

import '../models/prediction_record.dart';

/// Persists prediction history as JSON in app documents (fully offline).
class PredictionStore {
  PredictionStore._();
  static final PredictionStore instance = PredictionStore._();

  static const _fileName = 'waste_prediction_history.json';

  Future<File> _file() async {
    final dir = await getApplicationDocumentsDirectory();
    return File(p.join(dir.path, _fileName));
  }

  Future<List<PredictionRecord>> loadAll() async {
    try {
      final f = await _file();
      if (!await f.exists()) return [];
      final raw = await f.readAsString();
      final list = jsonDecode(raw) as List<dynamic>;
      return list
          .map((e) => PredictionRecord.fromJson(Map<String, dynamic>.from(e as Map)))
          .toList();
    } catch (_) {
      return [];
    }
  }

  Future<void> append(PredictionRecord record) async {
    final all = await loadAll();
    all.insert(0, record);
    final f = await _file();
    final encoded = jsonEncode(all.map((e) => e.toJson()).toList());
    await f.writeAsString(encoded);
  }

  Future<void> clear() async {
    final f = await _file();
    if (await f.exists()) await f.delete();
  }
}
