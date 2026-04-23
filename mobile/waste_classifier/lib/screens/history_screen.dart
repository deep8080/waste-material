import 'package:flutter/material.dart';
import 'package:intl/intl.dart';

import '../models/waste_bin_info.dart';
import '../models/prediction_record.dart';
import '../services/prediction_store.dart';

class HistoryScreen extends StatefulWidget {
  const HistoryScreen({super.key});

  static const routeName = '/history';

  @override
  State<HistoryScreen> createState() => _HistoryScreenState();
}

class _HistoryScreenState extends State<HistoryScreen> {
  List<PredictionRecord> _items = [];
  bool _loading = true;

  @override
  void initState() {
    super.initState();
    _load();
  }

  Future<void> _load() async {
    setState(() => _loading = true);
    final list = await PredictionStore.instance.loadAll();
    if (mounted) {
      setState(() {
        _items = list;
        _loading = false;
      });
    }
  }

  Future<void> _clear() async {
    final ok = await showDialog<bool>(
      context: context,
      builder: (ctx) => AlertDialog(
        title: const Text('Clear history?'),
        content: const Text(
          'This removes all saved predictions from this device.',
        ),
        actions: [
          TextButton(
            onPressed: () => Navigator.pop(ctx, false),
            child: const Text('Cancel'),
          ),
          FilledButton(
            onPressed: () => Navigator.pop(ctx, true),
            child: const Text('Clear'),
          ),
        ],
      ),
    );
    if (ok != true) return;
    await PredictionStore.instance.clear();
    await _load();
  }

  @override
  Widget build(BuildContext context) {
    final fmt = DateFormat.MMMd().add_jm();

    return Scaffold(
      appBar: AppBar(
        title: const Text('History'),
        actions: [
          if (_items.isNotEmpty)
            IconButton(
              icon: const Icon(Icons.delete_outline),
              onPressed: _clear,
              tooltip: 'Clear all',
            ),
        ],
      ),
      body: RefreshIndicator(
        onRefresh: _load,
        child: _loading
            ? ListView(
                children: const [
                  SizedBox(height: 120),
                  Center(child: CircularProgressIndicator()),
                ],
              )
            : _items.isEmpty
                ? ListView(
                    physics: const AlwaysScrollableScrollPhysics(),
                    children: const [
                      SizedBox(height: 80),
                      ListTile(
                        title: Text('No predictions yet'),
                        subtitle: Text(
                          'Run live camera classification and tap the bookmark icon to save.',
                        ),
                      ),
                    ],
                  )
                : ListView.builder(
                    physics: const AlwaysScrollableScrollPhysics(),
                    padding: const EdgeInsets.symmetric(vertical: 8),
                    itemCount: _items.length,
                    itemBuilder: (context, i) {
                      final r = _items[i];
                      final wl = WasteLabel.tryParseName(r.label);
                      final color = wl?.accentColor ?? Colors.grey;
                      return ListTile(
                        leading: CircleAvatar(
                          backgroundColor: color.withValues(alpha: 0.25),
                          child: Text(
                            wl?.emoji ?? '?',
                            style: const TextStyle(fontSize: 20),
                          ),
                        ),
                        title: Text(
                          '${r.label} · ${(r.confidence * 100).toStringAsFixed(1)}%',
                          style: const TextStyle(fontWeight: FontWeight.w600),
                        ),
                        subtitle: Text(fmt.format(r.createdAt)),
                        trailing: wl != null
                            ? Chip(
                                label: Text(
                                  '${wl.binColorName} bin',
                                  style: const TextStyle(fontSize: 11),
                                ),
                                visualDensity: VisualDensity.compact,
                                backgroundColor:
                                    color.withValues(alpha: 0.2),
                              )
                            : null,
                      );
                    },
                  ),
      ),
    );
  }
}
