import 'package:flutter/material.dart';

import '../core/impact_calculator.dart';
import '../services/prediction_store.dart';

class ImpactScreen extends StatefulWidget {
  const ImpactScreen({super.key});

  static const routeName = '/impact';

  @override
  State<ImpactScreen> createState() => _ImpactScreenState();
}

class _ImpactScreenState extends State<ImpactScreen> {
  ImpactSnapshot? _snapshot;
  bool _loading = true;

  @override
  void initState() {
    super.initState();
    _load();
  }

  Future<void> _load() async {
    setState(() => _loading = true);
    final rows = await PredictionStore.instance.loadAll();
    final snap = ImpactCalculator.fromHistory(rows.map((e) => e.label));
    if (mounted) {
      setState(() {
        _snapshot = snap;
        _loading = false;
      });
    }
  }

  @override
  Widget build(BuildContext context) {
    final s = _snapshot;

    return Scaffold(
      appBar: AppBar(
        title: const Text('CO₂ impact'),
        actions: [
          IconButton(
            icon: const Icon(Icons.refresh),
            onPressed: _load,
          ),
        ],
      ),
      body: RefreshIndicator(
        onRefresh: _load,
        child: _loading || s == null
            ? ListView(
                children: const [
                  SizedBox(height: 120),
                  Center(child: CircularProgressIndicator()),
                ],
              )
            : ListView(
                padding: const EdgeInsets.all(20),
                physics: const AlwaysScrollableScrollPhysics(),
                children: [
                  Text(
                    'Educational tracker',
                    style: Theme.of(context).textTheme.titleLarge?.copyWith(
                          fontWeight: FontWeight.bold,
                        ),
                  ),
                  const SizedBox(height: 8),
                  Text(
                    'Estimates use the same coefficients as the web Impact page '
                    '(recyclables → plastic diversion & CO₂; hazardous → diverted mass). '
                    'Organic counts are shown but do not add to the CO₂ figure.',
                    style: Theme.of(context).textTheme.bodySmall?.copyWith(
                          color: Colors.white60,
                          height: 1.4,
                        ),
                  ),
                  const SizedBox(height: 20),
                  _MetricCard(
                    title: 'CO₂ equivalent saved (estimate)',
                    value: '${s.co2SavedKg.toStringAsFixed(3)} kg',
                    icon: Icons.energy_savings_leaf,
                    color: Colors.lightGreenAccent,
                  ),
                  _MetricCard(
                    title: 'Plastic diverted (modeled mass)',
                    value: '${s.plasticDivertedGrams.toStringAsFixed(1)} g',
                    subtitle:
                        '~${s.plasticKeptFromOceanGrams.toStringAsFixed(1)} g ocean leakage avoided',
                    icon: Icons.water_drop_outlined,
                    color: Colors.lightBlueAccent,
                  ),
                  _MetricCard(
                    title: 'Hazardous waste diverted (modeled mass)',
                    value: '${s.hazardousDivertedGrams.toStringAsFixed(1)} g',
                    icon: Icons.warning_amber_rounded,
                    color: Colors.redAccent,
                  ),
                  const SizedBox(height: 12),
                  Text(
                    'Predictions: ${s.totalPredictions}',
                    style: Theme.of(context).textTheme.titleMedium,
                  ),
                  const SizedBox(height: 8),
                  _CountRow(
                    label: 'Organic',
                    count: s.organicCount,
                    color: const Color(0xFF22C55E),
                  ),
                  _CountRow(
                    label: 'Recyclable',
                    count: s.recyclableCount,
                    color: const Color(0xFF3B82F6),
                  ),
                  _CountRow(
                    label: 'Hazardous',
                    count: s.hazardousCount,
                    color: const Color(0xFFEF4444),
                  ),
                ],
              ),
      ),
    );
  }
}

class _MetricCard extends StatelessWidget {
  const _MetricCard({
    required this.title,
    required this.value,
    required this.icon,
    required this.color,
    this.subtitle,
  });

  final String title;
  final String value;
  final String? subtitle;
  final IconData icon;
  final Color color;

  @override
  Widget build(BuildContext context) {
    return Card(
      margin: const EdgeInsets.only(bottom: 12),
      child: Padding(
        padding: const EdgeInsets.all(16),
        child: Row(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Icon(icon, size: 36, color: color),
            const SizedBox(width: 14),
            Expanded(
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text(
                    title,
                    style: Theme.of(context).textTheme.labelLarge?.copyWith(
                          color: Colors.white70,
                        ),
                  ),
                  const SizedBox(height: 6),
                  Text(
                    value,
                    style: Theme.of(context).textTheme.headlineSmall?.copyWith(
                          fontWeight: FontWeight.w800,
                        ),
                  ),
                  if (subtitle != null) ...[
                    const SizedBox(height: 4),
                    Text(
                      subtitle!,
                      style: Theme.of(context).textTheme.bodySmall?.copyWith(
                            color: Colors.white54,
                          ),
                    ),
                  ],
                ],
              ),
            ),
          ],
        ),
      ),
    );
  }
}

class _CountRow extends StatelessWidget {
  const _CountRow({
    required this.label,
    required this.count,
    required this.color,
  });

  final String label;
  final int count;
  final Color color;

  @override
  Widget build(BuildContext context) {
    return Padding(
      padding: const EdgeInsets.symmetric(vertical: 4),
      child: Row(
        children: [
          Container(
            width: 12,
            height: 12,
            decoration: BoxDecoration(
              color: color,
              shape: BoxShape.circle,
            ),
          ),
          const SizedBox(width: 10),
          Expanded(child: Text(label)),
          Text('$count', style: const TextStyle(fontWeight: FontWeight.bold)),
        ],
      ),
    );
  }
}
