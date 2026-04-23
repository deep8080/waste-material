import 'package:flutter/material.dart';

import '../services/tflite_classifier_service.dart';
import 'camera_screen.dart';
import 'history_screen.dart';
import 'impact_screen.dart';

class HomeScreen extends StatefulWidget {
  const HomeScreen({super.key});

  static const routeName = '/';

  @override
  State<HomeScreen> createState() => _HomeScreenState();
}

class _HomeScreenState extends State<HomeScreen> {
  bool _loading = true;
  String? _loadError;

  @override
  void initState() {
    super.initState();
    _primeModel();
  }

  Future<void> _primeModel() async {
    setState(() {
      _loading = true;
      _loadError = null;
    });
    try {
      await wasteClassifier.ensureLoaded();
    } catch (e) {
      _loadError =
          'Could not load TFLite model. Add assets/models/waste_mobilenet_v2.tflite '
          '(see mobile/waste_classifier/assets/models/README.txt). Details: $e';
    }
    if (mounted) {
      setState(() => _loading = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(title: const Text('Waste Classifier')),
      body: ListView(
        padding: const EdgeInsets.all(20),
        children: [
          Text(
            'Smart sorting — offline',
            style: Theme.of(context).textTheme.headlineSmall?.copyWith(
                  fontWeight: FontWeight.bold,
                ),
          ),
          const SizedBox(height: 8),
          Text(
            'MobileNetV2 runs entirely on your phone. '
            'Green = Organic, Blue = Recyclable, Red = Hazardous.',
            style: Theme.of(context).textTheme.bodyMedium?.copyWith(
                  color: Colors.white70,
                  height: 1.4,
                ),
          ),
          const SizedBox(height: 20),
          if (_loading)
            const LinearProgressIndicator()
          else if (_loadError != null)
            Card(
              color: Colors.red.shade900.withValues(alpha: 0.35),
              child: Padding(
                padding: const EdgeInsets.all(16),
                child: Text(
                  _loadError!,
                  style: const TextStyle(color: Colors.white70, height: 1.35),
                ),
              ),
            )
          else
            Card(
              color: Colors.green.shade900.withValues(alpha: 0.25),
              child: const ListTile(
                leading: Icon(Icons.check_circle, color: Colors.lightGreenAccent),
                title: Text('Model ready'),
                subtitle: Text('Camera classification is available offline.'),
              ),
            ),
          const SizedBox(height: 24),
          _NavTile(
            icon: Icons.camera_alt_rounded,
            title: 'Live camera classify',
            subtitle: 'Real-time preview + on-device inference',
            enabled: !_loading && _loadError == null,
            onTap: () => Navigator.pushNamed(context, CameraScreen.routeName),
          ),
          _NavTile(
            icon: Icons.history,
            title: 'Prediction history',
            subtitle: 'Stored only on this device',
            onTap: () => Navigator.pushNamed(context, HistoryScreen.routeName),
          ),
          _NavTile(
            icon: Icons.energy_savings_leaf,
            title: 'CO₂ impact tracker',
            subtitle: 'Educational estimate from your history',
            onTap: () => Navigator.pushNamed(context, ImpactScreen.routeName),
          ),
          const SizedBox(height: 24),
          TextButton.icon(
            onPressed: _loading ? null : _primeModel,
            icon: const Icon(Icons.refresh),
            label: const Text('Reload model'),
          ),
        ],
      ),
    );
  }
}

class _NavTile extends StatelessWidget {
  const _NavTile({
    required this.icon,
    required this.title,
    required this.subtitle,
    required this.onTap,
    this.enabled = true,
  });

  final IconData icon;
  final String title;
  final String subtitle;
  final VoidCallback onTap;
  final bool enabled;

  @override
  Widget build(BuildContext context) {
    return Card(
      margin: const EdgeInsets.only(bottom: 12),
      child: ListTile(
        leading: Icon(icon, size: 32, color: enabled ? null : Colors.white24),
        title: Text(title),
        subtitle: Text(subtitle),
        trailing: const Icon(Icons.chevron_right),
        onTap: enabled ? onTap : null,
      ),
    );
  }
}
