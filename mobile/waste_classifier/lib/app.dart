import 'package:flutter/material.dart';

import 'screens/camera_screen.dart';
import 'screens/history_screen.dart';
import 'screens/home_screen.dart';
import 'screens/impact_screen.dart';

class WasteClassifierApp extends StatelessWidget {
  const WasteClassifierApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Waste Classifier',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(
        colorScheme: ColorScheme.fromSeed(
          seedColor: const Color(0xFF10B981),
          brightness: Brightness.dark,
        ),
        useMaterial3: true,
        appBarTheme: const AppBarTheme(centerTitle: true),
      ),
      initialRoute: HomeScreen.routeName,
      routes: {
        HomeScreen.routeName: (_) => const HomeScreen(),
        CameraScreen.routeName: (_) => const CameraScreen(),
        HistoryScreen.routeName: (_) => const HistoryScreen(),
        ImpactScreen.routeName: (_) => const ImpactScreen(),
      },
    );
  }
}
