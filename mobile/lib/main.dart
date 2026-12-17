import 'package:flutter/material.dart';
import 'package:provider/provider.dart';

import 'screens/emergency_screen.dart';
import 'screens/learn_screen.dart';
import 'screens/login_screen.dart';
import 'screens/phrase_builder_screen.dart';
import 'screens/progress_screen.dart';
import 'screens/recognition_screen.dart';
import 'services/api_client.dart';
import 'services/tflite_service.dart';
import 'services/tts_service.dart';

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  final api = ApiClient();
  await api.loadToken();
  final tflite = TfliteService();
  // Fails gracefully while no alphabet .tflite is bundled; alphabet
  // recognition uses the backend image endpoint (primary path).
  await tflite.tryLoad();
  runApp(IsharaApp(api: api, tflite: tflite));
}

class IsharaApp extends StatelessWidget {
  final ApiClient api;
  final TfliteService tflite;
  const IsharaApp({super.key, required this.api, required this.tflite});

  @override
  Widget build(BuildContext context) {
    // Deep teal + amber, matching the web frontend.
    final scheme = ColorScheme.fromSeed(
      seedColor: Colors.teal.shade800,
      secondary: Colors.amber.shade700,
    );
    return MultiProvider(
      providers: [
        Provider<ApiClient>.value(value: api),
        Provider<TfliteService>.value(value: tflite),
        Provider<TtsService>(create: (_) => TtsService()),
      ],
      child: MaterialApp(
        title: 'IsharaAI',
        debugShowCheckedModeBanner: false,
        theme: ThemeData(
          colorScheme: scheme,
          useMaterial3: true,
          appBarTheme: AppBarTheme(
            backgroundColor: Colors.teal.shade800,
            foregroundColor: Colors.white,
          ),
          filledButtonTheme: FilledButtonThemeData(
            style: FilledButton.styleFrom(
              backgroundColor: Colors.teal.shade700,
              foregroundColor: Colors.white,
            ),
          ),
        ),
        initialRoute: '/',
        routes: {
          '/': (_) => const LoginScreen(),
          '/home': (_) => const HomeShell(),
        },
      ),
    );
  }
}

/// Bottom-navigation shell: Recognize / Learn / Phrases / Emergency / Progress.
/// (Quiz and Contribute are reached from Learn.)
class HomeShell extends StatefulWidget {
  const HomeShell({super.key});

  @override
  State<HomeShell> createState() => _HomeShellState();
}

class _HomeShellState extends State<HomeShell> {
  int _index = 0;

  static const _screens = [
    RecognitionScreen(),
    LearnScreen(),
    PhraseBuilderScreen(),
    EmergencyScreen(),
    ProgressScreen(),
  ];

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      body: IndexedStack(index: _index, children: _screens),
      bottomNavigationBar: NavigationBar(
        selectedIndex: _index,
        onDestinationSelected: (i) => setState(() => _index = i),
        destinations: const [
          NavigationDestination(
              icon: Icon(Icons.sign_language), label: 'Recognize'),
          NavigationDestination(icon: Icon(Icons.school), label: 'Learn'),
          NavigationDestination(
              icon: Icon(Icons.chat_bubble_outline), label: 'Phrases'),
          NavigationDestination(
              icon: Icon(Icons.emergency), label: 'Emergency'),
          NavigationDestination(
              icon: Icon(Icons.trending_up), label: 'Progress'),
        ],
      ),
    );
  }
}
