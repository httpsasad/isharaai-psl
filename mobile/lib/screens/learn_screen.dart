import 'package:flutter/material.dart';
import 'package:provider/provider.dart';

import '../models/sign.dart';
import '../services/api_client.dart';
import '../services/sign_catalog.dart';
import '../services/tts_service.dart';
import '../widgets/sign_card.dart';
import 'contribute_screen.dart';
import 'quiz_screen.dart';

/// Learn: sign catalog grouped by category (backend, or bundled
/// assets/signs.json offline), plus quiz and contribute entry points.
class LearnScreen extends StatefulWidget {
  const LearnScreen({super.key});

  @override
  State<LearnScreen> createState() => _LearnScreenState();
}

class _LearnScreenState extends State<LearnScreen> {
  late Future<List<Sign>> _signs;

  @override
  void initState() {
    super.initState();
    _signs = loadSignCatalog(context.read<ApiClient>());
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(title: const Text('Learn signs')),
      body: FutureBuilder<List<Sign>>(
        future: _signs,
        builder: (context, snapshot) {
          if (snapshot.connectionState == ConnectionState.waiting) {
            return const Center(child: CircularProgressIndicator());
          }
          if (snapshot.hasError) {
            return Center(child: Text('Could not load signs: ${snapshot.error}'));
          }
          final signs = snapshot.data ?? const <Sign>[];
          final categories = <String, List<Sign>>{};
          for (final s in signs) {
            categories.putIfAbsent(s.category, () => []).add(s);
          }
          final tts = context.read<TtsService>();
          return ListView(
            padding: const EdgeInsets.all(12),
            children: [
              Row(
                children: [
                  Expanded(
                    child: FilledButton.icon(
                      onPressed: () => Navigator.of(context).push(
                        MaterialPageRoute(
                            builder: (_) => const QuizScreen()),
                      ),
                      icon: const Icon(Icons.quiz),
                      label: const Text('Take a quiz'),
                    ),
                  ),
                  const SizedBox(width: 12),
                  Expanded(
                    child: OutlinedButton.icon(
                      onPressed: () => Navigator.of(context).push(
                        MaterialPageRoute(
                            builder: (_) => const ContributeScreen()),
                      ),
                      icon: const Icon(Icons.volunteer_activism),
                      label: const Text('Contribute'),
                    ),
                  ),
                ],
              ),
              const SizedBox(height: 12),
              for (final entry in categories.entries) ...[
                Padding(
                  padding: const EdgeInsets.symmetric(vertical: 8),
                  child: Text(
                    entry.key[0].toUpperCase() + entry.key.substring(1),
                    style: Theme.of(context).textTheme.titleLarge,
                  ),
                ),
                ...entry.value.map((sign) => SignCard(
                      sign: sign,
                      onSpeak: () =>
                          tts.speak(sign.romanUrdu, urdu: true),
                    )),
              ],
            ],
          );
        },
      ),
    );
  }
}
