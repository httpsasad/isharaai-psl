import 'package:flutter/material.dart';
import 'package:provider/provider.dart';

import '../services/api_client.dart';

/// Learning progress. NOTE: honest placeholder — the backend progress
/// endpoint is not part of the current API contract, so these numbers are
/// local demo values, clearly labelled, not real user data.
/// TODO: wire to a real endpoint (e.g. GET /api/learn/progress) when the
/// backend exposes one; persist quiz results via submitQuiz meanwhile.
class ProgressScreen extends StatelessWidget {
  const ProgressScreen({super.key});

  @override
  Widget build(BuildContext context) {
    final user = context.read<ApiClient>().currentUser;
    const demoStats = <(String, String, IconData)>[
      ('Signs learned', '12 / 50', Icons.sign_language),
      ('Quizzes taken', '3', Icons.quiz),
      ('Best quiz score', '80%', Icons.emoji_events),
      ('Day streak', '4 days', Icons.local_fire_department),
    ];
    return Scaffold(
      appBar: AppBar(title: const Text('My progress')),
      body: Padding(
        padding: const EdgeInsets.all(16),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            Text(
              user == null ? 'Guest (offline demo)' : 'Assalam o Alaikum, ${user.name}',
              style: Theme.of(context).textTheme.titleLarge,
            ),
            const SizedBox(height: 8),
            const Text(
              'Demo numbers below — real progress tracking is pending a '
              'backend progress endpoint.',
            ),
            const SizedBox(height: 16),
            Expanded(
              child: GridView.count(
                crossAxisCount: 2,
                mainAxisSpacing: 12,
                crossAxisSpacing: 12,
                children: demoStats
                    .map((s) => Card(
                          child: Column(
                            mainAxisAlignment: MainAxisAlignment.center,
                            children: [
                              Icon(s.$3,
                                  size: 36, color: Colors.teal.shade700),
                              const SizedBox(height: 8),
                              Text(s.$2,
                                  style: Theme.of(context)
                                      .textTheme
                                      .headlineSmall),
                              Text(s.$1),
                            ],
                          ),
                        ))
                    .toList(),
              ),
            ),
          ],
        ),
      ),
    );
  }
}
