import 'package:flutter/material.dart';
import 'package:provider/provider.dart';

import '../services/api_client.dart';
import '../services/tts_service.dart';

/// Emergency phrases in very large text with one-tap speak — designed to
/// be shown to / heard by a bystander. Built-in fallback list works fully
/// offline; backend list (GET /api/emergency) replaces it when reachable.
class EmergencyScreen extends StatefulWidget {
  const EmergencyScreen({super.key});

  @override
  State<EmergencyScreen> createState() => _EmergencyScreenState();
}

class _EmergencyScreenState extends State<EmergencyScreen> {
  static const _fallback = [
    EmergencyPhrase('help', 'I need help', 'Mujhe madad chahiye'),
    EmergencyPhrase('hospital', 'Take me to a hospital',
        'Mujhe aspataal le jayein'),
    EmergencyPhrase('doctor', 'Call a doctor', 'Doctor ko bulayein'),
    EmergencyPhrase('police', 'Call the police', 'Police ko bulayein'),
    EmergencyPhrase('pain', 'I am in pain', 'Mujhe dard ho raha hai'),
    EmergencyPhrase('emergency', 'This is an emergency',
        'Yeh hangami surat hai'),
  ];

  List<EmergencyPhrase> _phrases = _fallback;
  EmergencyPhrase? _shown;

  @override
  void initState() {
    super.initState();
    _load();
  }

  Future<void> _load() async {
    try {
      final phrases = await context.read<ApiClient>().getEmergency();
      if (!mounted || phrases.isEmpty) return;
      setState(() => _phrases = phrases);
    } catch (_) {
      // Keep offline fallback.
    }
  }

  @override
  Widget build(BuildContext context) {
    final shown = _shown;
    return Scaffold(
      appBar: AppBar(
        title: const Text('Emergency'),
        backgroundColor: Colors.red.shade700,
        foregroundColor: Colors.white,
      ),
      body: Padding(
        padding: const EdgeInsets.all(16),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            if (shown != null)
              Container(
                padding: const EdgeInsets.all(20),
                decoration: BoxDecoration(
                  color: Colors.red.shade50,
                  border: Border.all(color: Colors.red.shade700, width: 2),
                  borderRadius: BorderRadius.circular(16),
                ),
                child: Column(
                  children: [
                    Text(shown.english,
                        textAlign: TextAlign.center,
                        style: const TextStyle(
                            fontSize: 34, fontWeight: FontWeight.bold)),
                    const SizedBox(height: 8),
                    Text(shown.romanUrdu,
                        textAlign: TextAlign.center,
                        style: const TextStyle(fontSize: 26)),
                    const SizedBox(height: 12),
                    FilledButton.icon(
                      onPressed: () => context
                          .read<TtsService>()
                          .speak(shown.romanUrdu, urdu: true),
                      icon: const Icon(Icons.volume_up),
                      label: const Text('Speak loudly'),
                    ),
                  ],
                ),
              ),
            const SizedBox(height: 16),
            Expanded(
              child: ListView(
                children: _phrases
                    .map((p) => Card(
                          child: ListTile(
                            title: Text(p.english,
                                style: const TextStyle(fontSize: 20)),
                            subtitle: Text(p.romanUrdu),
                            trailing: const Icon(Icons.campaign),
                            onTap: () {
                              setState(() => _shown = p);
                              context
                                  .read<TtsService>()
                                  .speak(p.romanUrdu, urdu: true);
                            },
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
