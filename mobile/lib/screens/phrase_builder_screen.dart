import 'package:flutter/material.dart';
import 'package:provider/provider.dart';

import '../models/phrase.dart';
import '../models/sign.dart';
import '../services/api_client.dart';
import '../services/sign_catalog.dart';
import '../services/tts_service.dart';

/// Tap signs to build a phrase, speak it, and optionally save it via the
/// phrases API (POST /api/phrases).
class PhraseBuilderScreen extends StatefulWidget {
  const PhraseBuilderScreen({super.key});

  @override
  State<PhraseBuilderScreen> createState() => _PhraseBuilderScreenState();
}

class _PhraseBuilderScreenState extends State<PhraseBuilderScreen> {
  late Future<List<Sign>> _signs;
  final List<Sign> _selected = [];
  String? _status;

  @override
  void initState() {
    super.initState();
    _signs = loadSignCatalog(context.read<ApiClient>());
  }

  String get _englishText => _selected.map((s) => s.english).join(' ');
  String get _urduText => _selected.map((s) => s.romanUrdu).join(' ');

  Future<void> _save() async {
    if (_selected.isEmpty) return;
    try {
      await context.read<ApiClient>().createPhrase(Phrase(
            text: _englishText,
            signSlugs: _selected.map((s) => s.slug).toList(),
          ));
      if (!mounted) return;
      setState(() => _status = 'Phrase saved.');
    } catch (e) {
      if (!mounted) return;
      setState(() => _status = 'Could not save (backend offline?): $e');
    }
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(title: const Text('Phrase builder')),
      body: FutureBuilder<List<Sign>>(
        future: _signs,
        builder: (context, snapshot) {
          if (snapshot.connectionState == ConnectionState.waiting) {
            return const Center(child: CircularProgressIndicator());
          }
          final signs = snapshot.data ?? const <Sign>[];
          return Padding(
            padding: const EdgeInsets.all(16),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: [
                Container(
                  padding: const EdgeInsets.all(16),
                  decoration: BoxDecoration(
                    color: Colors.teal.shade50,
                    borderRadius: BorderRadius.circular(12),
                  ),
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Text(
                        _selected.isEmpty
                            ? 'Tap signs below to build a phrase'
                            : _englishText,
                        style: Theme.of(context).textTheme.titleLarge,
                      ),
                      if (_selected.isNotEmpty) Text(_urduText),
                    ],
                  ),
                ),
                const SizedBox(height: 12),
                Row(
                  children: [
                    Expanded(
                      child: FilledButton.icon(
                        onPressed: _selected.isEmpty
                            ? null
                            : () => context
                                .read<TtsService>()
                                .speak(_urduText, urdu: true),
                        icon: const Icon(Icons.volume_up),
                        label: const Text('Speak'),
                      ),
                    ),
                    const SizedBox(width: 8),
                    Expanded(
                      child: OutlinedButton.icon(
                        onPressed: _selected.isEmpty ? null : _save,
                        icon: const Icon(Icons.save),
                        label: const Text('Save'),
                      ),
                    ),
                    IconButton(
                      tooltip: 'Clear',
                      onPressed: _selected.isEmpty
                          ? null
                          : () => setState(_selected.clear),
                      icon: const Icon(Icons.clear_all),
                    ),
                  ],
                ),
                if (_status != null) ...[
                  const SizedBox(height: 8),
                  Text(_status!),
                ],
                const SizedBox(height: 16),
                Expanded(
                  child: SingleChildScrollView(
                    child: Wrap(
                      spacing: 8,
                      runSpacing: 8,
                      children: signs
                          .map((sign) => ActionChip(
                                label: Text(sign.english),
                                onPressed: () =>
                                    setState(() => _selected.add(sign)),
                              ))
                          .toList(),
                    ),
                  ),
                ),
              ],
            ),
          );
        },
      ),
    );
  }
}
