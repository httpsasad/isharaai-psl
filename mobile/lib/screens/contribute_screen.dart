import 'package:flutter/material.dart';
import 'package:provider/provider.dart';

import '../models/sign.dart';
import '../services/api_client.dart';
import '../services/landmark_service.dart';
import '../services/sign_catalog.dart';

/// Contribute a labelled landmark sequence to grow the PSL dataset.
/// Camera capture is pending MediaPipe integration, so for now this sends
/// a synthetic demo sequence and says so — the API path (POST
/// /api/contribute with explicit consent) is fully exercised.
class ContributeScreen extends StatefulWidget {
  const ContributeScreen({super.key});

  @override
  State<ContributeScreen> createState() => _ContributeScreenState();
}

class _ContributeScreenState extends State<ContributeScreen> {
  late Future<List<Sign>> _signs;
  String? _slug;
  bool _consent = false;
  bool _busy = false;
  String? _status;

  @override
  void initState() {
    super.initState();
    _signs = loadSignCatalog(context.read<ApiClient>());
  }

  Future<void> _submit() async {
    if (_slug == null || !_consent) return;
    setState(() {
      _busy = true;
      _status = null;
    });
    try {
      // TODO(camera): replace DemoLandmarkSource with the real
      // MediaPipeLandmarkSource capture once integrated.
      final frames = await DemoLandmarkSource().captureSequence();
      await context.read<ApiClient>().contribute(
            slug: _slug!,
            frames: frames,
            consent: _consent,
          );
      if (!mounted) return;
      setState(() => _status =
          'Thanks! Demo sequence submitted for "$_slug". '
          '(Real camera capture pending MediaPipe.)');
    } catch (e) {
      if (!mounted) return;
      setState(() => _status = 'Submission failed (backend offline?): $e');
    } finally {
      if (mounted) setState(() => _busy = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(title: const Text('Contribute a sign')),
      body: FutureBuilder<List<Sign>>(
        future: _signs,
        builder: (context, snapshot) {
          if (snapshot.connectionState == ConnectionState.waiting) {
            return const Center(child: CircularProgressIndicator());
          }
          final signs = snapshot.data ?? const <Sign>[];
          return Padding(
            padding: const EdgeInsets.all(20),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: [
                const Text(
                  'Help grow the Pakistan Sign Language dataset. Pick a '
                  'sign and submit a landmark sequence (no video leaves '
                  'your phone — only hand landmarks).',
                ),
                const SizedBox(height: 20),
                DropdownButtonFormField<String>(
                  value: _slug,
                  decoration: const InputDecoration(
                      labelText: 'Sign', border: OutlineInputBorder()),
                  items: signs
                      .map((s) => DropdownMenuItem(
                            value: s.slug,
                            child: Text('${s.english} (${s.romanUrdu})'),
                          ))
                      .toList(),
                  onChanged: (v) => setState(() => _slug = v),
                ),
                const SizedBox(height: 12),
                CheckboxListTile(
                  value: _consent,
                  onChanged: (v) => setState(() => _consent = v ?? false),
                  title: const Text(
                      'I consent to this landmark data being used to train '
                      'the IsharaAI model.'),
                  controlAffinity: ListTileControlAffinity.leading,
                ),
                const SizedBox(height: 12),
                FilledButton.icon(
                  onPressed:
                      (_busy || _slug == null || !_consent) ? null : _submit,
                  icon: const Icon(Icons.upload),
                  label: Text(_busy
                      ? 'Submitting…'
                      : 'Submit demo sequence'),
                ),
                if (_status != null) ...[
                  const SizedBox(height: 12),
                  Text(_status!),
                ],
              ],
            ),
          );
        },
      ),
    );
  }
}
