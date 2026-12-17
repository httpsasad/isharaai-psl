import 'dart:typed_data';

import 'package:flutter/material.dart';
import 'package:image_picker/image_picker.dart';
import 'package:provider/provider.dart';

import '../services/api_client.dart';
import '../services/landmark_service.dart';
import '../services/tflite_service.dart';
import '../services/tts_service.dart';
import '../widgets/confidence_bar.dart';

/// Recognition, two clearly-separated paths:
///
/// 1. PRIMARY — static PSL alphabet (fingerspelling) photo recognition.
///    This is the real trained model, served by the backend
///    `POST /api/recognize/image`. Take/choose a photo of a handshape.
///    (On-device TFLite alphabet inference is the integration point in
///    TfliteService once the model is exported.)
/// 2. PIPELINE-READY ONLY — dynamic landmark-sequence signs. No trained
///    dynamic model yet; the demo-sequence button exercises the pipeline
///    against the backend and the result is labelled with its
///    model_status so it is never mistaken for a trained prediction.
class RecognitionScreen extends StatefulWidget {
  const RecognitionScreen({super.key});

  @override
  State<RecognitionScreen> createState() => _RecognitionScreenState();
}

class _RecognitionScreenState extends State<RecognitionScreen> {
  final LandmarkSource _demoSource = DemoLandmarkSource();
  final ImagePicker _picker = ImagePicker();

  RecognitionResult? _result;
  Uint8List? _photoBytes;
  bool _busy = false;
  String? _error;

  /// True when the shown result came from the synthetic demo sequence.
  bool _usedDemoSequence = false;

  @override
  void dispose() {
    _demoSource.dispose();
    super.dispose();
  }

  Future<void> _pickAndRecognize(ImageSource source) async {
    final picked = await _picker.pickImage(source: source, maxWidth: 1024);
    if (picked == null) return; // user cancelled
    final bytes = await picked.readAsBytes();
    if (!mounted) return;
    setState(() {
      _photoBytes = bytes;
      _busy = true;
      _error = null;
      _usedDemoSequence = false;
    });
    try {
      final result = await context.read<TfliteService>().recognizeAlphabetImage(
            bytes,
            context.read<ApiClient>(),
            filename: picked.name,
          );
      if (!mounted) return;
      setState(() => _result = result);
    } catch (e) {
      if (!mounted) return;
      setState(() => _error =
          'Alphabet recognition failed — is the backend running with '
          'POST /api/recognize/image at '
          '${context.read<ApiClient>().baseUrl}? ($e)');
    } finally {
      if (mounted) setState(() => _busy = false);
    }
  }

  Future<void> _recognizeDemoSequence() async {
    setState(() {
      _busy = true;
      _error = null;
      _photoBytes = null;
    });
    try {
      final frames = await _demoSource.captureSequence();
      final result = await context
          .read<TfliteService>()
          .recognizeSequence(frames, context.read<ApiClient>());
      if (!mounted) return;
      setState(() {
        _result = result;
        _usedDemoSequence = true;
      });
    } catch (e) {
      if (!mounted) return;
      setState(() => _error =
          'Sequence pipeline check failed — backend unreachable. ($e)');
    } finally {
      if (mounted) setState(() => _busy = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    final result = _result;
    return Scaffold(
      appBar: AppBar(title: const Text('Recognize')),
      body: SingleChildScrollView(
        padding: const EdgeInsets.all(16),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            // ---- Primary: alphabet photo recognition -------------------
            Text('Alphabet sign (photo)',
                style: Theme.of(context).textTheme.titleLarge),
            const Text(
              'Trained static PSL alphabet classifier via the backend. '
              'Photograph one handshape.',
            ),
            const SizedBox(height: 12),
            if (_photoBytes != null)
              ClipRRect(
                borderRadius: BorderRadius.circular(16),
                child: Image.memory(_photoBytes!,
                    height: 240, fit: BoxFit.cover),
              )
            else
              AspectRatio(
                aspectRatio: 4 / 3,
                child: Container(
                  decoration: BoxDecoration(
                    color: Colors.teal.shade900,
                    borderRadius: BorderRadius.circular(16),
                  ),
                  child: const Column(
                    mainAxisAlignment: MainAxisAlignment.center,
                    children: [
                      Icon(Icons.sign_language,
                          color: Colors.white70, size: 48),
                      SizedBox(height: 8),
                      Text('No photo yet',
                          style: TextStyle(color: Colors.white70)),
                    ],
                  ),
                ),
              ),
            const SizedBox(height: 12),
            Row(
              children: [
                Expanded(
                  child: FilledButton.icon(
                    onPressed: _busy
                        ? null
                        : () => _pickAndRecognize(ImageSource.camera),
                    icon: const Icon(Icons.photo_camera),
                    label: const Text('Take photo'),
                  ),
                ),
                const SizedBox(width: 12),
                Expanded(
                  child: OutlinedButton.icon(
                    onPressed: _busy
                        ? null
                        : () => _pickAndRecognize(ImageSource.gallery),
                    icon: const Icon(Icons.photo_library),
                    label: const Text('Choose photo'),
                  ),
                ),
              ],
            ),
            if (_busy) ...[
              const SizedBox(height: 12),
              const LinearProgressIndicator(),
            ],
            if (_error != null) ...[
              const SizedBox(height: 12),
              Text(_error!, style: const TextStyle(color: Colors.red)),
            ],
            if (result != null) ...[
              const SizedBox(height: 20),
              Text(
                result.english.isEmpty
                    ? result.predictedSign
                    : result.english,
                style: Theme.of(context).textTheme.headlineMedium,
              ),
              if (result.urdu.isNotEmpty)
                Text(result.urdu,
                    style: Theme.of(context).textTheme.titleMedium),
              const SizedBox(height: 8),
              ConfidenceBar(confidence: result.confidence),
              const SizedBox(height: 8),
              Text(
                'Model: ${result.modelStatus}'
                '${_usedDemoSequence ? ' · synthetic demo sequence (not a real sign)' : ''}',
                style: Theme.of(context).textTheme.bodySmall,
              ),
              const SizedBox(height: 12),
              ...result.top3.map((t) => Padding(
                    padding: const EdgeInsets.symmetric(vertical: 4),
                    child: Row(
                      children: [
                        SizedBox(width: 130, child: Text(t.slug)),
                        Expanded(
                            child: ConfidenceBar(confidence: t.confidence)),
                      ],
                    ),
                  )),
              const SizedBox(height: 12),
              OutlinedButton.icon(
                onPressed: () => context.read<TtsService>().speak(
                      result.urdu.isNotEmpty ? result.urdu : result.english,
                      urdu: result.urdu.isNotEmpty,
                    ),
                icon: const Icon(Icons.volume_up),
                label: const Text('Speak result'),
              ),
            ],
            const Divider(height: 40),
            // ---- Secondary: dynamic sequence, pipeline-ready only ------
            Text('Dynamic signs (sequence)',
                style: Theme.of(context).textTheme.titleLarge),
            const Text(
              'Pipeline-ready only — no trained dynamic model yet. '
              'This sends a synthetic landmark sequence to check the '
              'pipeline end-to-end; it does not recognize a real sign.',
            ),
            const SizedBox(height: 12),
            OutlinedButton.icon(
              onPressed: _busy ? null : _recognizeDemoSequence,
              icon: const Icon(Icons.play_arrow),
              label: const Text('Send demo sequence (pipeline check)'),
            ),
          ],
        ),
      ),
    );
  }
}
