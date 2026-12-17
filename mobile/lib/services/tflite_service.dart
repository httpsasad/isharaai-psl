import 'dart:convert';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:flutter/services.dart' show rootBundle;
import 'package:tflite_flutter/tflite_flutter.dart';

import 'api_client.dart';

/// On-device inference integration point for the STATIC PSL alphabet
/// (fingerspelling) image classifier — the real trained model.
///
/// Primary recognition path today is the backend:
/// photo → `POST /api/recognize/image` (see [ApiClient.recognizeImage]).
/// This service is where the same alphabet model runs on-device once it is
/// exported to TFLite and dropped in as
/// `assets/models/isharaai_alphabet.tflite` (placeholder slot only right
/// now — no .tflite file is bundled, and no accuracy is claimed for
/// on-device inference until the exported model is actually measured).
///
/// The DYNAMIC landmark-sequence model (30×126 → 50 signs) is
/// pipeline-ready only: there is no trained dynamic model and no
/// on-device sequence inference. [recognizeSequence] just forwards to the
/// backend sequence endpoint, whose `model_status` must be shown in the UI.
///
/// TODO(integration):
/// - Export the trained alphabet classifier to
///   assets/models/isharaai_alphabet.tflite; confirm its exact input shape
///   and preprocessing (size, colour order, normalisation) and set
///   [kAlphabetInputSize] / implement [preprocessImage] to match training.
/// - Verify tflite_flutter version/API against the installed Flutter SDK;
///   this skeleton was authored without an SDK and never compiled.
/// - Android: ensure `aaptOptions { noCompress 'tflite' }` (or current
///   equivalent) in android/app/build.gradle so the model isn't compressed.
class TfliteService {
  Interpreter? _interpreter;
  List<Map<String, dynamic>> _labels = const [];

  bool get isAvailable => _interpreter != null;

  static const String modelAsset = 'assets/models/isharaai_alphabet.tflite';
  static const String labelsAsset = 'assets/models/alphabet_labels.json';

  /// TODO: confirm against the exported model (common: 224 or 128).
  /// Placeholder value only — do not trust until verified with the export.
  static const int kAlphabetInputSize = 224;

  /// Try to load the alphabet model + labels. Returns false (never throws)
  /// when the model asset is absent, which is the current state.
  Future<bool> tryLoad() async {
    try {
      final raw = await rootBundle.loadString(labelsAsset);
      _labels = (jsonDecode(raw) as List)
          .map((e) => e as Map<String, dynamic>)
          .toList();
    } catch (_) {
      _labels = const [];
    }
    try {
      _interpreter = await Interpreter.fromAsset(modelAsset);
      return true;
    } catch (_) {
      _interpreter = null;
      return false;
    }
  }

  /// TODO(integration): decode [imageBytes] (JPEG/PNG), resize to
  /// [kAlphabetInputSize]², and normalise exactly as in training, returning
  /// a [1][H][W][3] float tensor. Needs an image-decoding dependency
  /// (e.g. package:image) — deliberately not added until the exported
  /// model's preprocessing is known, to avoid guessing it wrong.
  List<List<List<List<double>>>> preprocessImage(Uint8List imageBytes) {
    throw UnimplementedError(
        'Alphabet image preprocessing pending exported-model spec.');
  }

  /// Run on-device alphabet inference on a preprocessed tensor.
  /// Throws StateError if the model isn't loaded.
  RecognitionResult predictAlphabet(
      List<List<List<List<double>>>> input) {
    final interpreter = _interpreter;
    if (interpreter == null) {
      throw StateError('Alphabet TFLite model not loaded');
    }
    final classCount = _labels.isEmpty ? 38 : _labels.length;
    final output =
        List.generate(1, (_) => List<double>.filled(classCount, 0.0));
    interpreter.run(input, output);
    final probs = _softmax(output.first);
    final ranked = List<int>.generate(probs.length, (i) => i)
      ..sort((a, b) => probs[b].compareTo(probs[a]));
    String slugOf(int i) =>
        i < _labels.length ? (_labels[i]['slug'] as String? ?? 'letter-$i') : 'letter-$i';
    final top3 = ranked
        .take(3)
        .map((i) => TopPrediction(slugOf(i), probs[i]))
        .toList();
    final best = ranked.first;
    final label =
        best < _labels.length ? _labels[best] : const <String, dynamic>{};
    return RecognitionResult(
      predictedSign: slugOf(best),
      english: (label['english'] as String?) ?? slugOf(best),
      urdu: (label['urdu'] as String?) ?? '',
      confidence: probs[best],
      top3: top3,
      modelStatus: 'on-device-alphabet',
    );
  }

  /// Preferred alphabet entry point: backend image endpoint (primary,
  /// real trained model). On-device inference replaces/augments this once
  /// the TFLite export + preprocessing land — see TODOs above.
  Future<RecognitionResult> recognizeAlphabetImage(
    Uint8List imageBytes,
    ApiClient api, {
    String filename = 'sign.jpg',
  }) {
    return api.recognizeImage(imageBytes, filename: filename);
  }

  /// Dynamic landmark-sequence recognition: PIPELINE-READY ONLY.
  /// Forwards frames to the backend; no trained dynamic model exists yet,
  /// so the returned model_status (demo/pipeline) must be surfaced in UI.
  Future<RecognitionResult> recognizeSequence(
    List<List<double>> frames,
    ApiClient api,
  ) {
    return api.recognize(frames);
  }

  List<double> _softmax(List<double> logits) {
    final maxLogit = logits.reduce(math.max);
    final exps = logits.map((v) => math.exp(v - maxLogit)).toList();
    final sum = exps.reduce((a, b) => a + b);
    return exps.map((v) => v / sum).toList();
  }

  void dispose() {
    _interpreter?.close();
    _interpreter = null;
  }
}
