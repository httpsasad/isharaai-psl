import 'package:flutter_tts/flutter_tts.dart';

/// Text-to-speech wrapper. Roman Urdu text is spoken with the ur-PK voice
/// when available on the device; falls back to en-US. Availability of an
/// Urdu voice depends on the device's TTS engine — check on real hardware.
class TtsService {
  final FlutterTts _tts = FlutterTts();
  bool _configured = false;

  Future<void> _configure() async {
    if (_configured) return;
    await _tts.setSpeechRate(0.45);
    await _tts.setVolume(1.0);
    await _tts.setPitch(1.0);
    _configured = true;
  }

  /// Speak [text]. Set [urdu] true for Roman Urdu / Urdu script text.
  Future<void> speak(String text, {bool urdu = false}) async {
    if (text.trim().isEmpty) return;
    await _configure();
    // setLanguage returns 1 on success on most platforms; ignore failures
    // and let the engine use its default voice rather than crashing.
    try {
      await _tts.setLanguage(urdu ? 'ur-PK' : 'en-US');
    } catch (_) {
      // Voice not installed — continue with default.
    }
    await _tts.stop();
    await _tts.speak(text);
  }

  Future<void> stop() async {
    await _tts.stop();
  }
}
